"""Prefill vs decode, measured on whatever GPU you have.

Companion to https://topnotchnote.com/ai_gpu/prefill_vs_decode

Runs GPT-2 medium (355M parameters) with Hugging Face transformers and times:
  1. prefill: one forward pass over a prompt of P tokens, for several P
  2. decode: one forward pass for a single new token, with a KV cache holding C
     earlier tokens, for several C
  3. a copy of a large buffer, to measure this card's usable memory bandwidth

For every run it prints the achieved FLOP/s (from an exact count of the model's
matrix products) and, for decode, the achieved bandwidth (weights + KV cache
read per step), so you can see which limit each phase hits.

Run:
  pip install torch transformers
  python prefill_vs_decode.py            # GPT-2 medium, FP32
  python prefill_vs_decode.py --model openai-community/gpt2   # smaller, if memory is tight
Works on CUDA and ROCm builds of PyTorch (ROCm uses the "cuda" device name).
"""

import argparse
import statistics

import torch
from transformers import AutoModelForCausalLM


def timed(fn, reps):
    """Median time of fn() in milliseconds, measured with GPU events."""
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        torch.cuda.synchronize()
        times.append(a.elapsed_time(b))
    return statistics.median(times)


def copy_bandwidth(mb=256):
    x = torch.empty(mb * 2**20 // 4, device="cuda")
    y = torch.empty_like(x)
    ms = timed(lambda: y.copy_(x), 20)
    return 2 * x.numel() * 4 / (ms / 1e3)          # read + write, bytes/s


def matmul_rate(n=4096):
    a = torch.randn(n, n, device="cuda")
    b = torch.randn(n, n, device="cuda")
    ms = timed(lambda: torch.matmul(a, b), 10)
    return 2 * n**3 / (ms / 1e3)                     # FLOP/s


def flops(cfg, new_tokens, context):
    """Matrix-product FLOPs for `new_tokens` tokens that attend to `context` tokens in total."""
    D, L, V = cfg.n_embd, cfg.n_layer, cfg.vocab_size
    per_token_weights = L * 2 * (4 * D * D + 2 * D * 4 * D)   # QKV + output proj + 2 MLP GEMMs (MLP is 4D wide)
    lm_head = 2 * D * V
    attention = L * 2 * 2 * context * D                       # Q K^T and P V, every head together
    # the output head runs for the last position only (logits_to_keep=1), as in a serving engine
    return new_tokens * (per_token_weights + attention) + lm_head


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="openai-community/gpt2-medium")
    ap.add_argument("--reps", type=int, default=20)
    args = ap.parse_args()

    torch.manual_seed(0)
    bw = copy_bandwidth()                 # before loading the model, so both fit on a small card
    torch.cuda.empty_cache()
    mm = matmul_rate()
    torch.cuda.empty_cache()
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32).cuda().eval()
    cfg = model.config
    n_params = sum(p.numel() for p in model.parameters())
    weight_bytes = n_params * 4
    D, L = cfg.n_embd, cfg.n_layer
    print(f"{args.model}: {n_params/1e6:.0f}M parameters, {L} layers, width {D}, FP32 "
          f"({weight_bytes/1e9:.2f} GB of weights) on {torch.cuda.get_device_name()}")

    print(f"measured copy bandwidth: {bw/1e9:.1f} GB/s; measured 4096^3 FP32 matmul: {mm/1e9:.0f} GFLOP/s\n")

    # ---- prefill
    print("PREFILL: one forward pass over the whole prompt")
    print(f"  {'prompt':>7} {'time ms':>9} {'ms/token':>9} {'tokens/s':>9} {'GFLOP/s':>9} {'of matmul':>10}")
    with torch.no_grad():
        for P in (1, 8, 32, 128, 256, 512, 1000):
            ids = torch.randint(0, cfg.vocab_size, (1, P), device="cuda")
            ms = timed(lambda: model(ids, use_cache=True, logits_to_keep=1), args.reps)
            gf = flops(cfg, P, P) / (ms / 1e3) / 1e9     # counts attention over all P keys: an upper bound under the causal mask
            print(f"  {P:>7} {ms:>9.2f} {ms/P:>9.3f} {P/(ms/1e3):>9.0f} {gf:>9.0f} {100*gf*1e9/mm:>9.0f}%")

        # ---- decode
        print("\nDECODE: one new token, KV cache holding C earlier tokens")
        print(f"  {'context':>7} {'time ms':>9} {'tokens/s':>9} {'GFLOP/s':>9} {'of matmul':>10} {'MB read':>9} {'GB/s':>7} {'of copy':>8}")
        for C in (8, 128, 512, 1000):
            ctx = torch.randint(0, cfg.vocab_size, (1, C), device="cuda")
            past = model(ctx, use_cache=True, logits_to_keep=1).past_key_values
            nxt = torch.randint(0, cfg.vocab_size, (1, 1), device="cuda")

            def step():
                # crop back to C so every rep sees the same cache length
                past.crop(C)
                model(nxt, past_key_values=past, use_cache=True)
            ms = timed(step, args.reps)
            kv_bytes = 2 * L * C * D * 4
            read = weight_bytes + kv_bytes
            gbs = read / (ms / 1e3) / 1e9
            gf = flops(cfg, 1, C + 1) / (ms / 1e3) / 1e9
            print(f"  {C:>7} {ms:>9.2f} {1/(ms/1e3):>9.1f} {gf:>9.1f} {100*gf*1e9/mm:>9.1f}% {read/1e6:>9.0f} {gbs:>7.1f} {100*gbs*1e9/bw:>7.0f}%")

        # ---- a request end to end: 512-token prompt, 128 generated tokens
        P, G = 512, 128
        ids = torch.randint(0, cfg.vocab_size, (1, P), device="cuda")
        torch.cuda.synchronize()
        a, b, c = (torch.cuda.Event(enable_timing=True) for _ in range(3))
        a.record()
        out = model(ids, use_cache=True, logits_to_keep=1)
        past = out.past_key_values
        tok = out.logits[:, -1:].argmax(-1)
        b.record()
        for _ in range(G - 1):
            out = model(tok, past_key_values=past, use_cache=True)
            past = out.past_key_values
            tok = out.logits[:, -1:].argmax(-1)
        c.record()
        torch.cuda.synchronize()
        ttft, rest = a.elapsed_time(b), b.elapsed_time(c)
        print(f"\nONE REQUEST: {P}-token prompt, {G} generated tokens (greedy)")
        print(f"  prefill, ends with the first token (TTFT): {ttft:7.1f} ms  for {P} prompt tokens")
        print(f"  decode, the other {G-1} tokens:              {rest:7.1f} ms  = {rest/(G-1):.2f} ms per token (TPOT)")
        print(f"  prefill processed {P/ttft*1e3:.0f} tokens/s; decode produced {(G-1)/rest*1e3:.0f} tokens/s")


if __name__ == "__main__":
    main()

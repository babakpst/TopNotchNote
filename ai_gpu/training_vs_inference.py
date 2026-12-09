"""Training vs inference: the same model, the same GPU, two different jobs.

Companion to https://topnotchnote.com/ai_gpu/training_vs_inference

For one small GPT-2-shaped model the script measures, on whatever GPU you have:
  1. the memory ledger: weights, gradients, optimizer state and saved activations
     for one training step, against weights and KV cache for inference
  2. speed: a training step, a no-grad forward pass over the same tokens (prefill),
     and token-by-token generation with a KV cache at batch 1 (decode), each as tokens/s,
     achieved FLOP/s (6N per trained token, 2N per inferred token) and, for decode,
     the weight bytes read per second
  3. the largest model of one shape that can take a training step, against the
     largest that can generate text, on this card
  4. the gradient bytes a data-parallel step would all-reduce, against the
     activations a tensor-parallel decode step would all-reduce (computed, one GPU)

Random weights and random tokens: memory and speed depend on the shapes, not on
what the model has learned. The vocabulary is cut to 8,192 so the output layer
fits a 2 GB card.

Run:
  pip install torch transformers
  python training_vs_inference.py
  python training_vs_inference.py --skip-largest     # parts 1, 2 and 4 only (fast)
Works on CUDA and ROCm builds of PyTorch (ROCm uses the "cuda" device name).
"""

import argparse
import statistics

import torch
from transformers import GPT2Config, GPT2LMHeadModel
from transformers.utils import logging as hf_logging

hf_logging.set_verbosity_error()

VOCAB = 8192
D, L, H, T, B = 512, 6, 8, 256, 8          # the model used in parts 1, 2 and 4
DECODE_STEPS = 64
MiB = 2**20


def config(d, layers, heads, seq):
    return GPT2Config(n_embd=d, n_layer=layers, n_head=heads, n_positions=seq,
                      vocab_size=VOCAB, attn_implementation="sdpa")


def matmul_params(model):
    # every weight that takes part in a matrix product; the position table is only looked up
    return sum(p.numel() for p in model.parameters()) - model.transformer.wpe.weight.numel()


def alloc():
    torch.cuda.synchronize()
    return torch.cuda.memory_allocated()


def timed(fn, n_warm=2, n=7):
    for _ in range(n_warm):
        fn()
    torch.cuda.synchronize()
    out = []
    for _ in range(n):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        torch.cuda.synchronize()
        out.append(a.elapsed_time(b) / 1e3)
    return statistics.median(out)


def kv_bytes(past):
    if hasattr(past, "key_cache"):                          # DynamicCache (newer transformers)
        return sum(t.numel() * t.element_size() for t in past.key_cache + past.value_cache)
    if hasattr(past, "layers"):                             # transformers >= 4.56 cache layers
        return sum(l.keys.numel() * l.keys.element_size() + l.values.numel() * l.values.element_size()
                   for l in past.layers)
    return sum(t.numel() * t.element_size() for kv in past for t in kv)


# ---------------------------------------------------------------- part 1: memory ledger
def memory_ledger():
    torch.cuda.empty_cache()
    base = alloc()
    model = GPT2LMHeadModel(config(D, L, H, T)).cuda()
    N = sum(p.numel() for p in model.parameters())
    weights = sum(p.numel() * p.element_size() for p in model.parameters())
    x = torch.randint(0, VOCAB, (B, T), device="cuda")

    # training: one full step first so AdamW creates its state, then measure a clean step
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    model(x, labels=x).loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    states = sum(t.numel() * t.element_size() for st in opt.state.values()
                 for t in st.values() if torch.is_tensor(t) and t.dim() > 0)
    before = alloc()
    torch.cuda.reset_peak_memory_stats()
    loss = model(x, labels=x).loss
    saved = alloc() - before                     # tensors kept for the backward pass
    loss.backward()
    grads = sum(p.grad.numel() * p.grad.element_size() for p in model.parameters())
    opt.step()
    train_peak = torch.cuda.max_memory_allocated() - base
    opt.zero_grad(set_to_none=True)
    del loss, opt
    torch.cuda.empty_cache()

    # inference: no gradients, no optimizer; the KV cache is what grows
    model.eval()
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        out = model(x, use_cache=True)
        kv = kv_bytes(out.past_key_values)
        nxt = out.logits[:, -1:].argmax(-1)
        del out
    infer_peak = torch.cuda.max_memory_allocated() - base

    print(f"Model: width {D}, {L} layers, {H} heads, vocab {VOCAB}, {N/1e6:.1f}M parameters, FP32")
    print(f"Batch {B} x sequence {T} = {B*T} tokens\n")
    print("Training step                         MiB   bytes/param")
    print(f"  weights                         {weights/MiB:8.1f}   {weights/N:5.1f}")
    print(f"  gradients                       {grads/MiB:8.1f}   {grads/N:5.1f}")
    print(f"  AdamW state (2 moments)         {states/MiB:8.1f}   {states/N:5.1f}")
    print(f"  activations saved for backward  {saved/MiB:8.1f}")
    print(f"  peak during the step            {train_peak/MiB:8.1f}")
    print("Inference (same batch, no grad)")
    print(f"  weights                         {weights/MiB:8.1f}   {weights/N:5.1f}")
    print(f"  KV cache for {B*T} tokens         {kv/MiB:8.1f}   ({kv/(B*T)/1024:.1f} KiB per token)")
    print(f"  peak during the forward pass    {infer_peak/MiB:8.1f}")
    print(f"  training peak / inference peak  {train_peak/infer_peak:8.1f}x\n")
    del model, x, nxt
    torch.cuda.empty_cache()


# ---------------------------------------------------------------- part 2: speed
def speed(bw_spec):
    model = GPT2LMHeadModel(config(D, L, H, T + DECODE_STEPS)).cuda()
    Nm = matmul_params(model)
    weight_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    x = torch.randint(0, VOCAB, (B, T), device="cuda")
    rows = []

    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)

    def train_step():
        model(x, labels=x).loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)

    s = timed(train_step)
    rows.append(("training step (fwd+bwd+AdamW)", B * T, s, 6 * Nm, None))
    del opt
    torch.cuda.empty_cache()

    model.eval()
    with torch.no_grad():
        s = timed(lambda: model(x, use_cache=False))
        rows.append(("prefill (forward only)", B * T, s, 2 * Nm, None))
        for b in (1,):
            prompt = x[:b]

            def decode():
                out = model(prompt, use_cache=True)
                past, tok = out.past_key_values, out.logits[:, -1:].argmax(-1)
                torch.cuda.synchronize()
                a, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record()
                for _ in range(DECODE_STEPS):
                    out = model(tok, past_key_values=past, use_cache=True)
                    past, tok = out.past_key_values, out.logits[:, -1:].argmax(-1)
                e.record()
                torch.cuda.synchronize()
                return a.elapsed_time(e) / 1e3

            decode()
            s = statistics.median(decode() for _ in range(5))
            rows.append((f"decode, batch {b} (one token per step)", b * DECODE_STEPS, s, 2 * Nm,
                         weight_bytes * DECODE_STEPS / s))

    print(f"Speed, same model ({Nm/1e6:.1f}M matmul parameters N)")
    print(" job                                     tokens/s   FLOPs/token  GFLOP/s   weights read GB/s")
    train_tps = None
    for name, tokens, s, fpt, bw in rows:
        tps = tokens / s
        train_tps = train_tps or tps
        bws = f"{bw/1e9:6.1f} ({100*bw/bw_spec:.0f}% of {bw_spec/1e9:.0f})" if bw else ""
        print(f" {name:38s} {tps:9.0f}   {fpt/1e6:6.1f}M  {tps*fpt/1e9:8.1f}   {bws}")
    print(f" inference (prefill) tokens/s per training tokens/s: {rows[1][1]/rows[1][2]/train_tps:.1f}x\n")
    del model, x
    torch.cuda.empty_cache()


# ---------------------------------------------------------------- part 3: largest model
def fits(layers, job, d=1024, heads=16, seq=256):
    model = opt = x = out = None
    try:
        torch.cuda.empty_cache()
        if job == "fp16 inference":
            torch.set_default_dtype(torch.float16)
        with torch.device("cuda"):
            model = GPT2LMHeadModel(config(d, layers, heads, seq + 32))
        torch.set_default_dtype(torch.float32)
        n = sum(p.numel() for p in model.parameters())
        x = torch.randint(0, VOCAB, (1, seq), device="cuda")
        if job == "training":
            opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
            for _ in range(2):
                model(x, labels=x).loss.backward()
                opt.step()
                opt.zero_grad(set_to_none=True)
        else:
            model.eval()
            with torch.no_grad():
                model.generate(x, max_new_tokens=32, do_sample=False, pad_token_id=0,
                               attention_mask=torch.ones_like(x))
        torch.cuda.synchronize()
        return n
    except torch.OutOfMemoryError:
        return None
    finally:
        torch.set_default_dtype(torch.float32)
        del model, opt, x, out
        torch.cuda.empty_cache()


def largest():
    print("Largest model of one shape (width 1024, 16 heads, vocab 8192, batch 1, sequence 256)")
    print("that still runs: training = 2 AdamW steps in FP32; inference = generate 32 tokens")
    for job in ("training", "fp32 inference", "fp16 inference"):
        lo, hi, best = 1, 2, None
        while (n := fits(hi, job)) is not None:               # grow until it fails
            lo, best, hi = hi, n, hi * 2
        while hi - lo > 1:                                    # then bisect
            mid = (lo + hi) // 2
            n = fits(mid, job)
            if n is None:
                hi = mid
            else:
                lo, best = mid, n
        print(f"  {job:15s} up to {lo:3d} layers = {best/1e6:7.1f}M parameters")
    print()


# ---------------------------------------------------------------- part 4: communication
def communication():
    model = GPT2LMHeadModel(config(D, L, H, T))
    N = sum(p.numel() for p in model.parameters())
    grad_bytes = 4 * N
    print("Communication if this model ran on several GPUs (computed, not measured)")
    print(f"  data-parallel training step: all-reduce the gradients, {N/1e6:.1f}M x 4 bytes = "
          f"{grad_bytes/MiB:.1f} MiB per step (ZeRO: 2x that moved per GPU)")
    per_tok = 2 * L * D * 4
    print(f"  tensor-parallel decode: 2 all-reduces per layer of one {D}-wide FP32 activation = "
          f"2 x {L} x {D} x 4 = {per_tok/1024:.0f} KiB per token")
    print(f"  per trained token at batch {B} x {T}: {grad_bytes/(B*T)/1024:.1f} KiB, but once per step, "
          f"while the decode all-reduces sit between layers on every token")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bandwidth-gbs", type=float, default=48.0,
                    help="your GPU's published memory bandwidth in GB/s (GT 1030 GDDR5: 48)")
    ap.add_argument("--skip-largest", action="store_true", help="skip part 3 (the slow one)")
    args = ap.parse_args()
    torch.manual_seed(0)
    print(f"{torch.cuda.get_device_name()}, PyTorch {torch.__version__}\n")
    memory_ledger()
    speed(args.bandwidth_gbs * 1e9)
    if not args.skip_largest:
        largest()
    communication()


if __name__ == "__main__":
    main()

"""Tokens per second from first principles: compute the ceiling, then measure.

Companion to https://topnotchnote.com/ai_gpu/tokens_per_second

At batch size 1, every decode step reads all the weights once, plus the KV cache.
So the fastest a GPU can generate is

    tokens/s  <=  memory bandwidth / (weight bytes + KV-cache bytes)

This script does two things:
  1. Prints that ceiling for Llama 3 8B and 70B on several datacenter GPUs,
     at three weight precisions and two context lengths (computed, not run).
  2. Measures real decode speed of small GPT-2 models on your GPU, in FP32 and
     FP16, with PyTorch's SDPA attention and with plain ("eager") attention,
     and compares it with the same formula, using both the card's spec
     bandwidth (--spec-gbs) and the bandwidth of a plain copy measured here.
     Their ratio, achieved / peak bandwidth, is the "model bandwidth utilization"
     (MBU) that Databricks defined for LLM serving.

Run:
  pip install torch transformers
  python tokens_per_second.py --spec-gbs 48        # GT 1030 (GDDR5): 48 GB/s
  python tokens_per_second.py --table-only         # just the computed table
Works on CUDA and ROCm builds of PyTorch (ROCm uses the "cuda" device name).
"""

import argparse
import statistics

import torch

# ---------------------------------------------------------------------------
# 1. The ceiling, computed
# ---------------------------------------------------------------------------

# name: (memory GB, bandwidth TB/s), from the vendors' spec pages (see the page's references)
GPUS = {
    "H100 SXM": (80, 3.35),
    "H200": (141, 4.8),
    "B200": (180, 8.0),        # DGX B200: 1,440 GB and 64 TB/s across 8 GPUs
    "MI300X": (192, 5.3),
    "MI355X": (288, 8.0),
}

# name: (parameters, layers, KV heads, head size) -- Llama 3 paper, Table 3; counts from the model files
MODELS = {
    "Llama 3 8B": (8_030_261_248, 32, 8, 128),
    "Llama 3 70B": (70_553_706_496, 80, 8, 128),
}

PRECISIONS = {"BF16": 2.0, "FP8": 1.0, "4-bit": 0.5}


def kv_bytes_per_token(layers, kv_heads, head, bytes_per_value=2):
    return 2 * layers * kv_heads * head * bytes_per_value          # K and V


def ceiling(params, bytes_per_weight, layers, kv_heads, head, context, bw_bytes_s, gpus=1):
    read = params * bytes_per_weight + context * kv_bytes_per_token(layers, kv_heads, head)
    return gpus * bw_bytes_s / read, read


def print_table():
    print("1. Batch-1 decode ceiling, tokens/s = bandwidth / bytes read per token")
    print("   KV cache in BF16; '-' = the weights alone do not fit in one GPU's memory\n")
    for mname, (params, L, kvh, hd) in MODELS.items():
        print(f"   {mname}: {params/1e9:.2f}B parameters, "
              f"KV cache {kv_bytes_per_token(L, kvh, hd)/1024:.0f} KiB per token")
        hdr = "".join(f"{g:>11}" for g in GPUS)
        print(f"   {'weights':<8}{'context':>8}{'GB read':>9}{hdr}")
        for pname, b in PRECISIONS.items():
            for ctx in (1_000, 32_000):
                row = ""
                for g, (mem, tbs) in GPUS.items():
                    tps, read = ceiling(params, b, L, kvh, hd, ctx, tbs * 1e12)
                    row += f"{tps:>11.0f}" if read <= mem * 1e9 else f"{'-':>11}"
                print(f"   {pname:<8}{ctx:>8}{read/1e9:>9.1f}{row}")
        print()
    # one multi-GPU and one MoE line, worked the same way
    p, L, kvh, hd = MODELS["Llama 3 70B"]
    tps, read = ceiling(p, 2.0, L, kvh, hd, 1_000, 3.35e12, gpus=4)
    print(f"   Llama 3 70B BF16 split over 4x H100 SXM (each reads a quarter): "
          f"<= {tps:.0f} tokens/s, before any communication cost")
    active = 37e9
    print(f"   DeepSeek-V3, 37B of 671B parameters active per token, FP8 weights, one token: "
          f"{active/1e9:.0f} GB read -> <= {8e12/active:.0f} tokens/s at 8 TB/s "
          f"(the 671 GB of weights still have to fit somewhere)\n")


# ---------------------------------------------------------------------------
# 2. The measurement
# ---------------------------------------------------------------------------

def timed(fn, reps):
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
    bw = 2 * x.numel() * 4 / (ms / 1e3)       # read + write
    del x, y
    torch.cuda.empty_cache()
    return bw


def measure(model_name, dtype, impl, contexts, reps, spec_bw, copy_bw):
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(
        model_name, dtype=dtype, attn_implementation=impl).cuda().eval()
    cfg = model.config
    esize = torch.tensor([], dtype=dtype).element_size()
    n = sum(p.numel() for p in model.parameters())
    wbytes = n * esize
    L, D = cfg.n_layer, cfg.n_embd
    tag = f"{model_name.split('/')[-1]} {str(dtype).split('.')[-1]} {impl}"
    with torch.no_grad():
        for C in contexts:
            ctx = torch.randint(0, cfg.vocab_size, (1, C), device="cuda")
            past = model(ctx, use_cache=True, logits_to_keep=1).past_key_values
            nxt = torch.randint(0, cfg.vocab_size, (1, 1), device="cuda")

            def step():
                past.crop(C)
                model(nxt, past_key_values=past, use_cache=True)
            ms = timed(step, reps)
            read = wbytes + 2 * L * C * D * esize
            meas = 1e3 / ms
            print(f"   {tag:<26}{n/1e6:>6.0f}M{C:>6}{read/1e6:>9.0f}"
                  f"{spec_bw/read:>10.1f}{copy_bw/read:>10.1f}{meas:>10.1f}"
                  f"{100*read*meas/spec_bw:>8.0f}%{100*read*meas/copy_bw:>8.0f}%")
    del model
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec-gbs", type=float, default=48.0,
                    help="your GPU's spec memory bandwidth in GB/s (GT 1030 GDDR5: 48)")
    ap.add_argument("--models", nargs="+",
                    default=["distilgpt2", "gpt2-medium"])
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--table-only", action="store_true")
    args = ap.parse_args()

    print_table()
    if args.table_only:
        return
    spec = args.spec_gbs * 1e9
    bw = copy_bandwidth()
    print(f"2. Measured on {torch.cuda.get_device_name()}: spec bandwidth {spec/1e9:.1f} GB/s, "
          f"measured copy {bw/1e9:.1f} GB/s ({100*bw/spec:.0f}% of spec)")
    print("   batch 1, one new token per step, median of the timed steps\n")
    print(f"   {'model, dtype, attention':<26}{'params':>7}{'ctx':>6}{'MB read':>9}"
          f"{'ceil spec':>10}{'ceil copy':>10}{'measured':>10}{'MBU':>9}{'of copy':>9}")
    for m in args.models:
        for dt in (torch.float32, torch.float16):
            for impl in ("sdpa", "eager"):
                measure(m, dt, impl, (8, 1000), args.reps, spec, bw)
    print()
    weight_read_rates()


def weight_read_rates():
    """The core of a decode step: one token row times a weight matrix (a GEMV)."""
    print("3. One token times one 1024 x 4096 weight matrix, the shape of a GPT-2 medium MLP layer")
    for dt in (torch.float32, torch.float16):
        e = torch.tensor([], dtype=dt).element_size()
        W = torch.randn(1024, 4096, device="cuda", dtype=dt)
        x = torch.randn(1, 1024, device="cuda", dtype=dt)
        ms = timed(lambda: torch.matmul(x, W), 50)
        print(f"   {str(dt).split('.')[-1]:<8} {ms*1e3:7.0f} us   weights read at {W.numel()*e/ms/1e6:5.1f} GB/s")


if __name__ == "__main__":
    main()

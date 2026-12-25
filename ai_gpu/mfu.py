"""MFU: is a training run using the GPU well? Measured on whatever GPU you have.

Companion to https://topnotchnote.com/ai_gpu/mfu

Model FLOPs Utilization (MFU), as defined in the PaLM paper:

    MFU = achieved tokens/s  /  (peak FLOP/s / model FLOPs per token)
    model FLOPs per token = 6N + 12 L H Q T
        N = parameters, L = layers, H = heads, Q = head size, T = sequence length

The script trains small GPT-2-style models (random weights, random tokens: MFU
depends on the shapes, not on what is learned) and for each one prints:
  - tokens/s, MFU against the GPU's published peak (--peak-tflops), and against
    the rate this GPU reaches on a large matmul
  - the same run with activation checkpointing ("rematerialization" in PaLM),
    whose extra forward pass counts toward hardware FLOPs (HFU) but not MFU
  - where the step's GPU time goes: GEMM kernels, fused attention kernels, everything else

Run:
  pip install torch transformers
  python mfu.py --peak-tflops 1.127      # GT 1030: 384 cores x 2 x 1.468 GHz, FP32
Works on CUDA and ROCm builds of PyTorch (ROCm uses the "cuda" device name).
"""

import argparse
import statistics

import torch
from transformers import GPT2Config, GPT2LMHeadModel

# width, layers, heads, sequence length, batch
CONFIGS = [
    (256, 4, 4, 256, 8),
    (512, 6, 8, 256, 8),
    (768, 6, 12, 256, 4),
    (1024, 4, 16, 256, 2),
]
BATCH_SWEEP = (512, 6, 8, 256, (1, 2, 4, 8))      # one model, growing batch
CHECKPOINT_TESTS = [(512, 6, 8, 256, 8), (512, 6, 8, 256, 24)]
VOCAB = 8192          # small vocabulary so the logits fit a 2 GB card; it is still a real matmul


def timed_steps(step, n_warm=3, n=10):
    for _ in range(n_warm):
        step()
    torch.cuda.synchronize()
    times = []
    for _ in range(n):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        step()
        b.record()
        torch.cuda.synchronize()
        times.append(a.elapsed_time(b) / 1e3)
    return statistics.median(times)


def matmul_rate(n=4096):
    a = torch.randn(n, n, device="cuda")
    b = torch.randn(n, n, device="cuda")
    s = timed_steps(lambda: torch.matmul(a, b), 2, 5)
    del a, b
    torch.cuda.empty_cache()
    return 2 * n**3 / s


def build(D, L, H, T, checkpoint):
    cfg = GPT2Config(n_embd=D, n_layer=L, n_head=H, n_positions=T, vocab_size=VOCAB,
                     attn_implementation="sdpa")
    model = GPT2LMHeadModel(cfg).cuda().train()
    if checkpoint:
        model.gradient_checkpointing_enable()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    return model, opt


def model_flops_per_token(model, L, H, Q, T):
    # N: every parameter that takes part in a matmul. The position-embedding table is
    # only looked up; the token-embedding table is also the output layer (tied), so it counts.
    N = sum(p.numel() for p in model.parameters()) - model.transformer.wpe.weight.numel()
    return 6 * N + 12 * L * H * Q * T, N


def time_split(step):
    """Share of GPU kernel time in GEMM kernels, fused-attention kernels and everything else."""
    from torch.profiler import profile, ProfilerActivity
    step()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(3):
            step()
        torch.cuda.synchronize()
    gemm = attn = total = 0.0
    for e in prof.key_averages():
        t = e.device_time_total
        if t <= 0:
            continue
        name = e.key.lower()
        total += t
        if "fmha" in name or "attention" in name:      # fused attention: Q K^T, softmax, P V
            attn += t
        elif "gemm" in name:                           # cuBLAS / hipBLAS matrix multiplies
            gemm += t
    return gemm / total, attn / total


def run(D, L, H, T, Bsz, checkpoint, peak, mm_rate, share=False):
    torch.manual_seed(0)
    model, opt = build(D, L, H, T, checkpoint)
    Q = D // H
    fpt, N = model_flops_per_token(model, L, H, Q, T)
    x = torch.randint(0, VOCAB, (Bsz, T), device="cuda")

    def step():
        loss = model(x, labels=x).loss
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)

    try:
        s = timed_steps(step)
    except torch.OutOfMemoryError:
        del model, opt
        torch.cuda.empty_cache()
        return None
    tps = Bsz * T / s
    mfu = tps * fpt / peak
    # with checkpointing, each layer's forward runs twice: ~2N more FLOPs per token (HFU)
    hw = fpt + (2 * N + 4 * L * H * Q * T if checkpoint else 0)
    res = dict(N=N, tps=tps, mfu=mfu, mfu_mm=tps * fpt / mm_rate, hfu=tps * hw / peak,
               mem=torch.cuda.max_memory_allocated() / 2**30)
    if share:
        res["gemm"], res["attn"] = time_split(step)
    del model, opt, x
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--peak-tflops", type=float, default=1.127,
                    help="published peak FP32 TFLOP/s of your GPU (GT 1030: 1.127)")
    args = ap.parse_args()
    peak = args.peak_tflops * 1e12
    mm = matmul_rate()
    print(f"{torch.cuda.get_device_name()}: published FP32 peak {peak/1e9:.0f} GFLOP/s, "
          f"measured 4096^3 matmul {mm/1e9:.0f} GFLOP/s ({100*mm/peak:.0f}% of peak)\n")
    print("Training step = forward + backward + AdamW, FP32, random tokens. "
          "MFU uses 6N + 12LHQT FLOPs per token.\n")
    print(f"{'width':>6}{'layers':>7}{'heads':>6}{'seq':>5}{'batch':>6}{'params':>9}"
          f"{'tokens/s':>10}{'MFU':>7}{'vs matmul':>10}{'GEMM':>6}{'attn':>6}{'other':>6}{'GiB':>6}")
    for D, L, H, T, Bsz in CONFIGS:
        r = run(D, L, H, T, Bsz, False, peak, mm, share=True)
        if r is None:
            print(f"{D:>6}{L:>7}{H:>6}{T:>5}{Bsz:>6}   out of memory")
            continue
        print(f"{D:>6}{L:>7}{H:>6}{T:>5}{Bsz:>6}{r['N']/1e6:>8.1f}M{r['tps']:>10.0f}"
              f"{100*r['mfu']:>6.1f}%{100*r['mfu_mm']:>9.1f}%{100*r['gemm']:>5.0f}%{100*r['attn']:>5.0f}%"
              f"{100*(1-r['gemm']-r['attn']):>5.0f}%{r['mem']:>6.2f}")

    D, L, H, T, batches = BATCH_SWEEP
    print(f"\nOne model (width {D}, {L} layers), growing batch:")
    for Bsz in batches:
        r = run(D, L, H, T, Bsz, False, peak, mm)
        if r is None:
            print(f"   batch {Bsz:>3}: out of memory")
            continue
        print(f"   batch {Bsz:>3}: {r['tps']:>7.0f} tokens/s   MFU {100*r['mfu']:5.1f}%   {r['mem']:.2f} GiB")

    print("\nActivation checkpointing (PaLM: rematerialization):")
    for D, L, H, T, Bsz in CHECKPOINT_TESTS:
        for ck in (False, True):
            r = run(D, L, H, T, Bsz, ck, peak, mm)
            tag = f"   width {D}, batch {Bsz:>2}, checkpointing {'on ' if ck else 'off'}:"
            if r is None:
                print(f"{tag} out of memory")
                continue
            print(f"{tag} {r['tps']:>7.0f} tokens/s   MFU {100*r['mfu']:5.1f}%   "
                  f"HFU {100*r['hfu']:5.1f}%   peak memory {r['mem']:.2f} GiB")


if __name__ == "__main__":
    main()

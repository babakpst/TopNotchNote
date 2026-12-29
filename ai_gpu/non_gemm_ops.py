"""non_gemm_ops.py
Companion example for: topnotchnote.com/ai_gpu/non_gemm_ops.html

The operations in a Llama-style layer that are not matrix multiplies.

  count    (no GPU) FLOPs and bytes of each operation in one Llama 3 8B layer,
           BF16, and the shortest time each could take at an MI300X's peak
           rates, before and after fusing
  measure  times each operation alone on your GPU at Llama 3 8B's widths and
           compares it with its bytes divided by the measured copy bandwidth;
           also counts the kernels PyTorch launches for it

Counting rules: one kernel reads each input once and writes each output once.
An exp, a division or a square root counts as one operation.

Run:  python non_gemm_ops.py [count] [measure]      (default: both)
"""
import sys

import torch
import torch.nn.functional as F

# Llama 3 8B: arXiv 2407.21783, Table 3, and the model's config
D, FFN, HEADS, KV, HD = 4096, 14336, 32, 8, 128
PEAK_FLOPS, PEAK_BW = 1307e12, 5.3e12        # MI300X, BF16 and HBM, amd.com


def layer(T, e):
    """[(name, elements, ops/element, accesses/element unfused, fused)]"""
    x, f, qk = T * D, T * FFN, T * (HEADS + KV) * HD
    return [
        ("RMSNorm x2", 2 * x, 4, 2, None),
        ("residual add x2", 2 * x, 1, 3, None),
        ("SiLU + multiply", f, 5, 5, 3),
        ("RoPE on Q and K", qk, 3, 2, 2),
        ("softmax", HEADS * T * T, 5, 2, 0),
    ]


def count():
    T, e = 4096, 2
    gemm = 2 * T * (D * D + 2 * D * KV * HD + D * D + 3 * D * FFN) + 2 * 2 * HEADS * T * T * HD
    print(f"== count: one Llama 3 8B layer, {T} tokens, BF16")
    print(f"{'operation':<18}{'GFLOP':>10}{'GB moved':>10}{'FLOP/byte':>11}{'time ms':>9}")
    flops = bytes_ = 0
    for name, n, ops, acc, _ in layer(T, e):
        fl, by = n * ops, n * acc * e
        flops += fl; bytes_ += by
        print(f"{name:<18}{fl / 1e9:>10.3f}{by / 1e9:>10.3f}{fl / by:>11.2f}{by / PEAK_BW * 1e3:>9.3f}")
    print(f"{'all of the above':<18}{flops / 1e9:>10.3f}{bytes_ / 1e9:>10.3f}{'':>11}{bytes_ / PEAK_BW * 1e3:>9.3f}")
    print(f"{'the 9 GEMMs':<18}{gemm / 1e9:>10.1f}{'':>10}{'':>11}{gemm / PEAK_FLOPS * 1e3:>9.3f}")
    tg, to = gemm / PEAK_FLOPS, bytes_ / PEAK_BW
    print(f"  non-GEMM share: {100 * flops / (flops + gemm):.2f}% of the operations, {100 * to / (to + tg):.1f}% of the time")
    # fused: add + norm share one kernel (4 accesses), SiLU + multiply is one
    # kernel (3), softmax never leaves the chip (FlashAttention)
    x, f, qk = T * D, T * FFN, T * (HEADS + KV) * HD
    parts = {"norm + add x2": 2 * x * 4 * e, "SiLU + multiply": f * 3 * e, "RoPE": qk * 2 * e}
    fused = sum(parts.values())
    for k, v in parts.items():
        print(f"  fused {k:<18}{v / 1e9:.3f} GB  {v / PEAK_BW * 1e3:.3f} ms")
    print(f"  fused total {fused / 1e9:.3f} GB, {fused / PEAK_BW * 1e3:.3f} ms, {100 * fused / PEAK_BW / (fused / PEAK_BW + tg):.1f}% of the time")
    print(f"  ridge point {PEAK_FLOPS / PEAK_BW:.0f} FLOP/byte")


def measure():
    from torch.profiler import ProfilerActivity, profile
    dev, T, e = "cuda", 1024, 4
    r = lambda *s: torch.randn(*s, device=dev)

    def best(fn, reps=15):
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        a, b = torch.cuda.Event(True), torch.cuda.Event(True)
        t = []
        for _ in range(reps):
            a.record(); fn(); b.record(); torch.cuda.synchronize()
            t.append(a.elapsed_time(b))
        return min(t)

    def nk(fn):
        with profile(activities=[ProfilerActivity.CUDA]) as p:
            fn(); torch.cuda.synchronize()
        return sum(ev.device_type.name == "CUDA" for ev in p.events())

    src, dst = r(64 << 20), torch.empty(64 << 20, device=dev)
    bw = 2 * src.numel() * 4 / best(lambda: dst.copy_(src)) * 1e3
    del src, dst
    print(f"\n== measure: {torch.cuda.get_device_name()}, FP32, {T} tokens, copy bandwidth {bw / 1e9:.1f} GB/s")
    print(f"{'operation':<20}{'kernels':>8}{'ms':>9}{'bytes/bw ms':>13}{'GFLOP/s':>10}")

    def row(name, fn, nbytes, flops):
        ms = best(fn)
        pred = f"{nbytes / bw * 1e3:>13.2f}" if nbytes else f"{'':>13}"
        print(f"{name:<20}{nk(fn):>8}{ms:>9.2f}{pred}{flops / ms / 1e6:>10.1f}")

    # one weight GEMM of the MLP, for scale
    x, w = r(T, D), r(FFN, D)
    o = torch.empty(T, FFN, device=dev)
    row("GEMM (up_proj)", lambda: torch.mm(x, w.t(), out=o), 0, 2 * T * D * FFN)
    del w, o
    y, o = r(T, D), torch.empty(T, D, device=dev)
    row("residual add", lambda: torch.add(x, y, out=o), 3 * T * D * e, T * D)
    g = torch.ones(D, device=dev)
    def rms():
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * g
    row("RMSNorm", rms, 2 * T * D * e, 4 * T * D)
    q = r(1, HEADS, T, HD)
    cos, sin = r(T, HD), r(T, HD)
    def rope():
        h = HD // 2
        return q * cos + torch.cat((-q[..., h:], q[..., :h]), -1) * sin
    row("RoPE on Q", rope, 2 * T * D * e, 3 * T * D)
    del x, y, o, q
    a, b = r(T, FFN), r(T, FFN)
    row("SiLU, then multiply", lambda: F.silu(a) * b, 5 * T * FFN * e, 5 * T * FFN)
    del a, b
    s = r(HEADS, T, T)
    row("softmax", lambda: F.softmax(s, -1), 2 * HEADS * T * T * e, 5 * HEADS * T * T)


if __name__ == "__main__":
    parts = sys.argv[1:] or ["count", "measure"]
    for p in parts:
        {"count": count, "measure": measure}[p]()

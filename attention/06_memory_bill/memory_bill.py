"""Attention's memory bill: counting the bytes the plain version moves.

Companion to https://topnotchnote.com/attention/memory_bill

What it does:
  1. Runs plain attention on PyTorch's "meta" device (shapes only, no memory)
     and adds up the bytes every operation reads and writes, two ways:
     softmax written as separate operations, and torch.softmax as one kernel.
  2. Turns the bill into the shortest possible time on an MI300X.
  3. Repeats the bill for longer sequences.
  4. Counts what a fused kernel would request instead, for several block sizes.
  5. Lists the tensors autograd keeps for the backward pass.
  6. On a GPU: times each step and the copy bandwidth, and compares.

"Bytes moved" means the bytes each operation has to load as input and store as
output, once each. Caches can absorb part of that when a tensor fits in them.

Run:
  python memory_bill.py                    # everything
  python memory_bill.py --batch 1 --seq 2048 --bytes 4
Works the same on CUDA and ROCm builds of PyTorch (ROCm uses the "cuda" device name).
"""

import argparse
import math
import time

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

GIB, MIB = 2**30, 2**20

# AMD Instinct MI300X, from AMD's product page.
MI300X = dict(flops=1307e12, bw=5.3e12, mem=192e9, llc=256e6)


def size(t):
    """Bytes of the distinct elements behind a tensor (a broadcast adds none)."""
    n = 1
    for s, st in zip(t.shape, t.stride()):
        n *= s if st != 0 else 1
    return n * t.element_size()


class ByteCounter(TorchDispatchMode):
    """Records the bytes read and written by every operation that touches data."""

    def __init__(self):
        super().__init__()
        self.rows = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        name = func.overloadpacket.__name__
        if func.is_view or name in ("_unsafe_view", "detach"):   # no data moves
            return out
        reads = sum(size(t) for t in tree_leaves((args, kwargs)) if isinstance(t, torch.Tensor))
        writes = sum(size(t) for t in tree_leaves(out) if isinstance(t, torch.Tensor))
        self.rows.append((name, reads, writes))
        return out


def separate_ops(q, k, v, mask):
    """The formula, one PyTorch operation at a time."""
    s = torch.matmul(q, k.transpose(-2, -1))
    s = s / math.sqrt(q.shape[-1])
    s = s.masked_fill(mask, float("-inf"))
    e = torch.exp(s - s.amax(-1, keepdim=True))
    p = e / e.sum(-1, keepdim=True)
    return torch.matmul(p, v)


def usual(q, k, v, mask):
    """What most code does: torch.softmax is one kernel."""
    s = torch.matmul(q, k.transpose(-2, -1))
    s = s / math.sqrt(q.shape[-1])
    s = s.masked_fill(mask, float("-inf"))
    return torch.matmul(torch.softmax(s, -1), v)


def three_kernels(q, k, v, mask):
    """The best an unfused version can do: scale and mask cost nothing extra."""
    return torch.matmul(torch.softmax(torch.matmul(q, k.transpose(-2, -1)), -1), v)


def shapes(a, dev="meta", dt=None):
    dt = dt or {2: torch.bfloat16, 4: torch.float32}[a.bytes]
    q, k, v = (torch.randn(a.batch, a.heads, a.seq, a.dim, device=dev, dtype=dt) for _ in range(3))
    mask = torch.ones(a.seq, a.seq, dtype=torch.bool, device=dev).triu(1)
    return q, k, v, mask


def bill(a):
    print(f"1. The bill: batch {a.batch}, {a.heads} heads, sequence {a.seq:,}, head size {a.dim}, {a.bytes}-byte elements")
    x = shapes(a)
    io = 4 * size(x[0])
    print(f"   Q, K, V in and O out: {io/MIB:,.0f} MiB;  one N x N matrix per head: "
          f"{a.batch*a.heads*a.seq**2*a.bytes/GIB:.2f} GiB")
    for name, fn in (("separate operations", separate_ops), ("torch.softmax", usual), ("three kernels", three_kernels)):
        with ByteCounter() as c:
            fn(*x)
        print(f"   {name}")
        for op, r, w in c.rows:
            print(f"     {op:12s} reads {r/GIB:7.3f} GiB   writes {w/GIB:7.3f} GiB")
        tot = sum(r + w for _, r, w in c.rows)
        print(f"     total        {tot/GIB:.2f} GiB = {tot/1e9:.2f} GB, {tot/io:.0f}x the inputs and output")
    print()


def three_kernel_bytes(B, H, N, d, e):
    return B * H * (4 * N * N + 4 * N * d) * e


def on_mi300x(a):
    print("2. The shortest possible time on an MI300X (peak rates, nothing else counted)")
    N, d, bh = a.seq, a.dim, a.batch * a.heads
    flops = 2 * 2 * bh * N * N * d
    b = three_kernel_bytes(a.batch, a.heads, N, d, a.bytes)
    x = shapes(a)                       # outside the counter: creating inputs is not part of the bill
    with ByteCounter() as c:
        usual(*x)
    bu = sum(r + w for _, r, w in c.rows)
    ta = flops / MI300X["flops"] * 1e3
    print(f"   arithmetic of both GEMMs: {flops/1e9:.0f} GFLOP -> {ta:.2f} ms")
    for name, y in (("three kernels", b), ("torch.softmax version", bu)):
        t = y / MI300X["bw"] * 1e3
        print(f"   {name}: {y/1e9:.2f} GB -> {t:.2f} ms, {t/ta:.1f}x the arithmetic")
    s = bh * N * N * a.bytes
    print(f"   S is {s/MI300X['llc']:.1f}x the 256 MB last-level cache\n")


def longer(a):
    print(f"3. Longer sequences: batch 1, {a.heads} heads, {a.bytes}-byte elements, three kernels")
    print("        N    Q+K+V+O      S and P together    bytes moved    MI300X at 5.3 TB/s")
    for N in (1024, 4096, 8192, 32768, 65536, 131072):
        io = 4 * a.heads * N * a.dim * a.bytes
        sp = 2 * a.heads * N * N * a.bytes
        b = three_kernel_bytes(1, a.heads, N, a.dim, a.bytes)
        note = "  S + P do not fit in 192 GB" if sp > MI300X["mem"] else ""
        print(f"   {N:7,d}  {io/MIB:7,.0f} MiB   {sp/GIB:12,.2f} GiB   {b/1e9:12,.2f} GB   {b/MI300X['bw']*1e3:10,.2f} ms{note}")
    print()


def fused(a):
    print("4. What a fused kernel requests: Q and O once, K and V once per block of query rows")
    N, d, bh, e = a.seq, a.dim, a.batch * a.heads, a.bytes
    plain = three_kernel_bytes(a.batch, a.heads, N, d, e)
    print(f"   three kernels: {plain/GIB:.2f} GiB")
    for Br in (64, 128, 256, 512, N):
        passes = math.ceil(N / Br)
        b = bh * (2 * N * d + passes * 2 * N * d) * e
        print(f"   {Br:5,d} query rows per block: K and V read {passes:3d} times, {b/GIB:6.2f} GiB, {plain/b:5.1f}x fewer")
    print(f"   K and V of one head: {2*N*d*e/MIB:.2f} MiB;  S and P of one head: {2*N*N*e/MIB:.0f} MiB\n")


def autograd(a):
    print("5. What autograd keeps for the backward pass (torch.softmax version)")
    q, k, v, mask = shapes(a)
    q, k, v = (t.requires_grad_() for t in (q, k, v))
    kept = {}

    def pack(t):
        kept[t.untyped_storage()._cdata] = (tuple(t.shape), t.dtype, t.untyped_storage().nbytes())
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        out = usual(q, k, v, mask)
    for shape, dt, n in kept.values():
        print(f"     {str(shape):24s} {str(dt):15s} {n/GIB:7.3f} GiB")
    print(f"     total {sum(n for *_, n in kept.values())/GIB:.2f} GiB per layer\n")
    del out


def clock(fn, reps=10, rounds=5):
    fn()
    torch.cuda.synchronize()
    best = []
    for _ in range(rounds):
        t0 = time.perf_counter()
        for _ in range(reps):
            fn()
        torch.cuda.synchronize()
        best.append((time.perf_counter() - t0) / reps)
    return min(best)


def measure(a):
    print("6. Measured")
    if not torch.cuda.is_available():
        print("   (no GPU: skipping)\n")
        return
    dev = torch.device("cuda")
    a = argparse.Namespace(batch=1, heads=a.heads, seq=a.gpu_seq, dim=a.dim, bytes=4)
    q, k, v, mask = shapes(a, dev)
    kt = k.transpose(-2, -1)
    with torch.no_grad():
        s = torch.matmul(q, kt)
        out = torch.empty_like(s)
        bw = 2 * size(s) / clock(lambda: out.copy_(s))
        g = torch.randn(4096, 4096, device=dev)
        fl = 2 * 4096**3 / clock(lambda: torch.matmul(g, g), reps=1)
        del g
        print(f"   {torch.cuda.get_device_name(0)}, FP32, batch 1, {a.heads} heads, sequence {a.seq:,}, head size {a.dim}")
        print(f"   copy bandwidth {bw/1e9:.1f} GB/s;  4096^3 GEMM {fl/1e9:.0f} GFLOP/s;  one score matrix {size(s)/MIB:.0f} MiB")
        torch.cuda.empty_cache()
        gf = 2 * a.heads * a.seq**2 * a.dim
        sm, sv = size(s), size(q)
        root = math.sqrt(a.dim)
        steps = [("Q K^T", lambda: torch.matmul(q, kt, out=out), 2 * sv + sm, gf),
                 ("scale", lambda: torch.div(s, root, out=out), 2 * sm, 0),
                 ("mask", lambda: out.masked_fill_(mask, float("-inf")), 2 * sm + size(mask), 0),
                 ("softmax", lambda: torch.softmax(s, -1, out=out), 2 * sm, 0),
                 ("P V", lambda: torch.matmul(s, v), sm + 2 * sv, gf)]
        total = byt = 0
        for name, fn, b, f in steps:
            t = clock(fn)
            total += t
            byt += b
            print(f"     {name:8s} {t*1e3:7.2f} ms   bytes/bandwidth {b/bw*1e3:6.2f} ms   flops/rate {f/fl*1e3:6.2f} ms")
        print(f"     sum      {total*1e3:7.2f} ms   bytes/bandwidth {byt/bw*1e3:6.2f} ms   flops/rate {2*gf/fl*1e3:6.2f} ms")
        del s, out
    torch.cuda.empty_cache()
    for name, grad in (("inference", False), ("forward with autograd", True)):
        x = [t.detach().requires_grad_(grad) for t in (q, k, v)]
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        with torch.set_grad_enabled(grad):
            o = usual(*x, mask)
        print(f"   {name}: peak {(torch.cuda.max_memory_allocated()-base)/MIB:,.0f} MiB extra,"
              f" {(torch.cuda.memory_allocated()-base)/MIB:,.0f} MiB still held afterwards (output {size(o)/MIB:.0f} MiB)")
        del o
        torch.cuda.empty_cache()
    print()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--heads", type=int, default=16)
    p.add_argument("--seq", type=int, default=4096)
    p.add_argument("--dim", type=int, default=64, help="head size")
    p.add_argument("--bytes", type=int, default=2, choices=(2, 4), help="bytes per element")
    p.add_argument("--gpu-seq", type=int, default=2048, help="sequence length for the GPU timings")
    a = p.parse_args()
    print(f"PyTorch {torch.__version__}\n")
    bill(a)
    on_mi300x(a)
    longer(a)
    fused(a)
    autograd(a)
    measure(a)


if __name__ == "__main__":
    main()

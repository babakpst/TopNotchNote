"""matrix_padding.py
Companion example for: topnotchnote.com/gpu/matrix_padding.html

Two different things are called "padding a matrix":
  storage padding : allocate extra elements per row, keep M, N, K. Only the
                    leading dimension changes.
  problem padding : round M, N or K up and really compute the extra elements.

Parts:
  walk   follow one padded matrix from a PyTorch tensor to the leading
         dimension the BLAS library receives (read from the library's own log)
  sweep  time awkward sizes three ways: as they are, storage padded, problem
         padded; prints the kernel the library chose
  vocab  the 50,257 -> 50,304 vocabulary example: cost of the padding and time

Run:  python matrix_padding.py [walk] [sweep] [vocab]      (default: all)
Needs PyTorch with a CUDA GPU. `sweep` and `vocab` also run on ROCm; `walk`
reads the cuBLASLt log, so it needs Nvidia.
"""
import os
import re
import subprocess
import sys

import torch
import torch.nn.functional as F
from torch.profiler import ProfilerActivity, profile

DEV = "cuda"
DT = torch.float32          # FP32 so any GPU runs it
ESIZE = 4


def round_up(x, m):
    return (x + m - 1) // m * m


def best_ms(fn, reps=25):
    for _ in range(4):
        fn()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(True), torch.cuda.Event(True)
    out = []
    for _ in range(reps):
        a.record(); fn(); b.record(); torch.cuda.synchronize()
        out.append(a.elapsed_time(b))
    return min(out)


def kernels(fn):
    fn(); torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn(); torch.cuda.synchronize()
    return sorted({e.name.split("(")[0] for e in prof.events() if e.device_type.name == "CUDA"})


# ---------------------------------------------------------------- walk
def walk_child():
    torch.backends.cuda.preferred_blas_library("cublaslt")
    buf = torch.randn(1000, 1024, device=DEV)
    a = buf[:, :1000]
    b = torch.randn(1000, 512, device=DEV)
    torch.mm(a, b)
    torch.cuda.synchronize()


def walk():
    print("== walk: a 1000 x 1000 matrix stored in 1000 x 1024")
    buf = torch.empty(1000, 1024)
    a = buf[:, :1000]
    print(f"  tensor  shape {tuple(a.shape)}  stride {a.stride()}  contiguous {a.is_contiguous()}")
    c = a.clone()
    print(f"  clone   shape {tuple(c.shape)}  stride {c.stride()}  contiguous {c.is_contiguous()}   <- padding lost")
    env = dict(os.environ, CUBLASLT_LOG_LEVEL="5", CUBLASLT_LOG_FILE="/dev/stderr")
    r = subprocess.run([sys.executable, __file__, "_walk_child"], env=env, capture_output=True, text=True)
    text = r.stdout + r.stderr
    line = next((l for l in text.splitlines() if "[Trace][cublasLtMatmul]" in l), None)
    if line is None:
        print("  (no cuBLASLt matmul found in the log)")
        return
    print("  what cuBLASLt received for torch.mm(a, b), b = 1000 x 512:")
    for name in ("A", "B", "D"):
        m = re.search(rf"\b{name}desc=\[([^\]]*)\]", line)
        print(f"    {name}: {m.group(1)}")
    print("  (PyTorch swaps the operands, so our a is the library's B)")


# --------------------------------------------------------------- sweep
def padded_view(rows, cols, ld):
    return torch.randn(rows, ld, device=DEV, dtype=DT)[:, :cols]


def sweep():
    print(f"\n== sweep: square n x n x n products, FP32, {torch.cuda.get_device_name()}")
    print(f"{'n':>6} {'variant':<18} {'ld':>5} {'ms':>8} {'useful GFLOP/s':>15}  kernels")
    for n in (2001, 2002, 2003, 2004, 2047, 2048, 2049, 2050, 2052):
        useful = 2 * n ** 3
        up = round_up(n, 64)
        rows = [("as is", n, n)]
        if n % 16:
            rows.append(("storage to 16", n, round_up(n, 16)))
        if n % 4:                                    # 4 FP32 elements = 16 bytes
            rows.append(("problem to 4", round_up(n, 4), round_up(n, 4)))
        if n % 64:
            rows.append(("problem to 64", up, up))
        for label, size, ld in rows:
            a, b, c = (padded_view(size, size, ld) for _ in range(3))
            fn = lambda: torch.mm(a, b, out=c)
            ms = best_ms(fn)
            ks = kernels(fn)
            print(f"{n:>6} {label:<18} {ld:>5} {ms:>8.3f} {useful / ms / 1e6:>15.1f}  {' + '.join(ks)}")
            del a, b, c


# --------------------------------------------------------------- vocab
def vocab():
    d, tokens = 1024, 512
    print(f"\n== vocab: output layer, {tokens} tokens x width {d}, FP32")
    base = None
    for v in (50257, 50264, 50304):
        w = torch.randn(v, d, device=DEV, dtype=DT)
        x = torch.randn(tokens, d, device=DEV, dtype=DT)
        out = torch.empty(tokens, v, device=DEV, dtype=DT)
        fn = lambda: torch.mm(x, w.t(), out=out)
        ms = best_ms(fn)
        ks = kernels(fn)
        base = base or v
        print(f"  V = {v:>6} (+{v - base:>3}, {100 * (v / base - 1):.2f}% more work)  {ms:7.3f} ms  {' + '.join(ks)}")
        del w, x, out


if __name__ == "__main__":
    if "_walk_child" in sys.argv:
        walk_child()
        sys.exit()
    parts = sys.argv[1:] or ["walk", "sweep", "vocab"]
    torch.manual_seed(0)
    for p in parts:
        {"walk": walk, "sweep": sweep, "vocab": vocab}[p]()

"""triton_rmsnorm.py
Companion example for: topnotchnote.com/gpu/rmsnorm.html

Residual add + RMSNorm as one Triton kernel, the same operation as
rmsnorm_demo.hip:
    residual = x + residual            (written back: the next layer needs it)
    out      = residual / sqrt(mean(residual^2) + eps) * weight

One program handles one row. It walks the row in chunks of BLOCK_SIZE
columns twice: the first pass adds, stores the new residual and accumulates
the sum of squares in FP32; the second pass reads the residual back, scales
it and stores the output. BLOCK_SIZE is the chunk width, not a cache tile.

  1. correctness against a PyTorch reference, for several BLOCK_SIZEs and an
     odd hidden size that needs masking
  2. on a GPU Triton supports: a BLOCK_SIZE x num_warps sweep, printing
     time and achieved bandwidth for each setting

Triton supports Nvidia GPUs of compute capability 8.0+ and AMD GPUs with
ROCm 6.2+. On anything else, run step 1 in Triton's interpreter, which
executes the kernel on the CPU:

    TRITON_INTERPRET=1 python triton_rmsnorm.py

(With Triton 3.1 the interpreter's stores silently did nothing under NumPy
2.x; with NumPy 1.26 it worked. If every check below fails, check your NumPy
version.)

Run on a supported GPU:  python triton_rmsnorm.py
"""
import os

import torch
import triton
import triton.language as tl

INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"


@triton.jit
def add_rmsnorm_kernel(x_ptr, res_ptr, w_ptr, out_ptr, n_cols, eps,
                       BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)                       # one program per row
    x_row = x_ptr + row * n_cols
    res_row = res_ptr + row * n_cols
    out_row = out_ptr + row * n_cols

    # Pass 1: add the residual, store it, accumulate the sum of squares.
    acc = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for start in range(0, n_cols, BLOCK_SIZE):
        cols = start + tl.arange(0, BLOCK_SIZE)
        mask = cols < n_cols                     # the last chunk may be partial
        x = tl.load(x_row + cols, mask=mask, other=0.0)
        r = tl.load(res_row + cols, mask=mask, other=0.0)
        s = x + r                                # FP16 add, as the residual is stored
        tl.store(res_row + cols, s, mask=mask)
        s32 = s.to(tl.float32)                   # square and sum in FP32
        acc += s32 * s32
    rstd = 1.0 / tl.sqrt(tl.sum(acc, axis=0) / n_cols + eps)

    # Pass 2: read the residual back, scale, store the output.
    for start in range(0, n_cols, BLOCK_SIZE):
        cols = start + tl.arange(0, BLOCK_SIZE)
        mask = cols < n_cols
        s = tl.load(res_row + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(out_row + cols, (s * rstd * w).to(out_ptr.dtype.element_ty), mask=mask)


def add_rmsnorm(x, residual, weight, eps=1e-6, block_size=1024, num_warps=4):
    """Updates residual in place and returns the normalized output."""
    rows, n_cols = x.shape
    out = torch.empty_like(x)
    add_rmsnorm_kernel[(rows,)](x, residual, weight, out, n_cols, eps,
                                BLOCK_SIZE=block_size, num_warps=num_warps)
    return out


def reference(x, residual, weight, eps=1e-6):
    s = x + residual                                     # FP16, like the kernel
    s32 = s.float()
    rstd = torch.rsqrt(s32.pow(2).mean(-1, keepdim=True) + eps)
    return s, (s32 * rstd * weight.float()).to(x.dtype)


def check(device):
    torch.manual_seed(0)
    dtype = torch.float32 if INTERPRET else torch.float16  # the interpreter runs on NumPy
    for n_cols in (1000, 4096):                            # 1000: the last chunk is partial
        x = torch.randn(8, n_cols, device=device, dtype=dtype)
        res = torch.randn(8, n_cols, device=device, dtype=dtype)
        w = torch.rand(n_cols, device=device, dtype=dtype) + 0.5
        want_res, want_out = reference(x, res, w)
        for bs in (256, 1024):
            r = res.clone()
            out = add_rmsnorm(x, r, w, block_size=bs)
            err = max((out - want_out).abs().max().item(), (r - want_res).abs().max().item())
            print(f"  hidden {n_cols:5d}, BLOCK_SIZE {bs:5d}: max error {err:.2e}")


def sweep():
    rows, n_cols = 4096, 4096
    x = torch.randn(rows, n_cols, device="cuda", dtype=torch.float16)
    res = torch.randn_like(x)
    w = torch.rand(n_cols, device="cuda", dtype=torch.float16) + 0.5
    moved = 4 * x.numel() * x.element_size()  # read x, read residual, write residual, write out
    # (pass 2 reads the residual a second time; on most GPUs that re-read is
    # served by the L2 cache, but count it if you want the pessimistic number)
    print(f"\n{rows} x {n_cols} FP16, counting {moved / 1e6:.0f} MB per call")
    print(f"{'BLOCK_SIZE':>10} {'num_warps':>9} {'time (us)':>10} {'GB/s':>8}")
    for bs in (256, 512, 1024, 2048, 4096):
        for nw in (1, 2, 4, 8, 16):
            ms = triton.testing.do_bench(lambda: add_rmsnorm(x, res, w, block_size=bs, num_warps=nw))
            print(f"{bs:>10} {nw:>9} {ms * 1e3:>10.1f} {moved / (ms * 1e6):>8.1f}")


if __name__ == "__main__":
    device = "cpu" if INTERPRET else "cuda"
    print("1. correctness" + (" (interpreter, FP32)" if INTERPRET else ""))
    check(device)
    if not INTERPRET:
        sweep()

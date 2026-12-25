"""Attention as three matrices: every tensor shape, end to end.

Companion to https://topnotchnote.com/attention/qkv_shapes

What it does:
  1. Runs one multi-head attention layer by hand, step by step, and prints
     the shape, the stride and whether each step copied memory or not.
  2. Checks the hand-written result against PyTorch's
     F.scaled_dot_product_attention and nn.MultiheadAttention (same weights).
  3. Prints the FLOP and byte count of every step for the series' fixed
     configuration (batch 8, 16 heads, sequence 4096, head size 64), which is
     too big to run on a small card, so it is computed, not run.
  4. Shows how the K and V shapes change with grouped-query attention, using
     the Llama 3 8B configuration (32 query heads, 8 key/value heads).

Run:
  python qkv_shapes.py                 # small run: sequence 256, on GPU if present
  python qkv_shapes.py --seq 1024      # any sequence length that fits
Works the same on CUDA and ROCm builds of PyTorch (ROCm uses the "cuda" device name).
"""

import argparse
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def show(name, t, note=""):
    shape = "[" + ", ".join(str(s) for s in t.shape) + "]"
    print(f"  {name:<22} {shape:<22} stride={str(t.stride()):<26} {note}")


def attention_by_hand(x, Wq, Wk, Wv, Wo, H, verbose=True):
    B, N, D = x.shape
    d = D // H
    p = show if verbose else (lambda *a, **k: None)

    p("x", x, "input: one row per token")
    # 1. three projections: each is one GEMM with M = B*N, N = D, K = D
    Q = torch.matmul(x, Wq)
    K = torch.matmul(x, Wk)
    V = torch.matmul(x, Wv)
    p("Q = x Wq", Q)
    p("K = x Wk", K)
    p("V = x Wv", V)

    # 2. split the model dimension into H heads of size d
    Qv = Q.view(B, N, H, d)
    p("Q.view(B,N,H,d)", Qv, f"same memory: {Qv.data_ptr() == Q.data_ptr()}")
    Qh = Qv.transpose(1, 2)
    p("  .transpose(1,2)", Qh, f"same memory: {Qh.data_ptr() == Q.data_ptr()}, "
                               f"contiguous: {Qh.is_contiguous()}")
    Kh = K.view(B, N, H, d).transpose(1, 2)
    Vh = V.view(B, N, H, d).transpose(1, 2)

    # 3. scores: a batched GEMM, B*H independent (N x d) times (d x N) products
    S = torch.matmul(Qh, Kh.transpose(-2, -1)) / math.sqrt(d)
    p("S = Q K^T / sqrt(d)", S, "one N x N matrix per (batch, head)")

    # 4. softmax along the last axis: each row sums to 1, shape unchanged
    P = torch.softmax(S, dim=-1)
    p("P = softmax(S)", P, f"row sums ~ 1: {torch.allclose(P.sum(-1), torch.ones_like(P.sum(-1)), atol=1e-4)}")

    # 5. weighted sum of values: another batched GEMM, (N x N) times (N x d)
    O = torch.matmul(P, Vh)
    p("O = P V", O)

    # 6. merge the heads back and apply the output projection
    Om = O.transpose(1, 2)
    p("O.transpose(1,2)", Om, f"contiguous: {Om.is_contiguous()}")
    Om2 = Om.reshape(B, N, D)
    p("  .reshape(B,N,D)", Om2, f"same memory: {Om2.data_ptr() == Om.data_ptr()} (reshape copied)")
    Om = Om2
    y = torch.matmul(Om, Wo)
    p("y = O Wo", y, "output: same shape as x")
    return y, Qh, Kh, Vh, O


def check(args, device, dtype):
    torch.manual_seed(0)
    B, N, H, d = args.batch, args.seq, args.heads, args.head_dim
    D = H * d
    x = torch.randn(B, N, D, device=device, dtype=dtype)
    # weights stored as D x D so that Q = x Wq (row-vector convention, as in the paper)
    Wq, Wk, Wv, Wo = (torch.randn(D, D, device=device, dtype=dtype) / math.sqrt(D) for _ in range(4))

    print(f"\nShapes, B={B} N={N} H={H} d={d} D=H*d={D}, {dtype} on {device}:")
    y, Qh, Kh, Vh, O = attention_by_hand(x, Wq, Wk, Wv, Wo, H)

    # PyTorch's fused attention on the same per-head Q, K, V
    O_ref = F.scaled_dot_product_attention(Qh, Kh, Vh)
    print(f"\nmax |O - F.scaled_dot_product_attention|  = {(O - O_ref).abs().max().item():.2e}")

    # nn.MultiheadAttention stores Wq, Wk, Wv stacked as in_proj_weight and
    # computes x W^T, so load the transposes.
    mha = nn.MultiheadAttention(D, H, bias=False, batch_first=True).to(device, dtype)
    with torch.no_grad():
        mha.in_proj_weight.copy_(torch.cat([Wq.T, Wk.T, Wv.T], dim=0))
        mha.out_proj.weight.copy_(Wo.T)
        y_ref, _ = mha(x, x, x, need_weights=False)
    print(f"max |y - nn.MultiheadAttention|          = {(y - y_ref).abs().max().item():.2e}")


def fmt_bytes(b):
    for unit in ("B", "KiB", "MiB", "GiB"):
        if b < 1024 or unit == "GiB":
            return f"{b:.1f} {unit}" if unit != "B" else f"{b} B"
        b /= 1024


def cost_table(B, N, H, d, bytes_per=2):
    D = H * d
    print(f"\nCost for B={B} N={N} H={H} d={d} D={D}, {bytes_per}-byte elements (computed, not run):")
    print(f"  {'step':<26}{'GEMM shape (M x N x K) x batch':<34}{'GFLOP':>9}{'output':>12}")
    rows = [
        ("Q, K, V projections", f"({B*N} x {D} x {D}) x 3", 3 * 2 * B * N * D * D, 3 * B * N * D),
        ("S = Q K^T", f"({N} x {N} x {d}) x {B*H}", 2 * B * H * N * N * d, B * H * N * N),
        ("P = softmax(S)", "not a GEMM", 0, B * H * N * N),
        ("O = P V", f"({N} x {d} x {N}) x {B*H}", 2 * B * H * N * N * d, B * H * N * d),
        ("output projection", f"({B*N} x {D} x {D})", 2 * B * N * D * D, B * N * D),
    ]
    for name, shape, flops, elems in rows:
        print(f"  {name:<26}{shape:<34}{flops/1e9:>9.1f}{fmt_bytes(elems*bytes_per):>12}")
    total = sum(r[2] for r in rows)
    attn = rows[1][2] + rows[3][2]
    print(f"  total {total/1e9:.1f} GFLOP; the two attention GEMMs are {100*attn/total:.0f}% of it")
    qkv = 3 * B * N * D
    s = B * H * N * N
    print(f"  Q, K and V together: {fmt_bytes(qkv*bytes_per)};  S: {fmt_bytes(s*bytes_per)}, "
          f"{s/qkv:.1f}x larger (= N / (3 d) = {N}/{3*d})")


def gqa_shapes():
    # Llama 3 8B (Llama 3 paper, Table 3): model dim 4096, 32 heads, 8 key/value heads
    D, Hq, Hkv = 4096, 32, 8
    d = D // Hq
    B, N = 1, 8
    print(f"\nGrouped-query attention, Llama 3 8B shape (D={D}, {Hq} query heads, {Hkv} key/value heads, d={d}):")
    q = torch.zeros(B, Hq, N, d)
    k = torch.zeros(B, Hkv, N, d)
    v = torch.zeros(B, Hkv, N, d)
    o = F.scaled_dot_product_attention(q, k, v, enable_gqa=True)
    show("Q", q, f"from a {D} x {Hq*d} weight")
    show("K", k, f"from a {D} x {Hkv*d} weight")
    show("V", v, f"from a {D} x {Hkv*d} weight")
    show("O", o, f"each K/V head serves {Hq//Hkv} query heads")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--head-dim", type=int, default=64)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    check(args, device, torch.float32)
    cost_table(B=8, N=4096, H=16, d=64)       # the series' fixed configuration
    gqa_shapes()


if __name__ == "__main__":
    main()

"""Self-attention from scratch: loops, NumPy, PyTorch.

Companion to https://topnotchnote.com/attention/self_attention

What it does:
  1. Works one tiny example (3 tokens, head size 2) and prints every number:
     the scores, the softmax weights and the output, so you can check it by hand.
  2. Writes single-head self-attention three ways (plain Python loops, NumPy,
     PyTorch) and checks that all three, and F.scaled_dot_product_attention,
     give the same answer.
  3. Tests two properties: every output row is a weighted average of the value
     rows, and shuffling the tokens only shuffles the output (attention alone
     does not see token order).
  4. Measures what the 1/sqrt(d) scale does to the softmax at head size 64.
  5. Times the three versions, on the CPU and on the GPU if there is one.

Run:
  python self_attention.py              # everything
  python self_attention.py --no-time    # skip the timings
Works the same on CUDA and ROCm builds of PyTorch (ROCm uses the "cuda" device name).
"""

import argparse
import math
import time

import numpy as np
import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Three implementations of the same function:
#     O = softmax(Q K^T / sqrt(d)) V
# Q, K, V are N x d: one row per token. O is N x d.
# ---------------------------------------------------------------------------

def attention_loops(Q, K, V):
    """Plain Python, one query at a time. Q, K, V are lists of lists."""
    N, d = len(Q), len(Q[0])
    scale = 1.0 / math.sqrt(d)
    O = []
    for i in range(N):                      # one query row
        # scores: dot product of query i with every key
        s = [sum(Q[i][c] * K[j][c] for c in range(d)) * scale for j in range(N)]
        # softmax over the N scores (subtract the max first: see page 5)
        m = max(s)
        e = [math.exp(x - m) for x in s]
        total = sum(e)
        p = [x / total for x in e]
        # output: weighted sum of the value rows
        O.append([sum(p[j] * V[j][c] for j in range(N)) for c in range(d)])
    return O


def attention_numpy(Q, K, V):
    """NumPy, all queries at once: two matrix products and a row softmax."""
    d = Q.shape[-1]
    S = np.matmul(Q, K.T) / np.sqrt(d)      # N x N
    S = S - S.max(axis=-1, keepdims=True)
    P = np.exp(S)
    P = P / P.sum(axis=-1, keepdims=True)   # each row sums to 1
    return np.matmul(P, V)                  # N x d


def attention_torch(Q, K, V):
    """PyTorch, same three lines; runs on whatever device the tensors are on."""
    d = Q.shape[-1]
    S = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d)
    P = torch.softmax(S, dim=-1)
    return torch.matmul(P, V)


# ---------------------------------------------------------------------------

def tiny_example():
    print("1. A tiny example: 3 tokens, head size d = 2")
    Q = np.array([[1.0, 0.0],
                  [0.0, 1.0],
                  [1.0, 1.0]])
    K = np.array([[1.0, 0.0],
                  [0.0, 1.0],
                  [1.0, 1.0]])
    V = np.array([[10.0, 0.0],
                  [0.0, 10.0],
                  [5.0, 5.0]])
    S = np.matmul(Q, K.T) / np.sqrt(2)
    P = np.exp(S - S.max(axis=-1, keepdims=True))
    P /= P.sum(axis=-1, keepdims=True)
    O = np.matmul(P, V)
    np.set_printoptions(precision=3, suppress=True)
    print("   Q = K =\n", Q, "\n   V =\n", V)
    print("   S = Q K^T / sqrt(2) =\n", S)
    print("   P = softmax(S), row by row =\n", P)
    print("   row sums of P:", P.sum(axis=-1))
    print("   O = P V =\n", O)
    print()


def three_versions_agree(dev):
    print("2. Three implementations, one answer (N = 128, d = 64, float64)")
    g = torch.Generator().manual_seed(0)
    Q, K, V = (torch.randn(128, 64, generator=g, dtype=torch.float64) for _ in range(3))
    o_loop = np.array(attention_loops(Q.tolist(), K.tolist(), V.tolist()))
    o_np = attention_numpy(Q.numpy(), K.numpy(), V.numpy())
    o_t = attention_torch(Q, K, V).numpy()
    o_ref = F.scaled_dot_product_attention(Q[None], K[None], V[None])[0].numpy()
    print(f"   max |loops - numpy|                       = {np.abs(o_loop - o_np).max():.2e}")
    print(f"   max |numpy - torch|                       = {np.abs(o_np - o_t).max():.2e}")
    print(f"   max |torch - F.scaled_dot_product_attention| = {np.abs(o_t - o_ref).max():.2e}")
    print()


def properties():
    print("3. Two properties you can test (N = 256, D = 64, one head, float64)")
    g = torch.Generator().manual_seed(1)
    N, D = 256, 64
    x = torch.randn(N, D, generator=g, dtype=torch.float64)
    Wq, Wk, Wv = (torch.randn(D, D, generator=g, dtype=torch.float64) / math.sqrt(D)
                  for _ in range(3))

    def self_attention(x):
        # "self": queries, keys and values all come from the same x
        return attention_torch(torch.matmul(x, Wq), torch.matmul(x, Wk), torch.matmul(x, Wv))

    O = self_attention(x)
    V = torch.matmul(x, Wv)
    inside = bool(((O >= V.min(dim=0).values - 1e-12) &
                   (O <= V.max(dim=0).values + 1e-12)).all())
    print(f"   every output value lies between the min and max of its V column: {inside}")

    perm = torch.randperm(N, generator=g)
    O_perm = self_attention(x[perm])
    diff = (O_perm - O[perm]).abs().max().item()
    print(f"   shuffle the tokens: max |attn(x[perm]) - attn(x)[perm]| = {diff:.2e}")

    pos = torch.randn(N, D, generator=g, dtype=torch.float64)
    O_pos = self_attention(x + pos)
    O_pos_perm = self_attention(x[perm] + pos)       # same positions, tokens moved
    diff_pos = (O_pos_perm - O_pos[perm]).abs().max().item()
    print(f"   add a position vector per slot, then shuffle: difference = {diff_pos:.2e}")
    print()


def scale_effect():
    print("4. What 1/sqrt(d) does (d = 64, N = 4096 keys, q and k ~ N(0, 1), 256 queries)")
    g = torch.Generator().manual_seed(2)
    d, N = 64, 4096
    q = torch.randn(256, d, generator=g, dtype=torch.float64)
    k = torch.randn(N, d, generator=g, dtype=torch.float64)
    raw = torch.matmul(q, k.T)
    for name, S in (("no scale", raw), ("divided by sqrt(d)", raw / math.sqrt(d))):
        P = torch.softmax(S, dim=-1)
        top = P.max(dim=-1).values.mean().item()
        ent = -(P * torch.log(P.clamp_min(1e-300))).sum(dim=-1).mean().item()
        eff = math.exp(ent)
        print(f"   {name:<20} score std {S.std().item():6.2f}   "
              f"largest weight per row {top:6.3f}   "
              f"effective keys per row exp(entropy) {eff:8.1f} of {N}")
    print()


def bench(fn, sync, reps):
    fn()
    sync()
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        sync()
        times.append(time.perf_counter() - t0)
    return sorted(times)[len(times) // 2]


def timings(dev):
    print("5. Timings, one head, d = 64, float32 (median of several runs)")
    nosync = lambda: None
    gsync = torch.cuda.synchronize if dev == "cuda" else nosync
    print(f"   {'N':>6} {'loops':>10} {'numpy':>10} {'torch cpu':>10} "
          f"{'torch ' + dev:>11} {'sdpa ' + dev:>11}")
    for N in (256, 1024, 4096):
        g = torch.Generator().manual_seed(3)
        Q, K, V = (torch.randn(N, 64, generator=g) for _ in range(3))
        Qn, Kn, Vn = Q.numpy(), K.numpy(), V.numpy()
        row = [f"{N:>6}"]
        if N == 256:
            Ql, Kl, Vl = Q.tolist(), K.tolist(), V.tolist()
            row.append(f"{bench(lambda: attention_loops(Ql, Kl, Vl), nosync, 1) * 1e3:9.0f}ms")
        else:
            row.append(f"{'-':>10}")
        row.append(f"{bench(lambda: attention_numpy(Qn, Kn, Vn), nosync, 5) * 1e3:8.2f}ms")
        row.append(f"{bench(lambda: attention_torch(Q, K, V), nosync, 5) * 1e3:8.2f}ms")
        if dev != "cpu":
            Qg, Kg, Vg = Q.to(dev), K.to(dev), V.to(dev)
            row.append(f"{bench(lambda: attention_torch(Qg, Kg, Vg), gsync, 20) * 1e3:9.2f}ms")
            row.append(f"{bench(lambda: F.scaled_dot_product_attention(Qg[None], Kg[None], Vg[None]), gsync, 20) * 1e3:9.2f}ms")
        print("   " + " ".join(row))
    if dev != "cpu":
        report_sdpa_backends(dev)
    print()


def report_sdpa_backends(dev):
    """Which fused kernels can F.scaled_dot_product_attention use on this GPU?"""
    import warnings
    from torch.nn.attention import sdpa_kernel, SDPBackend
    q = torch.randn(1, 1, 256, 64, device=dev)
    for b in (SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try:
                with sdpa_kernel(b):
                    F.scaled_dot_product_attention(q, q, q)
                torch.cuda.synchronize()
                status = "available"
            except RuntimeError:
                why = [str(x.message) for x in w if "only supports" in str(x.message)]
                status = "not available" + (f": {why[0]}" if why else "")
        print(f"   sdpa backend {b.name:<20} {status}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-time", action="store_true", help="skip the timings")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {torch.cuda.get_device_name(0) if dev == 'cuda' else 'cpu'}, "
          f"torch {torch.__version__}, numpy {np.__version__}\n")
    tiny_example()
    three_versions_agree(dev)
    properties()
    scale_effect()
    if not args.no_time:
        timings(dev)


if __name__ == "__main__":
    main()

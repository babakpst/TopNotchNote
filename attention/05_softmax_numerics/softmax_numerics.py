"""Softmax numerics: why you subtract the max before you exponentiate.

Companion to https://topnotchnote.com/attention/softmax_numerics

What it does:
  1. Finds, for each floating-point format, the largest score whose exponential
     is still finite, and the score below which the exponential rounds to zero.
  2. Works one 4-score row three ways in FP16: the plain formula (NaN), the
     formula after subtracting the row maximum, and an all-negative row (0/0).
  3. Tries four shifts (none, mean, max - 20, max) on random rows.
  4. Collects the raw attention scores of GPT-2 medium and counts how many
     rows the plain formula would get wrong in FP16 and FP32.
  5. Adds a row of ones term by term in FP16, BF16 and FP32: the running sum
     stops growing long before 4,096 terms.
  6. Shows two mask traps: -1e9 does not fit in FP16, and a row that is all
     -inf stays NaN even after subtracting the max.
  7. Times the extra pass over the row that finding the maximum costs.

Run:
  python softmax_numerics.py               # everything, about a minute on a small GPU
  python softmax_numerics.py --skip-gpt2   # without the GPT-2 check (needs `transformers`)
Works the same on CUDA and ROCm builds of PyTorch (ROCm uses the "cuda" device name).
"""

import argparse
import math
import os
import time

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

import torch

FORMATS = {"FP16": torch.float16, "BF16": torch.bfloat16, "FP32": torch.float32, "FP64": torch.float64}


def softmax_plain(s):
    """The formula as written. Overflows as soon as one score is too large."""
    e = torch.exp(s)
    return e / e.sum(-1, keepdim=True)


def softmax_shifted(s):
    """The same value on paper: every exponent is now <= 0, every exp <= 1."""
    e = torch.exp(s - s.amax(-1, keepdim=True))
    return e / e.sum(-1, keepdim=True)


def fmt(t):
    return "[" + ", ".join(f"{x:.4g}" for x in t.tolist()) + "]"


# ---------------------------------------------------------------------------
# 1. Where exp() stops working
# ---------------------------------------------------------------------------

def limits():
    print("1. The range of exp() in each format")
    print("   format   largest value   largest safe score   score where exp becomes 0")
    for name, dt in FORMATS.items():
        # Bisect on the score itself, held in the format under test.
        def edge(lo, hi, good):
            for _ in range(200):
                mid = torch.tensor((lo + hi) / 2, dtype=dt).item()
                if mid in (lo, hi):
                    break
                lo, hi = (mid, hi) if good(mid) else (lo, mid)
            return lo, hi
        top, _ = edge(0.0, 1000.0, lambda v: torch.isfinite(torch.exp(torch.tensor(v, dtype=dt))).item())
        _, z = edge(-1000.0, 0.0, lambda v: torch.exp(torch.tensor(v, dtype=dt)).item() == 0)
        print(f"   {name:6s}  {torch.finfo(dt).max:13.4g}  {top:19.5g}  {z:26.5g}")
    print()


# ---------------------------------------------------------------------------
# 2. One row by hand
# ---------------------------------------------------------------------------

def one_row():
    print("2. One row of four scores in FP16")
    s = torch.tensor([12.0, 11.0, 9.0, 2.0], dtype=torch.float16)
    e = torch.exp(s)
    print("   scores           ", fmt(s))
    print("   exp              ", fmt(e), " sum", f"{e.sum().item():.4g}")
    print("   plain softmax    ", fmt(softmax_plain(s)))
    d = s - s.max()
    e = torch.exp(d)
    print("   minus the max    ", fmt(d))
    print("   exp              ", fmt(e), " sum", f"{e.sum().item():.4g}")
    print("   shifted softmax  ", fmt(softmax_shifted(s)))
    print("   FP64 reference   ", fmt(torch.softmax(s.double(), -1)))
    s = torch.tensor([-20.0, -21.0, -23.0, -30.0], dtype=torch.float16)
    print("   very negative row", fmt(s))
    print("   exp              ", fmt(torch.exp(s)))
    print("   plain softmax    ", fmt(softmax_plain(s)))
    print("   shifted softmax  ", fmt(softmax_shifted(s)))
    print("   FP64 reference   ", fmt(torch.softmax(s.double(), -1)))
    print()


# ---------------------------------------------------------------------------
# 3. Why the max and not some other number
# ---------------------------------------------------------------------------

def which_shift():
    print("3. Which number to subtract: 10,000 random rows of 64 scores, std 8, FP16")
    g = torch.Generator().manual_seed(0)
    s = (torch.randn(10_000, 64, generator=g) * 8).half()
    ref = torch.softmax(s.double(), -1)
    m = s.amax(-1, keepdim=True)
    for name, a in (("nothing", torch.zeros_like(m)), ("the mean", s.float().mean(-1, keepdim=True).half()),
                    ("the max minus 20", m - 20), ("the max", m), ("the max plus 20", m + 20)):
        e = torch.exp(s - a)
        p = e / e.sum(-1, keepdim=True)
        bad = ~torch.isfinite(p).all(-1)
        err = (p.double() - ref).abs().amax(-1)[~bad]
        worst = f"{err.max():.1e}" if len(err) else "-"
        print(f"   subtract {name:17s}: {bad.sum().item():6,d} rows with NaN or inf;"
              f" worst error in the others {worst}")
    print()


# ---------------------------------------------------------------------------
# 4. Real scores
# ---------------------------------------------------------------------------

TEXT = ("The river runs past the old mill, under two stone bridges and through the town, "
        "where the market opens every Saturday morning before the sun is fully up. ")


def gpt2_scores(dev, ntok):
    print("4. The raw scores of GPT-2 medium")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained("gpt2-medium")
    model = AutoModelForCausalLM.from_pretrained("gpt2-medium").float().to(dev).eval()
    import inspect
    text = TEXT + " ".join((inspect.getdoc(f) or "") for f in (torch.softmax, torch.matmul, torch.nn.Transformer))
    ids = tok(text, return_tensors="pt", truncation=True, max_length=ntok).input_ids.to(dev)
    N = ids.shape[1]
    keep = torch.ones(N, N, dtype=torch.bool, device=dev).tril()
    inputs, hooks = {}, []
    for i, blk in enumerate(model.transformer.h):
        hooks.append(blk.attn.c_attn.register_forward_hook(lambda mod, a, out, i=i: inputs.__setitem__(i, out)))
    with torch.no_grad():
        model(ids)
    for h in hooks:
        h.remove()
    H, d = model.config.n_head, model.config.n_embd // model.config.n_head
    tops, tops_unscaled, per_layer, plain_bad, shift_bad, worst = [], [], [], 0, 0, 0.0
    rows = 0
    for i in range(len(inputs)):
        q, k, _ = inputs[i][0].split(H * d, dim=-1)
        q, k = (t.view(N, H, d).transpose(0, 1) for t in (q, k))
        raw = torch.matmul(q, k.transpose(1, 2))
        s = (raw / math.sqrt(d)).masked_fill(~keep, float("-inf"))
        top = s.amax(-1).flatten()
        tops.append(top)
        tops_unscaled.append(top * math.sqrt(d))
        per_layer.append(top.max().item())
        h = s.half()
        ref = torch.softmax(s.double(), -1)
        plain_bad += (~torch.isfinite(softmax_plain(h)).all(-1)).sum().item()
        p = softmax_shifted(h)
        shift_bad += (~torch.isfinite(p).all(-1)).sum().item()
        worst = max(worst, (p.double() - ref).abs().max().item())
        rows += top.numel()
    t, u = torch.cat(tops), torch.cat(tops_unscaled)
    print(f"   {N} tokens x {len(inputs)} layers x {H} heads = {rows:,} rows; head size {d}")
    print(f"   row maximum: median {t.median():.1f}, 99th percentile {t.quantile(0.99):.1f}, largest {t.max():.1f},"
          f" smallest {t.min():.1f}")
    print(f"   rows whose maximum is above the FP16 limit (11.09): {(t > 11.0898).float().mean():.2%}")
    print(f"   rows whose maximum is above the FP32 limit (88.72): {(t > 88.7228).float().mean():.2%}")
    print(f"   FP16 plain softmax: {plain_bad:,} rows with NaN ({plain_bad/rows:.2%})")
    print(f"   FP16 shifted softmax: {shift_bad:,} rows with NaN; worst weight error {worst:.1e}")
    print(f"   without the 1/sqrt(d) scaling: above 11.09 {(u > 11.0898).float().mean():.2%},"
          f" above 88.72 {(u > 88.7228).float().mean():.2%}, largest {u.max():.0f}")
    print("   largest score in each layer:", " ".join(f"{x:.1f}" for x in per_layer))
    edges = [-math.inf, 0, 2, 4, 6, 8, 10, 11.0898, 14, 18, 24, math.inf]
    hist = [((t > a) & (t <= b)).float().mean().item() for a, b in zip(edges, edges[1:])]
    print("   share of rows by maximum:", "  ".join(f"<={b:g}: {x:.2%}" for b, x in zip(edges[1:], hist)))
    del model, inputs
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    print()


# ---------------------------------------------------------------------------
# 5. The other half: the running sum
# ---------------------------------------------------------------------------

def running_sum(dev):
    N = 4096
    print(f"5. Adding {N:,} equal terms one at a time (a row where every score ties)")
    for name in ("FP16", "BF16", "FP32"):
        dt = FORMATS[name]
        one, total, stall = torch.ones((), dtype=dt), torch.zeros((), dtype=dt), None
        for i in range(N):
            new = total + one
            if stall is None and new.item() == total.item():
                stall = i
            total = new
        w = (one / total).item() * N
        print(f"   {name}: sum = {total.item():,.0f}" + (f" (stops growing after {stall:,} terms)" if stall else "")
              + f"; the {N:,} weights add up to {w:g}")
    for name in ("FP16", "BF16"):
        t = torch.ones(N, dtype=FORMATS[name])
        while len(t) > 1:                              # add neighbours, then neighbours of those
            t = t[0::2] + t[1::2]
        print(f"   {name}, added in pairs instead: sum = {t.item():,.0f}")
    s = torch.zeros(N, dtype=torch.float16, device=dev)
    p = torch.softmax(s, -1)
    print(f"   torch.softmax on the same row in FP16 ({dev.type}): weights add up to {p.double().sum().item():g}")
    print()


# ---------------------------------------------------------------------------
# 6. Masks
# ---------------------------------------------------------------------------

def mask_traps(dev):
    print("6. Two mask traps")
    s = torch.zeros(1, 4, dtype=torch.float16, device=dev)
    m = torch.tensor([[False, False, True, True]], device=dev)
    try:
        s.masked_fill(m, -1e9)
        print("   masked_fill(mask, -1e9) in FP16: no error")
    except RuntimeError as e:
        print("   masked_fill(mask, -1e9) in FP16 raises:", str(e).splitlines()[0])
    print("   -inf:", fmt(softmax_shifted(s.masked_fill(m, float("-inf")))[0]))
    row = torch.full((4,), float("-inf"), device=dev)
    print("   a row of all -inf, minus its max:", fmt(row - row.max()), " softmax:", fmt(softmax_shifted(row)))
    print("   torch.softmax on it:", fmt(torch.softmax(row, -1)))
    print()


# ---------------------------------------------------------------------------
# 7. Cost
# ---------------------------------------------------------------------------

def bench(fn, reps=20, rounds=5):
    fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(rounds):
        t0 = time.perf_counter()
        for _ in range(reps):
            fn()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) / reps * 1e3)
    return min(times), max(times)


def cost(dev):
    print("7. What the maximum costs")
    if dev.type != "cuda":
        print("   (no GPU: skipping timings)\n")
        return
    H = 16
    print(f"   {torch.cuda.get_device_name(0)}, FP32, batch 1, {H} heads; ms per call, fastest-slowest of 5 rounds")
    for N in (1024, 2048):
        s = torch.randn(H, N, N, device=dev)
        print(f"   N = {N}: score matrix {s.numel()*4/2**20:.0f} MiB")
        for name, fn in (("row maximum alone", lambda: s.amax(-1, keepdim=True)),
                         ("plain, separate ops", lambda: softmax_plain(s)),
                         ("shifted, separate ops", lambda: softmax_shifted(s)),
                         ("torch.softmax (one kernel)", lambda: torch.softmax(s, -1))):
            lo, hi = bench(fn)
            print(f"     {name:27s} {lo:7.2f} - {hi:.2f}")
        del s
        torch.cuda.empty_cache()
    print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-gpt2", action="store_true", help="skip the GPT-2 medium check")
    ap.add_argument("--tokens", type=int, default=512, help="tokens in the GPT-2 check")
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {dev}" + (f" ({torch.cuda.get_device_name(0)})" if dev.type == "cuda" else ""))
    print(f"PyTorch {torch.__version__}\n")
    limits()
    one_row()
    which_shift()
    if not args.skip_gpt2:
        gpt2_scores(dev, args.tokens)
    running_sum(dev)
    mask_traps(dev)
    cost(dev)


if __name__ == "__main__":
    main()

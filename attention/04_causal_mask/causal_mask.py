"""Causal masking: why a decoder can't look forward.

Companion to https://topnotchnote.com/attention/causal_mask

What it does:
  1. Works a tiny example (5 tokens) and prints the scores, the masked scores
     and the softmax weights, plus what goes wrong if you zero the weights
     after the softmax instead of masking the scores before it.
  2. Checks the mask in a real model: changes one token in the middle of a
     GPT-2 medium input and measures how much the outputs before and after it move.
  3. Trains the same tiny character-level transformer twice, with and without
     the causal mask, and compares the training loss with an honest loss in
     which every position sees only the text before it.
  4. Shows three PyTorch mask conventions that bite: True means "keep" in
     scaled_dot_product_attention but "block" in nn.MultiheadAttention;
     is_causal aligns the triangle to the top left when the query is shorter
     than the key; a row with every key masked gives NaN.
  5. Counts what the mask costs in the plain version and times it.

Run:
  python causal_mask.py                 # everything
  python causal_mask.py --skip-train    # skip the two training runs (~3 min on a small GPU)
  python causal_mask.py --skip-gpt2     # skip the GPT-2 medium check (needs `transformers`)
Works the same on CUDA and ROCm builds of PyTorch (ROCm uses the "cuda" device name).
"""

import argparse
import math
import pathlib
import sysconfig
import time

import os
import warnings

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
warnings.filterwarnings("ignore", message=".*(Memory efficient|Flash attention|Torch was not compiled|kernel not used).*")

import torch
import torch.nn as nn
import torch.nn.functional as F


def causal_mask(L, S=None, device=None):
    """Boolean mask, True where query i may look at key j (j <= i)."""
    S = L if S is None else S
    return torch.ones(L, S, dtype=torch.bool, device=device).tril()


# ---------------------------------------------------------------------------
# 1. A tiny example
# ---------------------------------------------------------------------------

def show(name, M, fmt="{:6.2f}"):
    print(f"   {name}")
    for row in M.tolist():
        print("     " + " ".join("  -inf" if x == float("-inf") else fmt.format(x) for x in row))


def tiny_example():
    print("1. A tiny example: 5 tokens, head size 2")
    torch.manual_seed(0)
    N, d = 5, 2
    Q = torch.randn(N, d)
    K = torch.randn(N, d)
    S = torch.matmul(Q, K.T) / math.sqrt(d)
    show("scores S = Q K^T / sqrt(d)", S)
    Sm = S.masked_fill(~causal_mask(N), float("-inf"))
    show("masked scores (key j > query i set to -inf)", Sm)
    P = torch.softmax(Sm, dim=-1)
    show("weights P = softmax(masked scores), row by row", P)
    print("   row sums:", " ".join(f"{x:.3f}" for x in P.sum(-1).tolist()))

    # The wrong way: softmax over all keys, then zero the future ones.
    P_wrong = torch.softmax(S, dim=-1) * causal_mask(N)
    print("   zeroing after the softmax instead, row sums:",
          " ".join(f"{x:.3f}" for x in P_wrong.sum(-1).tolist()))

    # Changing a later token must not change an earlier output.
    V = torch.randn(N, d)
    O = torch.matmul(P, V)
    K2, V2 = K.clone(), V.clone()
    K2[3:] += 5.0
    V2[3:] += 5.0
    O2 = torch.matmul(torch.softmax((torch.matmul(Q, K2.T) / math.sqrt(d)).masked_fill(~causal_mask(N), float("-inf")), -1), V2)
    print(f"   change keys and values of tokens 3-4: rows 0-2 move by {(O2[:3]-O[:3]).abs().max():.1e},"
          f" rows 3-4 by {(O2[3:]-O[3:]).abs().max():.2f}")
    print()


# ---------------------------------------------------------------------------
# 2. The mask in a real model
# ---------------------------------------------------------------------------

TEXT = ("The river runs past the old mill, under two stone bridges and through the town, "
        "where the market opens every Saturday morning before the sun is fully up.")


def gpt2_check(dev):
    print("2. GPT-2 medium: change one token, see which outputs move")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained("gpt2-medium")
    model = AutoModelForCausalLM.from_pretrained("gpt2-medium", attn_implementation="eager").to(dev).eval()
    ids = tok(TEXT, return_tensors="pt").input_ids.to(dev)
    N = ids.shape[1]
    p = N // 2
    ids2 = ids.clone()
    ids2[0, p] = tok(" elephant").input_ids[0]
    with torch.no_grad():
        a = model(ids).logits[0]
        b = model(ids2).logits[0]
    diff = (a - b).abs().amax(-1)
    print(f"   {N} tokens; token {p} ({tok.decode(ids[0, p])!r}) replaced by ' elephant'")
    print(f"   largest logit change at positions 0..{p-1}: {diff[:p].max():.2e}")
    print(f"   largest logit change at positions {p}..{N-1}: {diff[p:].max():.2f} "
          f"(smallest {diff[p:].min():.2f})")
    del model
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    print()


# ---------------------------------------------------------------------------
# 3. Train with and without the mask
# ---------------------------------------------------------------------------

class Block(nn.Module):
    def __init__(self, width, heads, causal):
        super().__init__()
        self.heads, self.causal = heads, causal
        self.ln1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)
        self.ln2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(C, dim=-1)
        q, k, v = (t.view(B, T, self.heads, C // self.heads).transpose(1, 2) for t in (q, k, v))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal)  # the only difference
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, C))
        return x + self.mlp(self.ln2(x))


class TinyGPT(nn.Module):
    """A byte-level transformer: 256 symbols, learned positions."""
    def __init__(self, causal, ctx=128, width=128, heads=4, layers=4):
        super().__init__()
        self.tok = nn.Embedding(256, width)
        self.pos = nn.Embedding(ctx, width)
        self.blocks = nn.Sequential(*[Block(width, heads, causal) for _ in range(layers)])
        self.ln = nn.LayerNorm(width)
        self.head = nn.Linear(width, 256)

    def forward(self, idx):
        T = idx.shape[1]
        x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))
        return self.head(self.ln(self.blocks(x)))


def load_corpus(nbytes):
    """Python's own standard library source: the same text on every machine with Python 3."""
    root = pathlib.Path(sysconfig.get_paths()["stdlib"])
    out = bytearray()
    for f in sorted(root.glob("*.py")):
        out += f.read_bytes()
        if len(out) >= nbytes:
            break
    return torch.tensor(list(out[:nbytes]), dtype=torch.long)


def batches(data, B, T, gen):
    i = torch.randint(0, len(data) - T - 1, (B,), generator=gen)
    x = torch.stack([data[j:j + T] for j in i.tolist()])
    y = torch.stack([data[j + 1:j + T + 1] for j in i.tolist()])
    return x, y


@torch.no_grad()
def honest_eval(model, x, y):
    """Loss and accuracy when position t is predicted from x[:, :t+1] only."""
    logits = torch.stack([model(x[:, :t + 1])[:, -1] for t in range(x.shape[1])], dim=1)
    loss = F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1)).item()
    acc = (logits.argmax(-1) == y).float().mean().item()
    return loss, acc


@torch.no_grad()
def full_eval(model, x, y):
    """Loss and accuracy the way training sees it: the whole window at once."""
    logits = model(x)
    loss = F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1)).item()
    acc = (logits.argmax(-1) == y).float().mean().item()
    return loss, acc


@torch.no_grad()
def generate(model, prompt, n, gen, dev, ctx=128, temp=0.8):
    idx = torch.tensor([list(prompt.encode())], device=dev)
    for _ in range(n):
        logits = model(idx[:, -ctx:])[:, -1] / temp
        nxt = torch.multinomial(torch.softmax(logits, -1).cpu(), 1, generator=gen).to(dev)
        idx = torch.cat([idx, nxt], dim=1)
    return bytes(idx[0].tolist()).decode("utf-8", errors="replace")


def train_both(dev, steps):
    print("3. The same tiny transformer trained twice: with and without the causal mask")
    data = load_corpus(2_000_000)
    split = int(0.9 * len(data))
    train, val = data[:split].to(dev), data[split:].to(dev)
    print(f"   corpus: {len(data):,} bytes of Python standard-library source, 90% train / 10% held out")
    gval = torch.Generator().manual_seed(1)
    vx, vy = batches(val.cpu(), 32, 128, gval)
    vx, vy = vx.to(dev), vy.to(dev)
    results = {}
    for causal in (True, False):
        torch.manual_seed(0)
        model = TinyGPT(causal).to(dev)
        if causal:
            print(f"   model: 4 layers, width 128, 4 heads, context 128, "
                  f"{sum(p.numel() for p in model.parameters()):,} parameters")
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        g = torch.Generator().manual_seed(0)
        t0 = time.perf_counter()
        curve = []
        for step in range(1, steps + 1):
            x, y = batches(train.cpu(), 64, 128, g)
            x, y = x.to(dev), y.to(dev)
            loss = F.cross_entropy(model(x).reshape(-1, 256), y.reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if step % 100 == 0:
                curve.append((step, loss.item()))
        model.eval()
        tl, ta = full_eval(model, vx, vy)
        hl, ha = honest_eval(model, vx, vy)
        name = "with mask" if causal else "no mask"
        print(f"   {name:9s}: trained {steps} steps in {time.perf_counter()-t0:.0f} s")
        print(f"              held-out loss, whole window visible : {tl:.3f}  (next-byte accuracy {ta:.1%})")
        print(f"              held-out loss, past only (honest)   : {hl:.3f}  (next-byte accuracy {ha:.1%})")
        print("              training loss every 100 steps:", " ".join(f"{l:.2f}" for _, l in curve))
        sample = generate(model, "def ", 160, torch.Generator().manual_seed(2), dev)
        print("              generated from 'def ':")
        for line in sample.splitlines()[:8]:
            print("                | " + line)
        results[name] = (tl, hl)
    print()
    return results


# ---------------------------------------------------------------------------
# 4. PyTorch conventions
# ---------------------------------------------------------------------------

def conventions(dev):
    print("4. Three PyTorch mask conventions")
    torch.manual_seed(0)
    N, d = 6, 8
    x = torch.randn(1, N, d, device=dev)

    # (a) SDPA: True = take part. nn.MultiheadAttention: True = blocked.
    keep = causal_mask(N, device=dev)
    mha = nn.MultiheadAttention(d, 1, batch_first=True).to(dev).eval()
    with torch.no_grad():
        right, _ = mha(x, x, x, attn_mask=~keep)       # block the future
        wrong, w = mha(x, x, x, attn_mask=keep)        # SDPA's convention passed to MHA
    print("   (a) passing SDPA's mask (True = keep) to nn.MultiheadAttention (True = block):")
    print("       weights of query 3:", " ".join(f"{v:.2f}" for v in w[0, 3].tolist()))
    print("       query 3 now sees only keys", [j for j in range(N) if w[0, 3, j] > 0])
    print(f"       last row: {w[0, -1].tolist()}  (every key blocked)")

    # (b) is_causal when the query is shorter than the key: one decode step.
    S = 10
    q = torch.randn(1, 1, 1, d, device=dev)            # one new token
    k = torch.randn(1, 1, S, d, device=dev)            # ten cached keys
    v = torch.randn(1, 1, S, d, device=dev)
    full = F.scaled_dot_product_attention(q, k, v)
    top_left = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    from torch.nn.attention.bias import causal_lower_right
    lower_right = F.scaled_dot_product_attention(q, k, v, attn_mask=causal_lower_right(1, S))
    print("   (b) one query against 10 cached keys (a decode step):")
    print(f"       is_causal=True equals value row 0: {torch.allclose(top_left, v[..., :1, :])}"
          f"  (it sees key 0 only)")
    print(f"       causal_lower_right equals no mask: {torch.allclose(lower_right, full, atol=1e-6)}"
          f"  (it sees all 10)")
    print("       is_causal mask for L=3, S=5:")
    for row in causal_mask(3, 5).int().tolist():
        print("         ", row)
    print("       causal_lower_right(3, 5):")
    for row in torch.ones(3, 5, dtype=torch.bool).tril(diagonal=2).int().tolist():
        print("         ", row)

    # (c) A row with every key masked.
    q = torch.randn(1, 1, 4, d, device=dev)
    k = torch.randn(1, 1, 4, d, device=dev)
    m = causal_mask(4, device=dev).clone()
    m[2] = False                                       # query 2 may see nothing
    o = F.scaled_dot_product_attention(q, k, k, attn_mask=m)
    p = plain(q, k, k, m)
    print("   (c) a query with every key masked:")
    print(f"       plain softmax version: {p[0, 0, 2, :3].tolist()} ...")
    print(f"       scaled_dot_product_attention: {o[0, 0, 2, :3].tolist()} ...")
    print()


# ---------------------------------------------------------------------------
# 5. Cost
# ---------------------------------------------------------------------------

def bench(fn, sync, reps=20):
    fn()
    sync()
    best = float("inf")
    for _ in range(3):
        t0 = time.perf_counter()
        for _ in range(reps):
            fn()
        sync()
        best = min(best, (time.perf_counter() - t0) / reps)
    return best


def plain(q, k, v, mask=None):
    s = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(q.shape[-1])
    if mask is not None:
        s = s.masked_fill(~mask, float("-inf"))
    return torch.matmul(torch.softmax(s, -1), v)


def cost(dev):
    print("5. What the mask costs")
    for N in (1024, 4096):
        masked = N * (N - 1) // 2
        print(f"   N = {N}: {masked:,} of {N*N:,} scores masked ({masked/(N*N):.2%})")
    print(f"   one N x N mask at N = 4096: bool {4096*4096/2**20:.0f} MiB, FP32 {4096*4096*4/2**20:.0f} MiB")
    if dev.type != "cuda":
        print("   (no GPU: skipping timings)\n")
        return
    sync = torch.cuda.synchronize
    B, H, d = 1, 16, 64
    print(f"   timings on {torch.cuda.get_device_name(0)}, FP32, batch {B}, {H} heads, head size {d} (ms)")
    print("        N    plain  plain+mask   SDPA  SDPA is_causal  SDPA bool mask  SDPA float mask")
    for N in (512, 1024, 2048):
        torch.manual_seed(0)
        q, k, v = (torch.randn(B, H, N, d, device=dev) for _ in range(3))
        m = causal_mask(N, device=dev)
        fm = torch.zeros(N, N, device=dev).masked_fill(~m, float("-inf"))
        t = [bench(lambda: plain(q, k, v), sync),
             bench(lambda: plain(q, k, v, m), sync),
             bench(lambda: F.scaled_dot_product_attention(q, k, v), sync),
             bench(lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True), sync),
             bench(lambda: F.scaled_dot_product_attention(q, k, v, attn_mask=m), sync),
             bench(lambda: F.scaled_dot_product_attention(q, k, v, attn_mask=fm), sync)]
        a = plain(q, k, v, m)
        assert torch.allclose(a, F.scaled_dot_product_attention(q, k, v, is_causal=True), atol=1e-4)
        print(f"     {N:5d}  " + "  ".join(f"{x*1e3:9.2f}" for x in t))
        del q, k, v, m, fm, a
        torch.cuda.empty_cache()
    # The same causal call on two SDPA backends: does the kernel skip the masked half?
    from torch.nn.attention import SDPBackend, sdpa_kernel
    N = 2048
    q, k, v = (torch.randn(B, H, N, d, device=dev) for _ in range(3))
    print(f"   N = {N}, by SDPA backend (ms):    no mask   is_causal")
    for be in (SDPBackend.MATH, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.FLASH_ATTENTION):
        try:
            with sdpa_kernel(be):
                t0 = bench(lambda: F.scaled_dot_product_attention(q, k, v), sync)
                t1 = bench(lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True), sync)
            print(f"     {be.name:22s}  {t0*1e3:9.2f}  {t1*1e3:9.2f}")
        except RuntimeError:
            print(f"     {be.name:22s}  not available on this GPU and data type")
    print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-train", action="store_true", help="skip the two training runs")
    ap.add_argument("--skip-gpt2", action="store_true", help="skip the GPT-2 medium check")
    ap.add_argument("--steps", type=int, default=2000, help="training steps per run")
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {dev}" + (f" ({torch.cuda.get_device_name(0)})" if dev.type == "cuda" else ""))
    print(f"PyTorch {torch.__version__}\n")
    tiny_example()
    if not args.skip_gpt2:
        gpt2_check(dev)
    if not args.skip_train:
        train_both(dev, args.steps)
    conventions(dev)
    cost(dev)


if __name__ == "__main__":
    main()

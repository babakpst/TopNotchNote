"""Multi-head attention: what the heads of a real model actually do.

Companion to https://topnotchnote.com/attention/multi_head

What it does, on GPT-2 medium (24 layers x 16 heads = 384 heads):
  1. Checks that splitting into heads costs no extra arithmetic: one head of
     width 1024 and 16 heads of width 64 do the same number of FLOPs.
  2. Runs a text through the model and, for every head, measures where its
     attention goes on average:
        prev  - to the token just before the query
        first - to the first token of the sequence
        self  - to the query's own position
        spread- exp(entropy) of the row, the number of keys it "uses"
  3. Measures an induction score per head: on a random token sequence repeated
     twice, how much a token in the second copy attends to the token that
     FOLLOWED its earlier occurrence ([A][B] ... [A] -> looks at [B]).
  4. Ablates heads one at a time (zeroes that head's output) and measures how
     much the language-model loss on the text rises.

Run:
  pip install torch transformers
  python multi_head.py                    # GPT-2 medium
  python multi_head.py --model gpt2       # GPT-2 small (12 x 12 heads), if it is cached
Works on CUDA and ROCm builds of PyTorch, and on the CPU (slower).
"""

import argparse
import math

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Text for the measurements: written for this script, about GPU memory, ~300 tokens.
TEXT = """A graphics processor keeps its data in several kinds of memory. The registers sit
inside each compute unit and are the fastest storage on the chip, but every thread gets only a
few of them. Shared memory, which AMD calls the local data share, is a small scratchpad that the
threads of one block can read and write together. Behind it sits the level two cache, shared by
the whole chip. The largest and slowest memory is the high bandwidth memory stacked next to the
processor. A kernel that reads the same value many times should load it once from the large
memory, keep it in shared memory or registers, and reuse it from there. A kernel that reads every
value only once cannot do that, and its speed is set by how fast the large memory can deliver
bytes. That is why the same chip can look fast on one program and slow on another. The arithmetic
units are the same in both cases. What changes is how often the program has to wait for memory.
Profilers report this as the achieved bandwidth and the achieved arithmetic rate, and comparing
the two with the limits of the chip tells you which one is holding the kernel back."""


def head_stats(attn):
    """attn: [H, N, N] for one layer. Returns per-head mean prev/first/self weight and spread."""
    H, N, _ = attn.shape
    q = torch.arange(1, N)                          # skip query 0, which can only see itself
    prev = attn[:, q, q - 1].mean(-1)
    first = attn[:, q, 0].mean(-1)
    selfw = attn[:, q, q].mean(-1)
    p = attn[:, q, :].clamp_min(1e-12)
    spread = torch.exp(-(p * p.log()).sum(-1)).mean(-1)
    return prev, first, selfw, spread


def classify(prev, first, selfw, induct):
    if induct > 0.4:
        return "induction"
    if prev > 0.5:
        return "previous token"
    if first > 0.5:
        return "first token"
    if selfw > 0.5:
        return "self"
    return "mixed"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2-medium")
    ap.add_argument("--top", type=int, default=8, help="how many ablation results to print")
    ap.add_argument("--patterns", metavar="FILE.json",
                    help="also save the attention patterns of three example heads to a JSON file")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float32, attn_implementation="eager").to(dev).eval()
    model.config.loss_type = "ForCausalLM"
    cfg = model.config
    L, H, D = cfg.n_layer, cfg.n_head, cfg.n_embd
    d = D // H
    print(f"{args.model}: {L} layers x {H} heads = {L*H} heads, model width {D}, head size {d}, "
          f"on {torch.cuda.get_device_name() if dev == 'cuda' else 'cpu'}\n")

    # ---- 1. cost
    N = 1024
    one = 2 * N * N * D * 2                  # Q K^T and P V with one head of width D
    many = H * (2 * N * N * d * 2)           # H heads of width d
    print("1. Attention FLOPs at sequence 1024 (Q K^T and P V only)")
    print(f"   1 head of width {D}: {one/1e9:.2f} GFLOP;  {H} heads of width {d}: {many/1e9:.2f} GFLOP\n")

    # ---- 2. where each head looks, on real text
    ids = tok(TEXT, return_tensors="pt").input_ids.to(dev)
    n_text = ids.shape[1]
    with torch.no_grad():
        out = model(ids, labels=ids, output_attentions=True)
    base_loss = out.loss.item()
    stats = [head_stats(a[0]) for a in out.attentions]          # per layer

    # ---- 3. induction score on a repeated random sequence
    g = torch.Generator().manual_seed(0)
    T = 100
    seq = torch.randint(1000, 20000, (1, T), generator=g)
    rep = torch.cat([seq, seq], dim=1).to(dev)
    with torch.no_grad():
        att2 = model(rep, output_attentions=True).attentions
    qpos = torch.arange(T + 1, 2 * T)                            # second copy, from its 2nd token
    target = qpos - T + 1                                        # the token after the earlier occurrence
    induct = [a[0][:, qpos, target].mean(-1) for a in att2]     # [H] per layer

    rows = []
    for l in range(L):
        prev, first, selfw, spread = stats[l]
        for h in range(H):
            rows.append(dict(layer=l, head=h, prev=prev[h].item(), first=first[h].item(),
                             self=selfw[h].item(), spread=spread[h].item(),
                             induct=induct[l][h].item()))
    for r in rows:
        r["kind"] = classify(r["prev"], r["first"], r["self"], r["induct"])

    print(f"2. Where each head's attention goes, on a {n_text}-token text (mean weight per query)")
    kinds = {}
    for r in rows:
        kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
    rule = ("induction: induction score > 0.4; previous token / first token / self: "
            "> 0.5 of the weight there; mixed: none of these")
    print(f"   rule: {rule}")
    for k in ("first token", "previous token", "induction", "self", "mixed"):
        print(f"   {k:<15} {kinds.get(k, 0):>4} heads ({100*kinds.get(k, 0)/len(rows):.0f}%)")
    print("\n   heads per layer, by kind (F first, P previous, I induction, S self, . mixed):")
    sym = {"first token": "F", "previous token": "P", "induction": "I", "self": "S", "mixed": "."}
    for l in range(L):
        line = "".join(sym[r["kind"]] for r in rows if r["layer"] == l)
        print(f"   layer {l:>2}  {line}")
    for k, key in (("previous token", "prev"), ("induction", "induct"), ("first token", "first")):
        best = max(rows, key=lambda r: r[key])
        print(f"   strongest {k} head: layer {best['layer']}, head {best['head']}, "
              f"score {best[key]:.2f}")
    print(f"   mean spread (exp entropy) of a head's row: "
          f"{sum(r['spread'] for r in rows)/len(rows):.1f} keys of up to {n_text}\n")

    # ---- 4. ablation: zero one head's output at a time
    # The merged head outputs [B, N, H*d] enter each layer's output projection (c_proj);
    # zeroing columns h*d:(h+1)*d of that input removes head h's contribution exactly.
    zero = {}                                     # layer -> list of heads to zero

    def make_hook(l):
        def hook(module, inputs):
            heads = zero.get(l)
            if not heads:
                return None
            x = inputs[0].clone()
            for h in heads:
                x[..., h * d:(h + 1) * d] = 0
            return (x,)
        return hook

    handles = [model.transformer.h[l].attn.c_proj.register_forward_pre_hook(make_hook(l))
               for l in range(L)]

    def loss_with(z):
        zero.clear()
        zero.update(z)
        with torch.no_grad():
            return model(ids, labels=ids).loss.item()

    print(f"4. Ablation: zero one head at a time, language-model loss on the text "
          f"(baseline {base_loss:.3f})")
    deltas = []
    for l in range(L):
        for h in range(H):
            deltas.append((loss_with({l: [h]}) - base_loss, l, h))
    deltas.sort(reverse=True)
    by = {(r["layer"], r["head"]): r for r in rows}
    for thr in (0.01, 0.05):
        small = sum(1 for dl, _, _ in deltas if dl < thr)
        print(f"   heads whose removal raises the loss by less than {thr}: {small} of {len(deltas)} "
              f"({100*small/len(deltas):.0f}%)")
    print("   largest increases:")
    for dl, l, h in deltas[:args.top]:
        print(f"     layer {l:>2} head {h:>2}  +{dl:.3f}  ({by[(l, h)]['kind']})")
    kind_mean = {}
    for dl, l, h in deltas:
        kind_mean.setdefault(by[(l, h)]["kind"], []).append(dl)
    print("   mean loss increase by kind: " + ", ".join(
        f"{k} {sum(v)/len(v):+.4f} (n={len(v)})" for k, v in kind_mean.items()))

    # keep only the most important head of one layer, zero the other H-1
    keep_one = []
    for l in range(L):
        imp = max((dl, hh) for dl, ll, hh in deltas if ll == l)[1]
        keep_one.append(loss_with({l: [h for h in range(H) if h != imp]}) - base_loss)
    print("   keep only the most important head of one layer, zero the other "
          f"{H-1} (one layer at a time):")
    print("     " + "  ".join(f"L{l}:{x:+.2f}" for l, x in enumerate(keep_one)))

    # remove the least important heads across the whole model, growing fraction
    order = sorted(deltas)                        # least harmful first
    print("   remove the least important heads across the model (ranked by the single-head test):")
    for frac in (0.1, 0.2, 0.3, 0.4, 0.5):
        k = int(frac * len(order))
        z = {}
        for _, l, h in order[:k]:
            z.setdefault(l, []).append(h)
        print(f"     {int(frac*100):>3}% of heads removed ({k:>3}): loss {loss_with(z):.3f} "
              f"({loss_with(z) - base_loss:+.3f})")
    k = int(0.1 * len(order))
    kinds10 = {}
    for _, l, h in order[:k]:
        kd = by[(l, h)]["kind"]
        kinds10[kd] = kinds10.get(kd, 0) + 1
    print("     the first 10% by kind: " + ", ".join(f"{a} {b}" for a, b in sorted(kinds10.items())))
    print("   for comparison, remove randomly chosen heads (mean of 5 draws):")
    gr = torch.Generator().manual_seed(1)
    for frac in (0.1, 0.3, 0.5):
        k = int(frac * len(order))
        tot = 0.0
        for _ in range(5):
            pick = torch.randperm(len(order), generator=gr)[:k].tolist()
            z = {}
            for i in pick:
                z.setdefault(i // H, []).append(i % H)
            tot += loss_with(z) - base_loss
        print(f"     {int(frac*100):>3}% random ({k:>3}): {tot/5:+.3f}")
    # remove every first-token head at once, and every head that is NOT first-token
    for name, pred in (("all first-token heads", lambda r: r["kind"] == "first token"),
                       ("all induction heads", lambda r: r["kind"] == "induction")):
        z = {}
        n = 0
        for r in rows:
            if pred(r):
                z.setdefault(r["layer"], []).append(r["head"])
                n += 1
        print(f"   remove {name} ({n}): {loss_with(z) - base_loss:+.3f}")
    zero.clear()
    for hd in handles:
        hd.remove()

    if args.patterns:
        save_patterns(model, tok, dev, args.patterns)


def save_patterns(model, tok, dev, path, n=14):
    """Attention of three heads found above, on short inputs, for drawing."""
    import json
    ids = tok(TEXT, return_tensors="pt").input_ids[:, :n].to(dev)
    g = torch.Generator().manual_seed(5)
    half = torch.randint(1000, 20000, (1, n // 2), generator=g)
    rep = torch.cat([half, half], dim=1).to(dev)
    with torch.no_grad():
        a_text = model(ids, output_attentions=True).attentions
        a_rep = model(rep, output_attentions=True).attentions
    out = {
        "tokens_text": [tok.decode([t]) for t in ids[0].tolist()],
        "tokens_rep": [tok.decode([t]) for t in rep[0].tolist()],
        "previous token (layer 5, head 11)": a_text[5][0, 11].tolist(),
        "first token (layer 10, head 8)": a_text[10][0, 8].tolist(),
        "induction (layer 9, head 9)": a_rep[9][0, 9].tolist(),
    }
    with open(path, "w") as fh:
        json.dump(out, fh)
    print(f"\nsaved three attention patterns to {path}")


if __name__ == "__main__":
    main()

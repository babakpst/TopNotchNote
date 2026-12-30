"""One token's journey through the GPU: every kernel of one decode step.

Companion example for: topnotchnote.com/ai_gpu/token_journey.html

Runs GPT-2 medium on a prompt, then traces the pass that turns the newest token
into the next one, and prints every GPU kernel with the layer that launched it.

  python token_journey.py                    # summary by step, decode and prefill
  python token_journey.py --list             # also every kernel of the first layer
  python token_journey.py --trace step.json  # keep the trace for Perfetto

Needs PyTorch (CUDA or ROCm build), transformers and about 2 GB of GPU memory.
"""
import argparse
import json
import os
import re
import statistics
import tempfile
import time
from collections import OrderedDict, defaultdict

import torch
from torch.profiler import ProfilerActivity, profile, record_function
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="gpt2-medium")
parser.add_argument("--prompt", type=int, default=512, help="prompt length in tokens")
parser.add_argument("--list", action="store_true", help="print every kernel outside the layers and in layer 0")
parser.add_argument("--trace", help="write the decode step's trace to this file")
args = parser.parse_args()

dev = "cuda"
tok = AutoTokenizer.from_pretrained(args.model)
model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).to(dev).eval()

text = open(__file__, encoding="utf-8").read()
ids = tok(text, return_tensors="pt").input_ids[:, :args.prompt].to(dev)
assert ids.shape[1] == args.prompt, "prompt too long for the built-in text"


def step(ids, cache):
    """One pass: tokens in, one new token out, back on the CPU."""
    out = model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
    with record_function("mod:pick"):
        nxt = out.logits[:, -1].argmax(-1, keepdim=True)
    issued = time.perf_counter()  # every kernel is launched, not finished
    with record_function("mod:to_cpu"):
        return nxt, nxt.item(), issued


# Real times first, before the labels and the profiler add their own cost.
with torch.no_grad():
    cache = DynamicCache()
    cur, _, _ = step(ids, cache)
    wall, issue = [], []
    for i in range(25):
        t0 = time.perf_counter()
        cur, _, issued = step(cur, cache)
        if i >= 5:
            wall.append(1e3 * (time.perf_counter() - t0))
            issue.append(1e3 * (issued - t0))
params = sum(p.numel() for p in model.parameters())
print(f"{torch.cuda.get_device_name(0)}, {args.model}, {params / 1e6:.0f}M parameters, prompt {args.prompt} tokens")
print(f"one decode step: {statistics.median(wall):.1f} ms, "
      f"of which the CPU spends {statistics.median(issue):.1f} ms launching\n")

# Label every module, so a kernel can be traced back to the layer that asked for it.
labels = {}
for name, mod in model.named_modules():
    if name:
        def enter(m, a, k=None, name=name):
            labels.setdefault(name, []).append(record_function("mod:" + name))
            labels[name][-1].__enter__()
        def leave(m, a, out, name=name):
            labels[name].pop().__exit__(None, None, None)
        mod.register_forward_pre_hook(enter)
        mod.register_forward_hook(leave)


def traced(ids, cache, keep=None):
    """Trace one step and return its GPU events: (start us, us, kernel, module, op)."""
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        step(ids, cache)
        torch.cuda.synchronize()
    path = keep or os.path.join(tempfile.mkdtemp(), "t.json")
    prof.export_chrome_trace(path)
    ev = [e for e in json.load(open(path))["traceEvents"] if e.get("ph") == "X"]
    launch = {e["args"]["correlation"]: e for e in ev
              if e.get("cat") in ("cuda_runtime", "hip_runtime") and "correlation" in e.get("args", {})}
    mods = [e for e in ev if e.get("cat") == "user_annotation" and e["name"].startswith("mod:")]
    ops = [e for e in ev if e.get("cat") == "cpu_op"]

    def inside(spans, t, pick):
        hit = [s for s in spans if s["ts"] <= t <= s["ts"] + s["dur"]]
        return pick(hit, key=lambda s: s["dur"])["name"] if hit else ""

    rows = []
    for e in ev:
        if e.get("cat") not in ("kernel", "gpu_memcpy", "gpu_memset"):
            continue
        t = launch[e["args"]["correlation"]]["ts"]
        rows.append((e["ts"], e["dur"], e["name"], inside(mods, t, min)[4:], inside(ops, t, max)))
    rows.sort()
    n_ops = len([o for o in ops if o["name"].startswith("aten::")])
    return rows, n_ops


STEPS = OrderedDict([
    ("embedding lookup", r"^transformer\.(wte|wpe) "),
    ("LayerNorm", r"\.ln_\d |\.ln_f "),
    ("make Q, K, V", r"\.attn\.c_attn "),
    ("append to the cache", r"\.attn aten::cat$"),
    ("attention", r"\.attn aten::scaled"),
    ("attention output matrix", r"\.attn\.c_proj "),
    ("MLP up", r"\.mlp\.c_fc "),
    ("GELU", r"\.mlp\.act "),
    ("MLP down", r"\.mlp\.c_proj "),
    ("residual adds", r"\.h\.\d+ "),
    ("scores for every word", r"^lm_head "),
    ("pick the token", r"^pick "),
    ("copy to the CPU", r"^to_cpu "),
])


def group(mod, op):
    for g, pat in STEPS.items():
        if re.search(pat, f"{mod} {op}"):
            return g
    return "other"


with torch.no_grad():
    for phase in ("decode", "prefill"):
        reps = []
        for r in range(6):
            cache = DynamicCache()
            if phase == "decode":
                cur, _, _ = step(ids, cache)
                rows, n_ops = traced(cur, cache, args.trace if r == 5 else None)
            else:
                rows, n_ops = traced(ids, cache)
            if r:
                reps.append(rows)  # the first trace includes profiler startup
        assert len({len(x) for x in reps}) == 1
        rows = [(x[0][0], statistics.median(y[1] for y in x), *x[0][2:]) for x in zip(*reps)]
        cnt, us = defaultdict(int), defaultdict(float)
        for _, d, _, m, o in rows:
            cnt[group(m, o)] += 1
            us[group(m, o)] += d
        total = sum(us.values())
        span = statistics.median(max(a + d for a, d, *_ in x) - x[0][0] for x in reps) / 1e3
        print(f"{phase}: {len(rows)} GPU kernels and copies, {n_ops} aten ops, "
              f"{total / 1e3:.1f} ms of GPU work in {span:.1f} ms")
        print(f"  {'step':26} {'kernels':>7} {'ms':>8} {'share':>7}")
        for g in list(STEPS) + ["other"]:
            if cnt[g]:
                print(f"  {g:26} {cnt[g]:7d} {us[g] / 1e3:8.3f} {100 * us[g] / total:6.1f}%")
        layer = [r for r in rows if re.search(r"\.h\.0(\.|$)", r[3])]
        print(f"  one layer: {len(layer)} kernels, {sum(r[1] for r in layer) / 1e3:.3f} ms; "
              f"shortest kernel {min(r[1] for r in rows):.1f} us; "
              f"{sum(r[1] < 10 for r in rows)} kernels under 10 us\n")
        if args.list:
            for _, d, k, m, o in rows:
                if not re.search(r"\.h\.([1-9]\d*)(\.|$)", m):
                    print(f"  {d:9.1f} us  {m:28} {o:36} {k[:90]}")
            print()

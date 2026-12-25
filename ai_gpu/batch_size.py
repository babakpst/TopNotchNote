"""What batch size does to the GPU: more tokens per second, until something runs out.

Companion to https://topnotchnote.com/ai_gpu/batch_size

One decode step makes one new token for each of B sequences. Counting only the
weights and the KV cache, with C tokens of context per sequence:

    bytes read = weight bytes + B x KV bytes per sequence      (the weights are shared, the caches are not)
    operations = B x operations per token

So operations per byte rises with B, but only up to
(operations per token) / (KV bytes per sequence). The script:
  1. Works that out for Llama 3 8B on an MI300X, from published figures (computed, not run).
  2. Measures two ceilings on your GPU: a large copy and a large matrix multiply.
  3. Times decode steps of a small GPT-2-shaped model at growing batch sizes, for
     a short and a long context, next to what those two ceilings predict.
  4. Times prefill at growing batch sizes, where batching has far less to give.
  5. Takes one decode step apart: the weight products alone and the attention
     calls alone, to show which part holds the batch back.

The model has random weights (nothing to download) and writes its KV cache in
place, so no step copies the cache.

Run:
  python batch_size.py                # about a minute on a small GPU
  python batch_size.py --table-only   # only the computed part, no GPU needed
Works on CUDA and ROCm builds of PyTorch (ROCm uses the "cuda" device name).
"""

import argparse
import statistics

import torch
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# 1. Computed: Llama 3 8B on an MI300X
# ---------------------------------------------------------------------------

LLAMA = dict(params=8_030_261_248, layers=32, heads=32, kv_heads=8, head=128)
MI300X = dict(flops=1307e12, bw=5.3e12, mem=192e9)       # BF16 dense peak, HBM3


def llama_step(B, C, bytes_per=2):
    m = LLAMA
    weights = m["params"] * bytes_per
    kv = 2 * m["layers"] * m["kv_heads"] * m["head"] * bytes_per * C            # one sequence
    ops = 2 * m["params"] + 4 * m["layers"] * m["heads"] * m["head"] * C        # weights + q K^T and P V
    t = max((weights + B * kv) / MI300X["bw"], B * ops / MI300X["flops"])
    return weights, kv, ops, t


def computed():
    ridge = MI300X["flops"] / MI300X["bw"]
    print(f"1. Llama 3 8B in BF16 on an MI300X: ceilings, computed. Ridge {ridge:.0f} FLOP/byte")
    print("   context  batch   FLOP/byte   total tokens/s   per user   step (ms)   limit")
    for C in (250, 1_000, 8_000, 32_000):
        w, kv, ops, _ = llama_step(1, C)
        fit = int((MI300X["mem"] - w) // kv)
        for B in (1, 8, 64, 256, 1024):
            if B > fit:
                print(f"   {C:7,d}  {B:5d}   does not fit")
                continue
            _, _, _, t = llama_step(B, C)
            i = B * ops / (w + B * kv)
            print(f"   {C:7,d}  {B:5d}   {i:9.1f}   {B/t:14,.0f}   {1/t:8.0f}   {t*1e3:9.1f}   "
                  f"{'arithmetic' if i > ridge else 'bandwidth'}")
        lim = ops / kv
        cross = w * ridge / (ops - ridge * kv) if lim > ridge else None
        print(f"            most FLOP/byte any batch can reach: {lim:.0f};"
              f" crosses the ridge at batch {'never' if cross is None else f'{cross:.0f}'};"
              f" half of the best total at batch {w/kv:.0f}; {fit} sequences fit in memory")
    m = LLAMA
    C = 2 * m["params"] / (ridge * 2 * m["layers"] * m["kv_heads"] * m["head"] * 2 - 4 * m["layers"] * m["heads"] * m["head"])
    print(f"   longest context at which any batch reaches the ridge: {C:.0f} tokens\n")


# ---------------------------------------------------------------------------
# 2. Ceilings of this GPU
# ---------------------------------------------------------------------------

def timed(fn, reps, warm=3):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        torch.cuda.synchronize()
        times.append(a.elapsed_time(b))
    return statistics.median(times)


def ceilings():
    x = torch.empty(64 * 2**20, device="cuda")
    y = torch.empty_like(x)
    bw = 2 * x.numel() * 4 / timed(lambda: y.copy_(x), 10) * 1e3
    del x, y
    n = 4096
    a, b = torch.randn(n, n, device="cuda"), torch.randn(n, n, device="cuda")
    fl = 2 * n**3 / timed(lambda: torch.matmul(a, b), 4, 1) * 1e3
    del a, b
    torch.cuda.empty_cache()
    return bw, fl


# ---------------------------------------------------------------------------
# 3 and 4. A GPT-2-shaped model with a preallocated KV cache
# ---------------------------------------------------------------------------

class Model:
    def __init__(self, layers=6, width=768, heads=12, vocab=50257):
        g = lambda *s: torch.randn(*s, device="cuda") * 0.02
        self.L, self.D, self.H, self.d, self.V = layers, width, heads, width // heads, vocab
        self.emb = g(vocab, width)                                     # also the output matrix
        self.blocks = [(g(3 * width, width), g(width, width), g(4 * width, width), g(width, 4 * width))
                       for _ in range(layers)]
        self.params = self.emb.numel() + sum(w.numel() for b in self.blocks for w in b)

    def cache(self, B, S):
        return [torch.zeros(2, B, self.H, S, self.d, device="cuda") for _ in range(self.L)]

    def forward(self, ids, cache, pos):
        """ids: B x T new tokens that go into the cache at position pos. Returns logits of the last one."""
        B, T = ids.shape
        x = F.embedding(ids, self.emb)
        for (qkv, out, up, down), kv in zip(self.blocks, cache):
            h = F.linear(F.layer_norm(x, (self.D,)), qkv).view(B, T, 3, self.H, self.d)
            q, k, v = h.permute(2, 0, 3, 1, 4)
            kv[0, :, :, pos:pos + T] = k
            kv[1, :, :, pos:pos + T] = v
            K, V = kv[0, :, :, :pos + T], kv[1, :, :, :pos + T]
            a = F.scaled_dot_product_attention(q, K, V, is_causal=T > 1)
            x = x + F.linear(a.transpose(1, 2).reshape(B, T, self.D), out)
            x = x + F.linear(F.gelu(F.linear(F.layer_norm(x, (self.D,)), up)), down)
        return F.linear(F.layer_norm(x[:, -1], (self.D,)), self.emb)

    def decode_cost(self, C):
        """Operations per token and KV bytes per sequence for one decode step (FP32)."""
        return 2 * self.params + 4 * self.L * self.D * C, 2 * self.L * self.D * C * 4


@torch.no_grad()
def decode(m, bw, fl, batches, contexts, reps):
    w = m.params * 4
    print(f"3. Decode: {m.L} layers, width {m.D}, {m.params/1e6:.1f}M parameters, FP32 weights {w/1e6:.0f} MB")
    for C in contexts:
        ops, kv = m.decode_cost(C)
        print(f"   context {C}: KV cache {kv/1e6:.1f} MB per sequence;"
              f" most FLOP/byte any batch can reach {ops/kv:.1f}")
        print("   batch  FLOP/byte  step ms  tokens/s  per seq  predicted tokens/s   GFLOP/s  GB/s read")
        for B in batches:
            cache = None
            try:
                cache = m.cache(B, C + 1)
                ids = torch.randint(0, m.V, (B, 1), device="cuda")
                ms = timed(lambda: m.forward(ids, cache, C), reps)
            except torch.cuda.OutOfMemoryError:
                print(f"   {B:5d}  out of memory")
                del cache
                torch.cuda.empty_cache()
                break
            read = w + B * kv
            pred = B / max(read / bw, B * ops / fl)
            print(f"   {B:5d}  {B*ops/read:9.1f}  {ms:7.2f}  {B/ms*1e3:8.0f}  {1e3/ms:7.1f}  {pred:18.0f}"
                  f"   {B*ops/ms/1e6:7.0f}  {read/ms/1e6:9.1f}")
            del cache, ids
            torch.cuda.empty_cache()
    print()


@torch.no_grad()
def prefill(m, P, batches, reps):
    print(f"4. Prefill: one pass over prompts of {P} tokens")
    print("   batch  pass ms  prompt tokens/s")
    for B in batches:
        cache = m.cache(B, P)
        ids = torch.randint(0, m.V, (B, P), device="cuda")
        ms = timed(lambda: m.forward(ids, cache, 0), reps, 1)
        print(f"   {B:5d}  {ms:7.1f}  {B*P/ms*1e3:15,.0f}")
        del cache, ids
        torch.cuda.empty_cache()
    print()


@torch.no_grad()
def split(m, bw, C, batches, reps):
    print(f"5. One decode step taken apart, context {C}: only the weight products, only the attention calls")
    print("   batch  weights ms  GFLOP/s  attention ms  GB/s of KV read")
    for B in batches:
        x = torch.randn(B, 1, m.D, device="cuda")
        up_in = torch.randn(B, 1, 4 * m.D, device="cuda")

        def weights():
            for qkv, out, up, down in m.blocks:
                F.linear(x, qkv), F.linear(x, out), F.linear(x, up), F.linear(up_in, down)
            F.linear(x, m.emb)
        wms = timed(weights, reps)
        cache = m.cache(B, C)
        q = torch.randn(B, m.H, 1, m.d, device="cuda")

        def attention():
            for kv in cache:
                F.scaled_dot_product_attention(q, kv[0], kv[1])
        ams = timed(attention, reps)
        print(f"   {B:5d}  {wms:10.2f}  {2*m.params*B/wms/1e6:7.0f}  {ams:12.2f}  {B*m.decode_cost(C)[1]/ams/1e6:15.1f}")
        del cache, q, x, up_in
        torch.cuda.empty_cache()
    print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table-only", action="store_true", help="only the computed table")
    ap.add_argument("--reps", type=int, default=15)
    args = ap.parse_args()
    computed()
    if args.table_only or not torch.cuda.is_available():
        return
    bw, fl = ceilings()
    print(f"2. {torch.cuda.get_device_name(0)}, PyTorch {torch.__version__}: copy {bw/1e9:.1f} GB/s,"
          f" FP32 matmul {fl/1e9:.0f} GFLOP/s, ridge {fl/bw:.0f} FLOP/byte\n")
    m = Model()
    decode(m, bw, fl, (1, 2, 4, 8, 16, 32, 64, 128, 256), (128, 1000), args.reps)
    prefill(m, 512, (1, 2, 4, 8), 5)
    split(m, bw, 128, (1, 32, 128, 256), args.reps)
    split(m, bw, 1000, (1, 8, 32), args.reps)


if __name__ == "__main__":
    main()

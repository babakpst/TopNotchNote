// scan_demo.hip
// Companion example for: topnotchnote.com/gpu/prefix_sum.html
//
// Exclusive prefix sum (scan) of 32M ints (128 MB in, 128 MB out), four ways.
// The three hand-written versions share one structure, "scan, then add the
// block offsets back":
//   a. each block scans its own chunk and writes the chunk's total
//   b. the totals are scanned (recursively, with the same kernel)
//   c. each block adds its scanned total to every element of its chunk
// They differ only in how one block scans its chunk:
//   1. Hillis-Steele : 1024 threads, 1024 elements, log2(1024) = 10 steps
//                      where every thread adds; n log n adds in total
//   2. Blelloch      : 512 threads, 1024 elements, an up-sweep (reduce) and a
//                      down-sweep; about 2n adds; padded to avoid bank
//                      conflicts as in GPU Gems 3, chapter 39
//   3. registers     : 256 threads, 4 elements each; every thread scans its
//                      4 in registers, then one warp-shuffle scan of the
//                      per-thread totals
//   4. library       : hipcub::DeviceScan::ExclusiveSum (CUB on Nvidia), a
//                      single-pass "decoupled look-back" scan
// Prints time and effective bandwidth (the floor for a scan is reading the
// input once and writing the output once) and checks against a CPU scan.
//
// Compile:  hipcc -O2 -o main scan_demo.hip
// Nvidia:   hipcc also targets Nvidia (HIP_PLATFORM=nvidia), or swap the hip
//           prefix for cuda, include <cub/cub.cuh> for hipcub, build with nvcc.

#include <hip/hip_runtime.h>
#include <hipcub/hipcub.hpp>

#include <cstdio>
#include <cstdlib>
#include <vector>

#define HIP_CHECK(call)                                                   \
  do {                                                                    \
    hipError_t err_ = (call);                                             \
    if (err_ != hipSuccess) {                                             \
      std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__,             \
                   hipGetErrorString(err_));                              \
      std::exit(1);                                                       \
    }                                                                     \
  } while (0)

// Shuffle-up spelling differs: AMD's non-_sync form vs Nvidia's _sync form.
#if defined(__HIP_PLATFORM_AMD__)
#define SHFL_UP(v, o) __shfl_up(v, o)
#else
#define SHFL_UP(v, o) __shfl_up_sync(0xffffffffu, v, o)
#endif

constexpr int CHUNK = 1024;  // elements per block, all three versions

// ---------------------------------------------------------------- 1
// Hillis and Steele: at step d every element adds the one 2^d to its left.
// Double-buffered so a step never reads a value written in the same step.
__global__ void scanHillisSteele(const int *in, int *out, int *sums) {
  __shared__ int buf[2][CHUNK];
  int t = threadIdx.x;
  size_t base = (size_t)blockIdx.x * CHUNK;
  int x = in[base + t];
  buf[0][t] = x;
  __syncthreads();
  int src = 0;
  for (int off = 1; off < CHUNK; off *= 2) {
    int v = buf[src][t];
    if (t >= off) v += buf[src][t - off];
    buf[1 - src][t] = v;
    src = 1 - src;
    __syncthreads();
  }
  int inclusive = buf[src][t];
  out[base + t] = inclusive - x;  // exclusive = inclusive minus own input
  if (t == CHUNK - 1) sums[blockIdx.x] = inclusive;
}

// ---------------------------------------------------------------- 2
// Blelloch: up-sweep builds a sum tree in place, the root is cleared, and
// the down-sweep pushes prefixes back down. Index padding (one slot every
// 32) keeps the strided tree accesses in different banks.
#define PAD(i) ((i) + ((i) >> 5))
__global__ void scanBlelloch(const int *in, int *out, int *sums) {
  __shared__ int s[PAD(CHUNK)];
  int t = threadIdx.x;  // 512 threads, two elements each
  size_t base = (size_t)blockIdx.x * CHUNK;
  s[PAD(t)] = in[base + t];
  s[PAD(t + CHUNK / 2)] = in[base + t + CHUNK / 2];
  int off = 1;
  for (int d = CHUNK >> 1; d > 0; d >>= 1) {  // up-sweep
    __syncthreads();
    if (t < d) {
      int ai = off * (2 * t + 1) - 1, bi = off * (2 * t + 2) - 1;
      s[PAD(bi)] += s[PAD(ai)];
    }
    off *= 2;
  }
  if (t == 0) {
    sums[blockIdx.x] = s[PAD(CHUNK - 1)];
    s[PAD(CHUNK - 1)] = 0;
  }
  for (int d = 1; d < CHUNK; d *= 2) {  // down-sweep
    off >>= 1;
    __syncthreads();
    if (t < d) {
      int ai = off * (2 * t + 1) - 1, bi = off * (2 * t + 2) - 1;
      int tmp = s[PAD(ai)];
      s[PAD(ai)] = s[PAD(bi)];
      s[PAD(bi)] += tmp;
    }
  }
  __syncthreads();
  out[base + t] = s[PAD(t)];
  out[base + t + CHUNK / 2] = s[PAD(t + CHUNK / 2)];
}

// ---------------------------------------------------------------- 3
// Most of the work in registers: each thread owns 4 consecutive elements
// (one 16-byte load), scans them serially, and only the 256 per-thread
// totals go through a parallel scan (warp shuffles, then one warp scans the
// warp totals).
constexpr int RT = 256;  // 256 threads x 4 elements = CHUNK
__global__ void scanRegisters(const int *in, int *out, int *sums) {
  __shared__ int warpTotals[32];
  int t = threadIdx.x;
  size_t base = (size_t)blockIdx.x * CHUNK;
  int4 v = reinterpret_cast<const int4 *>(in + base)[t];
  int e0 = 0, e1 = v.x, e2 = v.x + v.y, e3 = v.x + v.y + v.z;  // exclusive, in registers
  int total = e3 + v.w;
  int lane = t % warpSize, warp = t / warpSize, nWarps = RT / warpSize;
  int incl = total;
  for (int o = 1; o < warpSize; o *= 2) {  // inclusive scan across the warp
    int y = SHFL_UP(incl, o);
    if (lane >= o) incl += y;
  }
  if (lane == warpSize - 1) warpTotals[warp] = incl;
  __syncthreads();
  if (warp == 0) {  // scan the warp totals with the first warp
    int w = lane < nWarps ? warpTotals[lane] : 0;
    for (int o = 1; o < warpSize; o *= 2) {
      int y = SHFL_UP(w, o);
      if (lane >= o) w += y;
    }
    if (lane < nWarps) warpTotals[lane] = w;  // inclusive
  }
  __syncthreads();
  int prefix = incl - total + (warp > 0 ? warpTotals[warp - 1] : 0);
  int4 r = {prefix + e0, prefix + e1, prefix + e2, prefix + e3};
  reinterpret_cast<int4 *>(out + base)[t] = r;
  if (t == RT - 1) sums[blockIdx.x] = prefix + total;
}

// Step c: add each block's scanned offset to its chunk.
__global__ void addOffsets(int *out, const int *offsets) {
  size_t i = (size_t)blockIdx.x * CHUNK + threadIdx.x;
  int add = offsets[blockIdx.x];
  for (int k = 0; k < CHUNK; k += 256) out[i + k] += add;
}

using BlockScan = void (*)(const int *, int *, int *);

// Exclusive scan of n ints (n a multiple of CHUNK) with the given block
// kernel. The block totals are scanned the same way, recursively, padding the
// last level up to one chunk. tmp holds every level's totals.
static void scanRecursive(BlockScan k, int threads, const int *in, int *out,
                          size_t n, int *tmp) {
  size_t blocks = n / CHUNK;
  int *sums = tmp;
  int *sumsScanned = tmp + (blocks < CHUNK ? CHUNK : blocks);  // room to pad
  k<<<blocks, threads>>>(in, out, sums);
  if (blocks == 1) return;
  if (blocks < CHUNK) {  // last level: pad the totals up to one chunk
    HIP_CHECK(hipMemset(sums + blocks, 0, (CHUNK - blocks) * sizeof(int)));
    k<<<1, threads>>>(sums, sumsScanned, sumsScanned + CHUNK);  // its total is unused
  } else {
    scanRecursive(k, threads, sums, sumsScanned, blocks, sumsScanned + blocks);
  }
  addOffsets<<<blocks, 256>>>(out, sumsScanned);
}

int main() {
  const size_t n = (size_t)1 << 25;  // 32M ints
  const size_t bytes = n * sizeof(int);
  std::vector<int> h(n), want(n), got(n);
  unsigned s = 12345;
  for (size_t i = 0; i < n; ++i) { s = s * 1103515245u + 12345u; h[i] = (s >> 16) & 7; }
  long long acc = 0;  // sums stay below 2^31: at most 7 * 32M
  for (size_t i = 0; i < n; ++i) { want[i] = (int)acc; acc += h[i]; }

  int *dIn, *dOut, *dTmp;
  HIP_CHECK(hipMalloc(&dIn, bytes));
  HIP_CHECK(hipMalloc(&dOut, bytes));
  HIP_CHECK(hipMalloc(&dTmp, 4 * (n / CHUNK + 2 * CHUNK) * sizeof(int)));
  HIP_CHECK(hipMemcpy(dIn, h.data(), bytes, hipMemcpyHostToDevice));

  size_t cubBytes = 0;
  void *dCub = nullptr;
  HIP_CHECK(hipcub::DeviceScan::ExclusiveSum(nullptr, cubBytes, dIn, dOut, (int)n));
  HIP_CHECK(hipMalloc(&dCub, cubBytes));

  hipEvent_t a, b;
  HIP_CHECK(hipEventCreate(&a));
  HIP_CHECK(hipEventCreate(&b));
  const int reps = 10;
  std::printf("exclusive scan of %zu ints (%zu MB in, %zu MB out)\n", n, bytes >> 20, bytes >> 20);
  std::printf("%-18s %10s %10s %8s\n", "version", "time (ms)", "GB/s", "check");
  for (int v = 1; v <= 4; ++v) {
    auto run = [&] {
      if (v == 1) scanRecursive(scanHillisSteele, CHUNK, dIn, dOut, n, dTmp);
      if (v == 2) scanRecursive(scanBlelloch, CHUNK / 2, dIn, dOut, n, dTmp);
      if (v == 3) scanRecursive(scanRegisters, RT, dIn, dOut, n, dTmp);
      if (v == 4) HIP_CHECK(hipcub::DeviceScan::ExclusiveSum(dCub, cubBytes, dIn, dOut, (int)n));
    };
    HIP_CHECK(hipMemset(dOut, 0, bytes));
    run();  // warm-up, and the result we check
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipMemcpy(got.data(), dOut, bytes, hipMemcpyDeviceToHost));
    bool ok = got == want;
    HIP_CHECK(hipEventRecord(a));
    for (int r = 0; r < reps; ++r) run();
    HIP_CHECK(hipEventRecord(b));
    HIP_CHECK(hipEventSynchronize(b));
    float ms = 0;
    HIP_CHECK(hipEventElapsedTime(&ms, a, b));
    ms /= reps;
    const char *names[] = {"", "1. Hillis-Steele", "2. Blelloch", "3. registers", "4. hipcub/CUB"};
    std::printf("%-18s %10.3f %10.1f %8s\n", names[v], ms, 2.0 * bytes / (ms * 1e6), ok ? "ok" : "WRONG");
  }
  HIP_CHECK(hipFree(dIn));
  HIP_CHECK(hipFree(dOut));
  HIP_CHECK(hipFree(dTmp));
  HIP_CHECK(hipFree(dCub));
  return 0;
}

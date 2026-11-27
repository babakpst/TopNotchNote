// radix_sort_demo.hip
// Companion example for: topnotchnote.com/gpu/radix_sort.html
//
// Sorting 16M random 32-bit keys with a least-significant-digit radix sort:
// 4-bit digits, so 8 passes. Every pass is a counting sort in three steps,
// following Satish, Harris and Garland (IPDPS 2009):
//   a. count  : each block counts the 16 digit values in its 1024-key tile
//               and writes the counts column-major (all blocks' digit-0
//               counts first, then digit 1, ...)
//   b. scan   : one exclusive scan of that table gives, for every
//               (digit, block) pair, where that block's keys with that digit
//               start in the output
//   c. scatter: each key goes to its start plus its rank among the keys of
//               the same digit earlier in the tile (which keeps it stable)
// Two scatters are compared:
//   1. direct     : every thread writes its own key straight to global memory;
//                   neighbouring threads write to unrelated addresses
//   2. local sort : the tile is first reordered by digit in shared memory,
//                   so neighbouring threads write neighbouring addresses
//   3. library    : hipcub::DeviceRadixSort::SortKeys (CUB on Nvidia)
// Prints time and keys per second, and checks against std::sort.
//
// Compile:  hipcc -O2 -o main radix_sort_demo.hip
// Nvidia:   hipcc also targets Nvidia (HIP_PLATFORM=nvidia), or swap the hip
//           prefix for cuda, include <cub/cub.cuh> for hipcub, build with nvcc.

#include <hip/hip_runtime.h>
#include <hipcub/hipcub.hpp>

#include <algorithm>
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

// Ballot: 64-bit on AMD (wavefront of 64), 32-bit on Nvidia. Widen both.
#if defined(__HIP_PLATFORM_AMD__)
#define BALLOT(p) ((unsigned long long)__ballot(p))
#else
#define BALLOT(p) ((unsigned long long)__ballot_sync(0xffffffffu, p))
#endif

constexpr int BITS = 4, DIGITS = 1 << BITS;   // radix 16
constexpr int THREADS = 256, PER = 4;         // 256 threads x 4 keys
constexpr int TILE = THREADS * PER;           // 1024 keys per block
constexpr int MAX_WARPS = THREADS / 32;       // enough for 32- or 64-wide

__device__ inline int digitOf(unsigned k, int shift) { return (k >> shift) & (DIGITS - 1); }

// a. count. Shared-memory histogram of the tile's digits.
__global__ void countDigits(const unsigned *keys, unsigned *table, int shift, int blocks) {
  __shared__ unsigned c[DIGITS];
  if (threadIdx.x < DIGITS) c[threadIdx.x] = 0;
  __syncthreads();
  size_t base = (size_t)blockIdx.x * TILE;
  for (int r = 0; r < PER; ++r)
    atomicAdd(&c[digitOf(keys[base + r * THREADS + threadIdx.x], shift)], 1u);
  __syncthreads();
  if (threadIdx.x < DIGITS) table[threadIdx.x * blocks + blockIdx.x] = c[threadIdx.x];  // column-major
}

// Rank of this thread's key among the keys in the same 256-key round with
// the same digit and a lower thread index. One ballot per digit value finds
// the matching lanes of the warp; per-warp counts in shared memory give the
// offsets across warps. Returns the rank; *roundCount gets the round's
// per-digit totals (shared memory).
__device__ int rankInRound(int digit, unsigned (*warpCnt)[DIGITS], unsigned *roundCount) {
  int lane = threadIdx.x % warpSize, warp = threadIdx.x / warpSize;
  int nWarps = THREADS / warpSize;
  unsigned long long lt = (lane == 0) ? 0ull : (~0ull >> (64 - lane));  // lanes below me
  int lanePrefix = 0;
  for (int d = 0; d < DIGITS; ++d) {
    unsigned long long m = BALLOT(digit == d);
    if (digit == d) lanePrefix = __popcll(m & lt);
    if (lane == 0) warpCnt[warp][d] = __popcll(m);
  }
  __syncthreads();
  if (threadIdx.x < DIGITS) {  // exclusive scan over warps, one thread per digit
    unsigned run = 0;
    for (int w = 0; w < nWarps; ++w) {
      unsigned x = warpCnt[w][threadIdx.x];
      warpCnt[w][threadIdx.x] = run;
      run += x;
    }
    roundCount[threadIdx.x] = run;
  }
  __syncthreads();
  return warpCnt[warp][digit] + lanePrefix;
}

// c. scatter. LOCAL=false: write each key straight to its global slot.
// LOCAL=true: reorder the tile by digit in shared memory first, then write
// the reordered tile out, so consecutive threads write consecutive slots
// inside each digit's run.
template <bool LOCAL>
__global__ void scatter(const unsigned *in, unsigned *out, const unsigned *offsets,
                        int shift, int blocks) {
  __shared__ unsigned warpCnt[MAX_WARPS][DIGITS];
  __shared__ unsigned roundCount[DIGITS];
  __shared__ unsigned seen[DIGITS];      // keys of each digit placed so far
  __shared__ unsigned localStart[DIGITS];
  __shared__ unsigned globalStart[DIGITS];
  __shared__ unsigned sorted[TILE];
  size_t base = (size_t)blockIdx.x * TILE;
  if (threadIdx.x < DIGITS) {
    seen[threadIdx.x] = 0;
    globalStart[threadIdx.x] = offsets[threadIdx.x * blocks + blockIdx.x];
  }
  unsigned key[PER];
  int rank[PER];
  for (int r = 0; r < PER; ++r) {  // rounds in tile order keep the sort stable
    key[r] = in[base + r * THREADS + threadIdx.x];
    int d = digitOf(key[r], shift);
    __syncthreads();
    rank[r] = rankInRound(d, warpCnt, roundCount) + seen[d];
    __syncthreads();
    if (threadIdx.x < DIGITS) seen[threadIdx.x] += roundCount[threadIdx.x];
    if (!LOCAL) out[globalStart[d] + rank[r]] = key[r];
  }
  if (!LOCAL) return;
  __syncthreads();
  if (threadIdx.x == 0) {  // where each digit's run starts inside the tile
    unsigned run = 0;
    for (int d = 0; d < DIGITS; ++d) { localStart[d] = run; run += seen[d]; }
  }
  __syncthreads();
  for (int r = 0; r < PER; ++r) {
    int d = digitOf(key[r], shift);
    sorted[localStart[d] + rank[r]] = key[r];
  }
  __syncthreads();
  for (int i = threadIdx.x; i < TILE; i += THREADS) {
    unsigned k = sorted[i];
    int d = digitOf(k, shift);
    out[globalStart[d] + (i - localStart[d])] = k;
  }
}

int main() {
  const int n = 1 << 24;  // 16M keys, a multiple of TILE
  const int blocks = n / TILE;
  std::vector<unsigned> h(n), want, got(n);
  unsigned long long s = 88172645463325252ull;
  for (auto &x : h) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; x = (unsigned)(s >> 32); }
  want = h;
  std::sort(want.begin(), want.end());

  unsigned *dA, *dB, *dIn, *dTable, *dOffsets;
  HIP_CHECK(hipMalloc(&dIn, n * sizeof(unsigned)));
  HIP_CHECK(hipMalloc(&dA, n * sizeof(unsigned)));
  HIP_CHECK(hipMalloc(&dB, n * sizeof(unsigned)));
  HIP_CHECK(hipMalloc(&dTable, DIGITS * blocks * sizeof(unsigned)));
  HIP_CHECK(hipMalloc(&dOffsets, DIGITS * blocks * sizeof(unsigned)));
  HIP_CHECK(hipMemcpy(dIn, h.data(), n * sizeof(unsigned), hipMemcpyHostToDevice));

  size_t scanBytes = 0, sortBytes = 0;
  HIP_CHECK(hipcub::DeviceScan::ExclusiveSum(nullptr, scanBytes, dTable, dOffsets, DIGITS * blocks));
  HIP_CHECK(hipcub::DeviceRadixSort::SortKeys(nullptr, sortBytes, dA, dB, n));
  void *dTemp;
  HIP_CHECK(hipMalloc(&dTemp, std::max(scanBytes, sortBytes)));

  // One full sort: copy the input into A, then 8 passes ping-ponging A <-> B.
  // After an even number of passes the result is back in A.
  auto sortHand = [&](bool local) {
    HIP_CHECK(hipMemcpy(dA, dIn, n * sizeof(unsigned), hipMemcpyDeviceToDevice));
    unsigned *src = dA, *dst = dB;
    for (int shift = 0; shift < 32; shift += BITS) {
      countDigits<<<blocks, THREADS>>>(src, dTable, shift, blocks);
      HIP_CHECK(hipcub::DeviceScan::ExclusiveSum(dTemp, scanBytes, dTable, dOffsets, DIGITS * blocks));
      if (local) scatter<true><<<blocks, THREADS>>>(src, dst, dOffsets, shift, blocks);
      else scatter<false><<<blocks, THREADS>>>(src, dst, dOffsets, shift, blocks);
      std::swap(src, dst);
    }
  };
  auto sortLib = [&] {
    HIP_CHECK(hipcub::DeviceRadixSort::SortKeys(dTemp, sortBytes, dIn, dA, n));
  };
  auto copyOnly = [&] {
    HIP_CHECK(hipMemcpy(dA, dIn, n * sizeof(unsigned), hipMemcpyDeviceToDevice));
  };

  hipEvent_t a, b;
  HIP_CHECK(hipEventCreate(&a));
  HIP_CHECK(hipEventCreate(&b));
  auto timeIt = [&](auto f) {
    f();
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipEventRecord(a));
    const int reps = 5;
    for (int r = 0; r < reps; ++r) f();
    HIP_CHECK(hipEventRecord(b));
    HIP_CHECK(hipEventSynchronize(b));
    float ms = 0;
    HIP_CHECK(hipEventElapsedTime(&ms, a, b));
    return ms / reps;
  };

  float copyMs = timeIt(copyOnly);  // the hand-written sorts include this copy
  std::printf("sorting %d random 32-bit keys, %d bits per pass, %d passes\n", n, BITS, 32 / BITS);
  std::printf("(hand-written times include one %.2f ms device copy of the input)\n", copyMs);
  std::printf("%-16s %10s %12s %8s\n", "version", "time (ms)", "Mkeys/s", "check");
  for (int v = 1; v <= 3; ++v) {
    float ms = v == 3 ? timeIt(sortLib) : timeIt([&] { sortHand(v == 2); });
    HIP_CHECK(hipMemcpy(got.data(), dA, n * sizeof(unsigned), hipMemcpyDeviceToHost));
    const char *names[] = {"", "1. direct", "2. local sort", "3. hipcub/CUB"};
    std::printf("%-16s %10.2f %12.0f %8s\n", names[v], ms, n / (ms * 1e3),
                got == want ? "ok" : "WRONG");
  }
  HIP_CHECK(hipFree(dIn));
  HIP_CHECK(hipFree(dA));
  HIP_CHECK(hipFree(dB));
  HIP_CHECK(hipFree(dTable));
  HIP_CHECK(hipFree(dOffsets));
  HIP_CHECK(hipFree(dTemp));
  return 0;
}

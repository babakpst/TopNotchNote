// histogram_demo.hip
// Companion example for: topnotchnote.com/gpu/histogram.html
//
// A 256-bin histogram of 256M bytes, three ways, on three kinds of input:
//   1. global atomics : every byte does atomicAdd on the global bin
//   2. privatized     : each block keeps its own 256 bins in shared memory,
//                       then adds them to the global bins once at the end
//                       (the two-phase scheme in Nikolay Sakharnykh's NVIDIA
//                       blog post on shared-memory atomics, 2015)
//   3. runs merged    : version 2, but each thread first merges runs of the
//                       same bin in a register and issues one atomic per
//                       run (the "RLE" option in CUB's histogram policy)
//   4. library        : hipcub::DeviceHistogram::HistogramEven (CUB on
//                       Nvidia)
// Inputs: uniform random bytes (contention spread over 256 bins), "skewed"
// (about 90% of bytes take one value), and "constant" (every byte the same:
// every update goes to one bin, the worst case for atomics).
// Prints time and input bandwidth (bytes read / time) and checks every bin
// against a CPU count.
//
// Compile:  hipcc -O2 -o main histogram_demo.hip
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

constexpr int BINS = 256;
constexpr int THREADS = 256;

// Both kernels read the input 4 bytes at a time with a grid-stride loop, so
// they differ only in where the counting happens.

// 1. Every byte is one atomic on global memory.
__global__ void histGlobal(const unsigned *in, size_t nWords, unsigned *bins) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < nWords;
       i += (size_t)gridDim.x * blockDim.x) {
    unsigned w = in[i];
    atomicAdd(&bins[w & 0xff], 1u);
    atomicAdd(&bins[(w >> 8) & 0xff], 1u);
    atomicAdd(&bins[(w >> 16) & 0xff], 1u);
    atomicAdd(&bins[w >> 24], 1u);
  }
}

// 2. Privatize: count into this block's copy in shared memory, merge once.
__global__ void histShared(const unsigned *in, size_t nWords, unsigned *bins) {
  __shared__ unsigned local[BINS];
  for (int b = threadIdx.x; b < BINS; b += blockDim.x) local[b] = 0;
  __syncthreads();
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < nWords;
       i += (size_t)gridDim.x * blockDim.x) {
    unsigned w = in[i];
    atomicAdd(&local[w & 0xff], 1u);
    atomicAdd(&local[(w >> 8) & 0xff], 1u);
    atomicAdd(&local[(w >> 16) & 0xff], 1u);
    atomicAdd(&local[w >> 24], 1u);
  }
  __syncthreads();
  for (int b = threadIdx.x; b < BINS; b += blockDim.x)
    if (local[b]) atomicAdd(&bins[b], local[b]);  // BINS atomics per block, not n
}

// 3. Privatize, and merge runs first: a thread keeps (bin, count) in
// registers and only issues an atomic when the bin changes. On data with
// long runs of one value, most atomics disappear.
__global__ void histRuns(const unsigned *in, size_t nWords, unsigned *bins) {
  __shared__ unsigned local[BINS];
  for (int b = threadIdx.x; b < BINS; b += blockDim.x) local[b] = 0;
  __syncthreads();
  unsigned cur = 0, cnt = 0;
  auto add = [&](unsigned bin) {
    if (bin == cur) { ++cnt; return; }
    if (cnt) atomicAdd(&local[cur], cnt);
    cur = bin;
    cnt = 1;
  };
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < nWords;
       i += (size_t)gridDim.x * blockDim.x) {
    unsigned w = in[i];
    add(w & 0xff);
    add((w >> 8) & 0xff);
    add((w >> 16) & 0xff);
    add(w >> 24);
  }
  if (cnt) atomicAdd(&local[cur], cnt);
  __syncthreads();
  for (int b = threadIdx.x; b < BINS; b += blockDim.x)
    if (local[b]) atomicAdd(&bins[b], local[b]);
}

int main() {
  const size_t n = (size_t)1 << 28;  // 256M bytes
  hipDeviceProp_t prop;
  HIP_CHECK(hipGetDeviceProperties(&prop, 0));
  const int blocks = prop.multiProcessorCount * 8;  // a few blocks per SM/CU

  std::vector<unsigned char> h(n);
  unsigned char *dIn;
  unsigned *dBins;
  HIP_CHECK(hipMalloc(&dIn, n));
  HIP_CHECK(hipMalloc(&dBins, BINS * sizeof(unsigned)));
  size_t cubBytes = 0;
  void *dCub = nullptr;
  HIP_CHECK(hipcub::DeviceHistogram::HistogramEven(nullptr, cubBytes, dIn, dBins,
                                                   BINS + 1, 0, BINS, (int)n));
  HIP_CHECK(hipMalloc(&dCub, cubBytes));

  hipEvent_t a, b;
  HIP_CHECK(hipEventCreate(&a));
  HIP_CHECK(hipEventCreate(&b));
  const char *inputs[] = {"uniform", "skewed 90%", "constant"};
  std::printf("256-bin histogram of %zu MB, %d blocks of %d threads\n", n >> 20, blocks, THREADS);
  std::printf("%-12s %-18s %10s %10s %8s\n", "input", "version", "time (ms)", "GB/s", "check");
  for (int in = 0; in < 3; ++in) {
    unsigned s = 2024;
    for (size_t i = 0; i < n; ++i) {
      s = s * 1103515245u + 12345u;
      unsigned r = s >> 16;
      if (in == 0) h[i] = (unsigned char)r;
      if (in == 1) h[i] = (r % 10) ? 77 : (unsigned char)(r >> 4);
      if (in == 2) h[i] = 77;
    }
    std::vector<unsigned> want(BINS, 0), got(BINS);
    for (size_t i = 0; i < n; ++i) want[h[i]]++;
    HIP_CHECK(hipMemcpy(dIn, h.data(), n, hipMemcpyHostToDevice));

    for (int v = 1; v <= 4; ++v) {
      auto run = [&] {
        HIP_CHECK(hipMemset(dBins, 0, BINS * sizeof(unsigned)));
        if (v == 1) histGlobal<<<blocks, THREADS>>>((const unsigned *)dIn, n / 4, dBins);
        if (v == 2) histShared<<<blocks, THREADS>>>((const unsigned *)dIn, n / 4, dBins);
        if (v == 3) histRuns<<<blocks, THREADS>>>((const unsigned *)dIn, n / 4, dBins);
        if (v == 4) HIP_CHECK(hipcub::DeviceHistogram::HistogramEven(dCub, cubBytes, dIn, dBins,
                                                                     BINS + 1, 0, BINS, (int)n));
      };
      run();  // warm-up, and the result we check
      HIP_CHECK(hipGetLastError());
      HIP_CHECK(hipMemcpy(got.data(), dBins, BINS * sizeof(unsigned), hipMemcpyDeviceToHost));
      bool ok = got == want;
      const int reps = 5;
      HIP_CHECK(hipEventRecord(a));
      for (int r = 0; r < reps; ++r) run();
      HIP_CHECK(hipEventRecord(b));
      HIP_CHECK(hipEventSynchronize(b));
      float ms = 0;
      HIP_CHECK(hipEventElapsedTime(&ms, a, b));
      ms /= reps;
      const char *names[] = {"", "1. global atomics", "2. privatized", "3. runs merged", "4. hipcub/CUB"};
      std::printf("%-12s %-18s %10.3f %10.1f %8s\n", inputs[in], names[v], ms, n / (ms * 1e6),
                  ok ? "ok" : "WRONG");
    }
  }
  HIP_CHECK(hipFree(dIn));
  HIP_CHECK(hipFree(dBins));
  HIP_CHECK(hipFree(dCub));
  return 0;
}

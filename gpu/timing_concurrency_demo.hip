// timing_concurrency_demo.hip
// Companion example for: topnotchnote.com/gpu/timing_gpu_code.html
//
// What else is running, and what is in the data, both change a kernel's time:
//   1. The same kernel timed alone, then with a second stream busy.
//   2. The same kernel timed alone, then with a host-to-device copy running.
//   3. The same kernel on different input values, same size.
//   4. A second process on the same GPU: start "./main neighbour 20" in another
//      terminal, then run "./main" again and compare the "alone" rows.
//
// Compile:  hipcc -O2 -o main timing_concurrency_demo.hip
// Nvidia:   hipcc also targets Nvidia (HIP_PLATFORM=nvidia), or swap the hip
//           prefix for cuda in the API calls and build with nvcc.

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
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

using Clock = std::chrono::steady_clock;

static double millisSince(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

// Compute bound: many operations per element.
__global__ void computeKernel(float *data, int n, int iters) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float x = data[i];
  for (int k = 0; k < iters; ++k) x = x * 0.999f + 0.001f;
  data[i] = x;
}

// Memory bound: one read and one write per element.
__global__ void copyKernel(const float4 *in, float4 *out, int n4) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n4) out[i] = in[i];
}

// Same arithmetic whatever the values are: multiply only, so a subnormal input
// stays subnormal.
__global__ void scaleKernel(const float *in, float *out, int n, int iters) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float x = in[i];
  for (int k = 0; k < iters; ++k) x = x * ((k & 1) ? 1.25f : 0.8f);
  out[i] = x;
}

// The value picks the bin, so the input decides how many threads collide.
__global__ void histogramKernel(const unsigned *in, unsigned *bins, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) atomicAdd(&bins[in[i] & 255u], 1u);
}

static const int kBlock = 256;
static int blocksFor(int n) { return (n + kBlock - 1) / kBlock; }

static float eventMs(hipEvent_t start, hipEvent_t stop) {
  float ms = 0.0f;
  HIP_CHECK(hipEventSynchronize(stop));
  HIP_CHECK(hipEventElapsedTime(&ms, start, stop));
  return ms;
}

struct Stats { float min, median, max; };

static Stats summarize(std::vector<float> t) {
  std::sort(t.begin(), t.end());
  return {t.front(), t[t.size() / 2], t.back()};
}

static void print(const char *name, Stats s) {
  std::printf("   %-34s min %7.3f  median %7.3f  max %7.3f ms\n",
              name, s.min, s.median, s.max);
}

// Times `launch` with events in stream `s`. Before each timed run, `load` queues
// work in another stream that lasts longer than the timed kernel.
template <class Load, class Launch>
static Stats timeRuns(int runs, hipStream_t s, hipStream_t other,
                      Load load, Launch launch) {
  hipEvent_t start, stop;
  HIP_CHECK(hipEventCreate(&start));
  HIP_CHECK(hipEventCreate(&stop));
  launch();  // warmup
  HIP_CHECK(hipDeviceSynchronize());
  std::vector<float> t(runs);
  for (int r = 0; r < runs; ++r) {
    load();
    HIP_CHECK(hipEventRecord(start, s));
    launch();
    HIP_CHECK(hipEventRecord(stop, s));
    t[r] = eventMs(start, stop);
    HIP_CHECK(hipStreamSynchronize(other));
  }
  HIP_CHECK(hipGetLastError());
  HIP_CHECK(hipEventDestroy(start));
  HIP_CHECK(hipEventDestroy(stop));
  return summarize(t);
}

int main(int argc, char **argv) {
  hipDeviceProp_t prop;
  HIP_CHECK(hipGetDeviceProperties(&prop, 0));

  const int n = 1 << 22;      // 16 MiB of floats
  const int n4 = 1 << 22;     // 64 MiB of float4
  const int iters = 1000;
  float *d_a, *d_b;
  HIP_CHECK(hipMalloc(&d_a, n * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_b, n * sizeof(float)));
  HIP_CHECK(hipMemset(d_a, 0, n * sizeof(float)));
  HIP_CHECK(hipMemset(d_b, 0, n * sizeof(float)));

  if (argc > 1 && !std::strcmp(argv[1], "neighbour")) {
    const double seconds = argc > 2 ? std::atof(argv[2]) : 20.0;
    std::printf("keeping the GPU busy for %.0f s\n", seconds);
    std::fflush(stdout);
    auto t = Clock::now();
    while (millisSince(t) < seconds * 1000.0) {
      for (int k = 0; k < 4; ++k) computeKernel<<<blocksFor(n), kBlock>>>(d_b, n, iters);
      HIP_CHECK(hipDeviceSynchronize());
    }
    return 0;
  }

  std::printf("Device: %s, %d SMs/CUs\n\n", prop.name, prop.multiProcessorCount);
  hipStream_t sA, sB;
  HIP_CHECK(hipStreamCreate(&sA));
  HIP_CHECK(hipStreamCreate(&sB));

  float4 *d_in, *d_out;
  HIP_CHECK(hipMalloc(&d_in, n4 * sizeof(float4)));
  HIP_CHECK(hipMalloc(&d_out, n4 * sizeof(float4)));
  HIP_CHECK(hipMemset(d_in, 0, n4 * sizeof(float4)));

  const int runs = 50;
  auto nothing = [] {};
  auto compute = [&] { computeKernel<<<blocksFor(n), kBlock, 0, sA>>>(d_a, n, iters); };
  auto copy = [&] { copyKernel<<<blocksFor(n4), kBlock, 0, sA>>>(d_in, d_out, n4); };
  auto busyB = [&] {
    for (int k = 0; k < 3; ++k) computeKernel<<<blocksFor(n), kBlock, 0, sB>>>(d_b, n, iters);
  };

  // Bring the clocks up from idle before the first timed row.
  for (auto t = Clock::now(); millisSince(t) < 2000.0;) {
    compute();
    HIP_CHECK(hipDeviceSynchronize());
  }

  // 1. A second stream.
  std::printf("1. a compute-bound kernel in stream A, %d runs\n", runs);
  Stats alone = timeRuns(runs, sA, sB, nothing, compute);
  print("alone", alone);
  Stats shared = timeRuns(runs, sA, sB, busyB, compute);
  print("stream B busy", shared);

  // Throughput: how long do 20 + 20 kernels take, one stream vs two?
  const int batch = 20;
  double oneMs = 1e30, twoMs = 1e30;
  for (int rep = 0; rep < 3; ++rep) {
    auto t = Clock::now();
    for (int k = 0; k < batch; ++k) {
      computeKernel<<<blocksFor(n), kBlock, 0, sA>>>(d_a, n, iters);
      computeKernel<<<blocksFor(n), kBlock, 0, sA>>>(d_b, n, iters);
    }
    HIP_CHECK(hipDeviceSynchronize());
    oneMs = std::min(oneMs, millisSince(t));
    t = Clock::now();
    for (int k = 0; k < batch; ++k) {
      computeKernel<<<blocksFor(n), kBlock, 0, sA>>>(d_a, n, iters);
      computeKernel<<<blocksFor(n), kBlock, 0, sB>>>(d_b, n, iters);
    }
    HIP_CHECK(hipDeviceSynchronize());
    twoMs = std::min(twoMs, millisSince(t));
  }
  std::printf("   %d kernels, one stream:  %7.1f ms -> %5.1f kernels/s\n",
              2 * batch, oneMs, 2 * batch / oneMs * 1000);
  std::printf("   %d kernels, two streams: %7.1f ms -> %5.1f kernels/s\n\n",
              2 * batch, twoMs, 2 * batch / twoMs * 1000);

  // 2. A host-to-device copy from pinned memory, long enough to cover the kernel.
  const size_t xfer = size_t(256) << 20;
  void *h_buf, *d_buf;
  HIP_CHECK(hipHostMalloc(&h_buf, xfer));
  std::memset(h_buf, 1, xfer);
  HIP_CHECK(hipMalloc(&d_buf, xfer));
  auto upload = [&] {
    HIP_CHECK(hipMemcpyAsync(d_buf, h_buf, xfer, hipMemcpyHostToDevice, sB));
  };
  std::printf("2. a kernel in stream A, with a 256 MiB upload in stream B\n");
  print("upload by itself", timeRuns(10, sB, sA, nothing, upload));
  print("compute-bound, alone", timeRuns(runs, sA, sB, nothing, compute));
  print("compute-bound, during upload", timeRuns(runs, sA, sB, upload, compute));
  print("memory-bound, alone", timeRuns(runs, sA, sB, nothing, copy));
  print("memory-bound, during upload", timeRuns(runs, sA, sB, upload, copy));
  std::printf("\n");

  // 3. Same size, different values.
  std::printf("3. the same kernel on different input values\n");
  std::mt19937 rng(1);
  std::vector<float> h_f(n);
  auto scaleRow = [&](const char *name) {
    HIP_CHECK(hipMemcpy(d_a, h_f.data(), n * sizeof(float), hipMemcpyHostToDevice));
    print(name, timeRuns(runs, sA, sB, nothing, [&] {
      scaleKernel<<<blocksFor(n), kBlock, 0, sA>>>(d_a, d_b, n, iters);
    }));
  };
  scaleRow("arithmetic, all zeros");
  std::uniform_real_distribution<float> uni(0.5f, 1.0f);
  for (float &v : h_f) v = uni(rng);
  scaleRow("arithmetic, random");
  for (float &v : h_f) v *= 1e-39f;
  scaleRow("arithmetic, subnormal");

  std::vector<unsigned> h_u(n, 0u);
  unsigned *d_keys, *d_bins;
  HIP_CHECK(hipMalloc(&d_keys, n * sizeof(unsigned)));
  HIP_CHECK(hipMalloc(&d_bins, 256 * sizeof(unsigned)));
  HIP_CHECK(hipMemset(d_bins, 0, 256 * sizeof(unsigned)));
  auto histRow = [&](const char *name) {
    HIP_CHECK(hipMemcpy(d_keys, h_u.data(), n * sizeof(unsigned), hipMemcpyHostToDevice));
    print(name, timeRuns(runs, sA, sB, nothing, [&] {
      histogramKernel<<<blocksFor(n), kBlock, 0, sA>>>(d_keys, d_bins, n);
    }));
  };
  histRow("histogram, all zeros");
  for (unsigned &v : h_u) v = rng();
  histRow("histogram, random");

  HIP_CHECK(hipFree(d_bins));
  HIP_CHECK(hipFree(d_keys));
  HIP_CHECK(hipFree(d_buf));
  HIP_CHECK(hipHostFree(h_buf));
  HIP_CHECK(hipFree(d_out));
  HIP_CHECK(hipFree(d_in));
  HIP_CHECK(hipFree(d_b));
  HIP_CHECK(hipFree(d_a));
  HIP_CHECK(hipStreamDestroy(sA));
  HIP_CHECK(hipStreamDestroy(sB));
  return 0;
}

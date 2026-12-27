// tuning_checklist_demo.hip
// Companion example for: topnotchnote.com/gpu/kernel_tuning_checklist.html
//
// Two checklist items, measured:
//   1. A constant written without the f suffix (0.999 instead of 0.999f)
//      turns float arithmetic into double arithmetic.
//   2. The same work, split between two branches. In one version every warp
//      holds threads from both branches; in the other each group of 64 threads
//      takes a single branch, so no warp (32 or 64 threads wide) diverges.
//
// Compile:  hipcc -O2 -o main tuning_checklist_demo.hip
// Nvidia:   hipcc also targets Nvidia (HIP_PLATFORM=nvidia), or swap the hip
//           prefix for cuda in the API calls and build with nvcc. With nvcc,
//           add -Xptxas -warn-double-usage to have the compiler report check 1.

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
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

using Clock = std::chrono::steady_clock;

constexpr int kN = 1 << 22;    // elements, one per thread
constexpr int kBlock = 256;    // threads per block
constexpr int kSteps = 256;    // arithmetic steps per element
constexpr int kWarmup = 5;
constexpr int kReps = 21;

// Check 1. The only difference between these two kernels is the f suffix.
__global__ void steps_float(const float *in, float *out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  float v = in[i];
  for (int s = 0; s < kSteps; ++s) v = v * 0.999f + 0.001f;
  out[i] = v;
}

__global__ void steps_double(const float *in, float *out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  float v = in[i];
  for (int s = 0; s < kSteps; ++s) v = v * 0.999 + 0.001;
  out[i] = v;
}

// Check 2. Two different loops of the same length. group = 1 alternates the
// branch between neighboring threads; group = 64 gives 64 neighbors the same one.
__global__ void branchy(const float *in, float *out, int group) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  float v = in[i];
  if ((i / group) % 2 == 0) {
    for (int s = 0; s < kSteps; ++s) v = v * 0.999f + 0.001f;
  } else {
    for (int s = 0; s < kSteps; ++s) v = (v - 0.002f) * 0.998f;
  }
  out[i] = v;
}

template <typename Launch>
double time_ms(const char *name, Launch launch) {
  for (int r = 0; r < kWarmup; ++r) launch();
  HIP_CHECK(hipDeviceSynchronize());
  std::vector<double> ms;
  for (int r = 0; r < kReps; ++r) {
    auto t0 = Clock::now();
    launch();
    HIP_CHECK(hipDeviceSynchronize());
    ms.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
  }
  std::sort(ms.begin(), ms.end());
  std::printf("%-44s median %8.3f ms  (min %8.3f, max %8.3f)\n", name,
              ms[kReps / 2], ms.front(), ms.back());
  return ms[kReps / 2];
}

int main() {
  std::vector<float> host(kN), a(kN), b(kN);
  for (int i = 0; i < kN; ++i) host[i] = (float)(i % 1000) / 1000.0f;

  float *in, *out;
  size_t bytes = kN * sizeof(float);
  HIP_CHECK(hipMalloc((void **)&in, bytes));
  HIP_CHECK(hipMalloc((void **)&out, bytes));
  HIP_CHECK(hipMemcpy(in, host.data(), bytes, hipMemcpyHostToDevice));
  const int blocks = kN / kBlock;

  // Let the clock settle before anything is timed.
  auto t0 = Clock::now();
  while (std::chrono::duration<double>(Clock::now() - t0).count() < 2.0) {
    steps_float<<<blocks, kBlock>>>(in, out);
    HIP_CHECK(hipDeviceSynchronize());
  }

  std::printf("Check 1: the f suffix\n");
  double tf = time_ms("  0.999f and 0.001f", [&] { steps_float<<<blocks, kBlock>>>(in, out); });
  HIP_CHECK(hipMemcpy(a.data(), out, bytes, hipMemcpyDeviceToHost));
  double td = time_ms("  0.999 and 0.001", [&] { steps_double<<<blocks, kBlock>>>(in, out); });
  HIP_CHECK(hipMemcpy(b.data(), out, bytes, hipMemcpyDeviceToHost));
  double worst = 0;
  for (int i = 0; i < kN; ++i) worst = std::max(worst, (double)std::fabs(a[i] - b[i]));
  std::printf("  double constants are %.1fx slower; largest difference in the results %.2g\n\n",
              td / tf, worst);

  std::printf("Check 2: divergence\n");
  double t64 = time_ms("  groups of 64 threads share a branch", [&] { branchy<<<blocks, kBlock>>>(in, out, 64); });
  double t1 = time_ms("  neighboring threads take different branches", [&] { branchy<<<blocks, kBlock>>>(in, out, 1); });
  std::printf("  mixing the branches inside a warp is %.2fx slower\n", t1 / t64);

  HIP_CHECK(hipFree(in));
  HIP_CHECK(hipFree(out));
  return 0;
}

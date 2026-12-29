// block_shape.hip
// Companion example for: topnotchnote.com/attention/wave64_tiles.html
//
// A block is carved into whole wavefronts (warps). If its thread count is not a
// multiple of the wave size, the last wave runs with lanes switched off for the
// whole kernel, and nothing reports it. This program does the same total work,
// the same number of threads, with different block sizes, and prints the lane
// efficiency next to the time.
//
// It reads the wave size from the device, so the same source shows the trap at
// 32 lanes (Nvidia, CDNA 5) and at 64 (CDNA 1-4), where a 32-thread block is
// half empty.
//
// Compile:  hipcc -O2 -o main block_shape.hip
// Nvidia:   hipcc also targets Nvidia (HIP_PLATFORM=nvidia)

#include <hip/hip_runtime.h>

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

// Pure arithmetic, so the time follows the number of waves issued.
__global__ void work(float* out, int iters) {
  float x = 1.0f + 1e-6f * threadIdx.x, y = 0.5f;
  for (int i = 0; i < iters; ++i) {
    x = x * 0.999f + y;
    y = y * 0.998f + x * 1e-3f;
  }
  if (y == -1.0f) out[0] = x;  // never true; keeps the loop alive
}

int main() {
  hipDeviceProp_t p;
  HIP_CHECK(hipGetDeviceProperties(&p, 0));
  const int W = p.warpSize;
  const int total = W * 3 * 4096;  // divisible by every block size below
  float* out;
  HIP_CHECK(hipMalloc(&out, sizeof(float)));
  hipEvent_t t0, t1;
  HIP_CHECK(hipEventCreate(&t0));
  HIP_CHECK(hipEventCreate(&t1));

  std::printf("%s, wave size %d, %d threads in total\n", p.name, W, total);
  std::printf("%7s %7s %10s %11s %9s\n", "block", "waves", "lanes used", "waves total", "best ms");
  const int sizes[] = {W / 4, W / 2, W * 3 / 4, W, W * 3 / 2, W * 2, W * 4, W * 8};
  for (int b : sizes) {
    int waves = (b + W - 1) / W;
    float best = 1e30f;
    for (int r = 0; r < 12; ++r) {
      HIP_CHECK(hipEventRecord(t0));
      hipLaunchKernelGGL(work, dim3(total / b), dim3(b), 0, 0, out, 4000);
      HIP_CHECK(hipEventRecord(t1));
      HIP_CHECK(hipEventSynchronize(t1));
      float ms;
      HIP_CHECK(hipEventElapsedTime(&ms, t0, t1));
      if (r > 1) best = std::min(best, ms);
    }
    std::printf("%7d %7d %9.0f%% %11d %9.3f\n", b, waves, 100.0 * b / (waves * W), total / b * waves, best);
  }
  HIP_CHECK(hipFree(out));
  return 0;
}

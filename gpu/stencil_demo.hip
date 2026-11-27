// stencil_demo.hip
// Companion example for: topnotchnote.com/gpu/stencil.html
//
// An 8th-order 2D Laplacian on a 4096 x 4096 float grid: every output point
// reads its own value and 4 neighbours in each of the 4 directions, 17 reads
// for 1 write. The same input value is needed by 17 different outputs, so
// the question is where that reuse happens. Versions:
//   0. copy         : the speed limit, read once and write once
//   1. naive        : every thread reads its 17 inputs from global memory and
//                     leaves the reuse to the caches
//   2. shared tile  : a block loads its 32 x 8 tile plus a 4-wide halo on all
//                     sides into shared memory once, then reads neighbours
//                     from there (the pattern in Mark Harris's NVIDIA blog
//                     post on finite differences, 2013). The halo makes it
//                     load 40 x 16 = 640 values for 256 outputs.
//   2b. same, 32 x 32 : a taller tile, 40 x 40 = 1600 loads for 1024 outputs
//   3. register y   : one thread walks down a column, keeping the 9 values it
//                     needs in y in registers and shifting them each step;
//                     only the x neighbours come from shared memory
// Points within 4 of the edge are left at zero. Prints time, effective
// bandwidth (one read and one write of the grid, divided by time), checks
// every point against a CPU result, and prints how many threads of each
// shared-memory version fit on one SM/CU at once.
//
// Compile:  hipcc -O2 -o main stencil_demo.hip
// Nvidia:   hipcc also targets Nvidia (HIP_PLATFORM=nvidia), or swap the hip
//           prefix for cuda in the API calls and build with nvcc.

#include <hip/hip_runtime.h>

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

constexpr int N = 4096;  // grid is N x N
constexpr int R = 4;     // stencil radius: 8th-order central differences
constexpr int BX = 32, BY = 8;

// Second-derivative weights, 8th order, unit spacing: w[0] for the centre,
// w[k] for the points k away on either side.
__constant__ float w[R + 1] = {-205.0f / 72, 8.0f / 5, -1.0f / 5, 8.0f / 315, -1.0f / 560};

__device__ __host__ inline bool interior(int x, int y) {
  return x >= R && x < N - R && y >= R && y < N - R;
}

__global__ void copyKernel(const float *__restrict__ in, float *__restrict__ out) {
  int x = blockIdx.x * BX + threadIdx.x, y = blockIdx.y * BY + threadIdx.y;
  out[(size_t)y * N + x] = in[(size_t)y * N + x];
}

// 1. Naive: 17 global loads per point. Neighbouring threads load
// overlapping data, so the caches see the same lines again and again.
__global__ void stencilNaive(const float *__restrict__ in, float *__restrict__ out) {
  int x = blockIdx.x * BX + threadIdx.x, y = blockIdx.y * BY + threadIdx.y;
  size_t i = (size_t)y * N + x;
  if (!interior(x, y)) { out[i] = 0.0f; return; }
  float v = 2.0f * w[0] * in[i];  // centre counts once for x and once for y
  for (int k = 1; k <= R; ++k)
    v += w[k] * (in[i - k] + in[i + k] + in[i - (size_t)k * N] + in[i + (size_t)k * N]);
  out[i] = v;
}

// 2. Shared tile with halo. The block cooperatively loads
// (BY + 2R) x (BX + 2R) values, each exactly once, then every thread reads
// its 17 inputs from shared memory. TBY is the tile (and block) height.
template <int TBY>
__global__ void stencilShared(const float *__restrict__ in, float *__restrict__ out) {
  __shared__ float s[TBY + 2 * R][BX + 2 * R];
  int x0 = blockIdx.x * BX - R, y0 = blockIdx.y * TBY - R;  // tile origin, halo included
  for (int ty = threadIdx.y; ty < TBY + 2 * R; ty += TBY)
    for (int tx = threadIdx.x; tx < BX + 2 * R; tx += BX) {
      int gx = x0 + tx, gy = y0 + ty;
      s[ty][tx] = (gx >= 0 && gx < N && gy >= 0 && gy < N) ? in[(size_t)gy * N + gx] : 0.0f;
    }
  __syncthreads();
  int x = blockIdx.x * BX + threadIdx.x, y = blockIdx.y * TBY + threadIdx.y;
  size_t i = (size_t)y * N + x;
  if (!interior(x, y)) { out[i] = 0.0f; return; }
  int sx = threadIdx.x + R, sy = threadIdx.y + R;
  float v = 2.0f * w[0] * s[sy][sx];
  for (int k = 1; k <= R; ++k)
    v += w[k] * (s[sy][sx - k] + s[sy][sx + k] + s[sy - k][sx] + s[sy + k][sx]);
  out[i] = v;
}

// 3. Stream down y with a register queue. A block of BX threads owns a
// strip BX wide and ROWS tall. Each thread holds the 2R+1 values of its own
// column that the y-direction needs; each step it loads one new row, shifts
// the queue, and gets the x neighbours from a one-row shared buffer.
constexpr int ROWS = 256;
__global__ void stencilRegisters(const float *__restrict__ in, float *__restrict__ out) {
  __shared__ float row[BX + 2 * R];
  int x = blockIdx.x * BX + threadIdx.x;
  int yStart = blockIdx.y * ROWS;
  float q[2 * R + 1];  // q[R] is the current point; q[0] is R rows above
  for (int k = 0; k < 2 * R; ++k) {
    int y = yStart - R + k;
    q[k + 1] = (y >= 0 && y < N) ? in[(size_t)y * N + x] : 0.0f;
  }
  for (int y = yStart; y < yStart + ROWS; ++y) {
    for (int k = 0; k < 2 * R; ++k) q[k] = q[k + 1];  // shift the queue up
    int yn = y + R;
    q[2 * R] = (yn < N) ? in[(size_t)yn * N + x] : 0.0f;
    __syncthreads();  // everyone is done with the previous row
    row[threadIdx.x + R] = q[R];
    if (threadIdx.x < R) {  // the x halo of this row
      int xl = x - R, xr = x + BX;
      row[threadIdx.x] = xl >= 0 ? in[(size_t)y * N + xl] : 0.0f;
      row[threadIdx.x + BX + R] = xr < N ? in[(size_t)y * N + xr] : 0.0f;
    }
    __syncthreads();
    size_t i = (size_t)y * N + x;
    if (!interior(x, y)) { out[i] = 0.0f; continue; }
    int sx = threadIdx.x + R;
    float v = 2.0f * w[0] * q[R];
    for (int k = 1; k <= R; ++k)
      v += w[k] * (row[sx - k] + row[sx + k] + q[R - k] + q[R + k]);
    out[i] = v;
  }
}

int main() {
  const size_t count = (size_t)N * N, bytes = count * sizeof(float);
  std::vector<float> h(count), want(count, 0.0f), got(count);
  for (int y = 0; y < N; ++y)
    for (int x = 0; x < N; ++x)
      h[(size_t)y * N + x] = std::sin(0.01f * x) * std::cos(0.013f * y);
  const float hw[R + 1] = {-205.0f / 72, 8.0f / 5, -1.0f / 5, 8.0f / 315, -1.0f / 560};
  for (int y = R; y < N - R; ++y)
    for (int x = R; x < N - R; ++x) {
      size_t i = (size_t)y * N + x;
      float v = 2.0f * hw[0] * h[i];
      for (int k = 1; k <= R; ++k)
        v += hw[k] * (h[i - k] + h[i + k] + h[i - (size_t)k * N] + h[i + (size_t)k * N]);
      want[i] = v;
    }

  float *dIn, *dOut;
  HIP_CHECK(hipMalloc(&dIn, bytes));
  HIP_CHECK(hipMalloc(&dOut, bytes));
  HIP_CHECK(hipMemcpy(dIn, h.data(), bytes, hipMemcpyHostToDevice));

  hipEvent_t a, b;
  HIP_CHECK(hipEventCreate(&a));
  HIP_CHECK(hipEventCreate(&b));
  hipDeviceProp_t prop;
  HIP_CHECK(hipGetDeviceProperties(&prop, 0));
  auto occ = [&](const void *k, int threads) {  // how many threads fit on one SM/CU
    int blocks = 0;
    HIP_CHECK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, k, threads, 0));
    std::printf("   (%d of %d threads resident per SM/CU)\n", blocks * threads,
                prop.maxThreadsPerMultiProcessor);
  };
  std::printf("8th-order 2D Laplacian, %d x %d floats (%zu MB)\n", N, N, bytes >> 20);
  std::printf("%-17s %10s %10s %12s %8s\n", "version", "time (ms)", "GB/s", "Gpoints/s", "check");
  for (int v = 0; v <= 4; ++v) {
    auto run = [&] {
      dim3 block(BX, BY), grid(N / BX, N / BY);
      if (v == 0) copyKernel<<<grid, block>>>(dIn, dOut);
      if (v == 1) stencilNaive<<<grid, block>>>(dIn, dOut);
      if (v == 2) stencilShared<BY><<<grid, block>>>(dIn, dOut);
      if (v == 3) stencilShared<32><<<dim3(N / BX, N / 32), dim3(BX, 32)>>>(dIn, dOut);
      if (v == 4) stencilRegisters<<<dim3(N / BX, N / ROWS), BX>>>(dIn, dOut);
    };
    HIP_CHECK(hipMemset(dOut, 0xff, bytes));
    run();
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipMemcpy(got.data(), dOut, bytes, hipMemcpyDeviceToHost));
    bool ok = true;
    if (v == 0) {
      for (size_t i = 0; i < count && ok; ++i) ok = got[i] == h[i];
    } else {  // the order of the adds differs from the CPU loop: compare closely, not exactly
      for (size_t i = 0; i < count && ok; ++i) ok = std::fabs(got[i] - want[i]) <= 1e-6f;
    }
    const int reps = 20;
    HIP_CHECK(hipEventRecord(a));
    for (int r = 0; r < reps; ++r) run();
    HIP_CHECK(hipEventRecord(b));
    HIP_CHECK(hipEventSynchronize(b));
    float ms = 0;
    HIP_CHECK(hipEventElapsedTime(&ms, a, b));
    ms /= reps;
    const char *names[] = {"0. copy", "1. naive", "2. shared 32x8", "2b. shared 32x32", "3. register y"};
    std::printf("%-17s %10.3f %10.1f %12.2f %8s\n", names[v], ms, 2.0 * bytes / (ms * 1e6),
                count / (ms * 1e6), ok ? "ok" : "WRONG");
    if (v == 2) occ((const void *)stencilShared<BY>, BX * BY);
    if (v == 3) occ((const void *)stencilShared<32>, BX * 32);
    if (v == 4) occ((const void *)stencilRegisters, BX);
  }
  HIP_CHECK(hipFree(dIn));
  HIP_CHECK(hipFree(dOut));
  return 0;
}

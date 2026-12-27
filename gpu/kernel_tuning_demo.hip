// kernel_tuning_demo.hip
// Companion example for: topnotchnote.com/gpu/kernel_tuning.html
//
// One kernel, y = A * x for a row-major matrix, tuned one change at a time:
//   v0  one thread per row, running sum kept in global memory
//   v1  running sum kept in a register
//   v2  one block per row: neighboring threads read neighboring columns
//   v3  16-byte (float4) loads
//   v4  the same kernel at several block sizes
//   v5  the inner loop unrolled by hand
// Every version is timed the same way and checked against a CPU result.
// A read-only kernel measures how fast this GPU can read the matrix at all.
//
// Compile:  hipcc -O2 -o main kernel_tuning_demo.hip
//           add -DWITH_BLAS -lhipblas to time the vendor library's gemv too
// Nvidia:   hipcc also targets Nvidia (HIP_PLATFORM=nvidia), or swap the hip
//           prefix for cuda in the API calls and build with nvcc.

#include <hip/hip_runtime.h>
#ifdef WITH_BLAS
#include <hipblas/hipblas.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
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

// v0: thread = row. Every step of the loop reads and writes y in global memory.
__global__ void gemv_v0(const float *A, const float *x, float *y, int rows, int cols) {
  int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= rows) return;
  y[r] = 0.0f;
  for (int c = 0; c < cols; ++c) y[r] += A[(size_t)r * cols + c] * x[c];
}

// v1: the sum lives in a register and is written once.
__global__ void gemv_v1(const float *A, const float *x, float *y, int rows, int cols) {
  int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= rows) return;
  float sum = 0.0f;
  for (int c = 0; c < cols; ++c) sum += A[(size_t)r * cols + c] * x[c];
  y[r] = sum;
}

// Adds one value per thread into thread 0's slot. blockDim.x is a power of two.
template <int kThreads>
__device__ float blockSum(float *slots, float mine) {
  slots[threadIdx.x] = mine;
  for (int half = kThreads / 2; half > 0; half /= 2) {
    __syncthreads();
    if ((int)threadIdx.x < half) slots[threadIdx.x] += slots[threadIdx.x + half];
  }
  return slots[0];  // only meaningful in thread 0
}

// v2: block = row. Thread t reads columns t, t + kThreads, t + 2 * kThreads, ...
template <int kThreads>
__global__ void gemv_v2(const float *A, const float *x, float *y, int cols) {
  __shared__ float slots[kThreads];
  const float *row = A + (size_t)blockIdx.x * cols;
  float sum = 0.0f;
  for (int c = threadIdx.x; c < cols; c += kThreads) sum += row[c] * x[c];
  sum = blockSum<kThreads>(slots, sum);
  if (threadIdx.x == 0) y[blockIdx.x] = sum;
}

// v3 and v4: the same, four columns per load. cols is a multiple of 4.
template <int kThreads>
__global__ void gemv_v3(const float *A, const float *x, float *y, int cols) {
  __shared__ float slots[kThreads];
  const float4 *row = reinterpret_cast<const float4 *>(A + (size_t)blockIdx.x * cols);
  const float4 *x4 = reinterpret_cast<const float4 *>(x);
  float sum = 0.0f;
  for (int c = threadIdx.x; c < cols / 4; c += kThreads) {
    float4 a = row[c], b = x4[c];
    sum += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
  }
  sum = blockSum<kThreads>(slots, sum);
  if (threadIdx.x == 0) y[blockIdx.x] = sum;
}

// v5: two loads per trip. cols / 4 is a multiple of 2 * kThreads.
template <int kThreads>
__global__ void gemv_v5(const float *A, const float *x, float *y, int cols) {
  __shared__ float slots[kThreads];
  const float4 *row = reinterpret_cast<const float4 *>(A + (size_t)blockIdx.x * cols);
  const float4 *x4 = reinterpret_cast<const float4 *>(x);
  float s0 = 0.0f, s1 = 0.0f;
  for (int c = threadIdx.x; c < cols / 4; c += 2 * kThreads) {
    float4 a = row[c], b = x4[c];
    float4 d = row[c + kThreads], e = x4[c + kThreads];
    s0 += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    s1 += d.x * e.x + d.y * e.y + d.z * e.z + d.w * e.w;
  }
  float sum = blockSum<kThreads>(slots, s0 + s1);
  if (threadIdx.x == 0) y[blockIdx.x] = sum;
}

// The practical ceiling: read the whole matrix, do almost nothing with it.
__global__ void readOnly(const float4 *A, float *out, int n4) {
  int threads = gridDim.x * blockDim.x;
  float s = 0.0f;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += threads) {
    float4 a = A[i];
    s += a.x + a.y + a.z + a.w;
  }
  if (s == 12345.678f) out[0] = s;  // keeps the loads from being optimized away
}

struct Bench {
  hipEvent_t start, stop;
  const float *y;
  const std::vector<float> *expected;
  double gigabytes;

  // Warm up, then time up to 50 runs (at least 5) with events.
  template <class Launch>
  double run(const char *name, Launch launch, bool check = true) {
    launch();
    HIP_CHECK(hipDeviceSynchronize());
    std::vector<float> t;
    double total = 0.0;
    while (t.size() < 5 || (t.size() < 50 && total < 1500.0)) {
      float ms;
      HIP_CHECK(hipEventRecord(start));
      launch();
      HIP_CHECK(hipEventRecord(stop));
      HIP_CHECK(hipEventSynchronize(stop));
      HIP_CHECK(hipEventElapsedTime(&ms, start, stop));
      t.push_back(ms);
      total += ms;
    }
    HIP_CHECK(hipGetLastError());
    std::sort(t.begin(), t.end());
    double med = t[t.size() / 2];
    double worst = 0.0;
    if (check) {
      std::vector<float> h(expected->size());
      HIP_CHECK(hipMemcpy(h.data(), y, h.size() * sizeof(float), hipMemcpyDeviceToHost));
      for (size_t i = 0; i < h.size(); ++i)
        worst = std::max(worst, std::fabs((double)h[i] - (*expected)[i]) / std::fabs((*expected)[i]));
    }
    std::printf("%-30s median %8.3f ms  (min %8.3f, max %8.3f, n=%2zu)  %6.2f GB/s  %s\n",
                name, med, t.front(), t.back(), t.size(), gigabytes / med * 1e3,
                !check ? "" : worst < 1e-4 ? "ok" : "WRONG RESULT");
    return med;
  }
};

int main() {
  hipDeviceProp_t prop;
  HIP_CHECK(hipGetDeviceProperties(&prop, 0));
  const int rows = 4096, cols = 8192;
  const size_t n = (size_t)rows * cols;
  std::printf("Device: %s. A is %d x %d floats, %zu MiB\n\n", prop.name, rows, cols, n * 4 >> 20);

  std::vector<float> hA(n), hx(cols), expected(rows);
  std::mt19937 rng(1);
  std::uniform_real_distribution<float> uni(0.0f, 1.0f);
  for (float &v : hA) v = uni(rng);
  for (float &v : hx) v = uni(rng);
  for (int r = 0; r < rows; ++r) {
    double s = 0.0;
    for (int c = 0; c < cols; ++c) s += (double)hA[(size_t)r * cols + c] * hx[c];
    expected[r] = (float)s;
  }

  float *A, *x, *y;
  HIP_CHECK(hipMalloc(&A, n * sizeof(float)));
  HIP_CHECK(hipMalloc(&x, cols * sizeof(float)));
  HIP_CHECK(hipMalloc(&y, rows * sizeof(float)));
  HIP_CHECK(hipMemcpy(A, hA.data(), n * sizeof(float), hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(x, hx.data(), cols * sizeof(float), hipMemcpyHostToDevice));

  Bench b;
  HIP_CHECK(hipEventCreate(&b.start));
  HIP_CHECK(hipEventCreate(&b.stop));
  b.y = y;
  b.expected = &expected;
  b.gigabytes = n * sizeof(float) / 1e9;

  // Bring the clocks up from idle.
  for (auto t = Clock::now(); Clock::now() - t < std::chrono::seconds(2);) {
    gemv_v3<256><<<rows, 256>>>(A, x, y, cols);
    HIP_CHECK(hipDeviceSynchronize());
  }

  const int n4 = (int)(n / 4);
  b.run("ceiling: read A only", [&] { readOnly<<<96, 256>>>((const float4 *)A, y, n4); }, false);
  b.run("v0 thread per row", [&] { gemv_v0<<<rows / 256, 256>>>(A, x, y, rows, cols); });
  b.run("v1 sum in a register", [&] { gemv_v1<<<rows / 256, 256>>>(A, x, y, rows, cols); });
  b.run("v2 block per row, 256", [&] { gemv_v2<256><<<rows, 256>>>(A, x, y, cols); });
  b.run("v3 float4 loads, 256", [&] { gemv_v3<256><<<rows, 256>>>(A, x, y, cols); });
  std::printf("\n");
  b.run("v4 float4, block 32", [&] { gemv_v3<32><<<rows, 32>>>(A, x, y, cols); });
  b.run("v4 float4, block 64", [&] { gemv_v3<64><<<rows, 64>>>(A, x, y, cols); });
  b.run("v4 float4, block 128", [&] { gemv_v3<128><<<rows, 128>>>(A, x, y, cols); });
  b.run("v4 float4, block 256", [&] { gemv_v3<256><<<rows, 256>>>(A, x, y, cols); });
  b.run("v4 float4, block 512", [&] { gemv_v3<512><<<rows, 512>>>(A, x, y, cols); });
  std::printf("\n");
  b.run("v5 unrolled, block 64", [&] { gemv_v5<64><<<rows, 64>>>(A, x, y, cols); });
  b.run("v5 unrolled, block 128", [&] { gemv_v5<128><<<rows, 128>>>(A, x, y, cols); });
  b.run("v5 unrolled, block 256", [&] { gemv_v5<256><<<rows, 256>>>(A, x, y, cols); });

#ifdef WITH_BLAS
  // BLAS is column-major, so our row-major A is the transpose of a cols x rows matrix.
  hipblasHandle_t handle;
  hipblasCreate(&handle);
  const float one = 1.0f, zero = 0.0f;
  std::printf("\n");
  b.run("vendor BLAS sgemv", [&] {
    hipblasSgemv(handle, HIPBLAS_OP_T, cols, rows, &one, A, cols, x, 1, &zero, y, 1);
  });
  hipblasDestroy(handle);
#endif

  HIP_CHECK(hipEventDestroy(b.start));
  HIP_CHECK(hipEventDestroy(b.stop));
  HIP_CHECK(hipFree(y));
  HIP_CHECK(hipFree(x));
  HIP_CHECK(hipFree(A));
  return 0;
}

// rmsnorm_demo.hip
// Companion example for: topnotchnote.com/gpu/rmsnorm.html
//
// "Add the residual, then RMSNorm", the step that sits in front of every
// attention and MLP block of a Llama-style model, on 4096 rows (tokens) of
// 4096 FP16 values (the hidden size):
//     residual = x + residual
//     out      = residual / sqrt(mean(residual^2) + eps) * weight
// The math is accumulated in FP32; inputs and outputs are FP16.
//   1. unfused : three kernels (add; sum of squares per row; scale), each
//                reading its input from memory and writing its result back
//   2. fused   : one kernel, one block per row: load x and residual, add,
//                write the new residual, reduce the sum of squares, scale and
//                write out, with the row held in registers in between.
//                Run with 64, 128, 256, 512 and 1024 threads per row.
// The fused kernel moves 4 bytes-per-element of FP16 (read x, read
// residual, write residual, write out); the unfused chain moves 6.
// Prints time and achieved bandwidth (bytes actually moved / time), checks
// against a CPU reference, and for each fused variant prints its registers
// per thread and how many threads per SM/CU can be resident at once.
//
// Compile:  hipcc -O2 -o main rmsnorm_demo.hip
// Nvidia:   hipcc also targets Nvidia (HIP_PLATFORM=nvidia), or swap the hip
//           prefix for cuda, include <cuda_fp16.h>, build with nvcc
//           (FP16 conversions need compute capability 5.3 or newer).

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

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

constexpr int ROWS = 4096, H = 4096;
constexpr float EPS = 1e-6f;

// Block-wide sum through shared memory (blockDim.x a power of two <= 1024).
__device__ float blockSum(float v, float *scratch) {
  scratch[threadIdx.x] = v;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) scratch[threadIdx.x] += scratch[threadIdx.x + s];
    __syncthreads();
  }
  float total = scratch[0];
  __syncthreads();  // scratch may be reused right after
  return total;
}

// ---- 1. unfused: three kernels ---------------------------------------
__global__ void addKernel(const __half *x, __half *res, size_t n) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i < n) res[i] = __float2half(__half2float(x[i]) + __half2float(res[i]));
}
__global__ void sumSquaresKernel(const __half *res, float *rstd) {  // one block per row
  __shared__ float scratch[256];
  const __half *r = res + (size_t)blockIdx.x * H;
  float acc = 0.0f;
  for (int c = threadIdx.x; c < H; c += blockDim.x) {
    float v = __half2float(r[c]);
    acc += v * v;
  }
  float total = blockSum(acc, scratch);
  if (threadIdx.x == 0) rstd[blockIdx.x] = rsqrtf(total / H + EPS);
}
__global__ void scaleKernel(const __half *res, const float *rstd, const __half *w, __half *out) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i < (size_t)ROWS * H) {
    int row = i / H, c = i % H;
    out[i] = __float2half(__half2float(res[i]) * rstd[row] * __half2float(w[c]));
  }
}

// ---- 2. fused: one kernel, one block per row ---------------------------
// T threads per row; each thread owns H / T elements, strided by T so that
// neighbouring threads touch neighbouring addresses (coalesced). The row
// stays in registers between the reduction and the scaling.
template <int T>
__global__ void __launch_bounds__(T) fusedAddRmsNorm(const __half *x, __half *res,
                                                     const __half *w, __half *out) {
  constexpr int PER = H / T;
  __shared__ float scratch[T];
  size_t base = (size_t)blockIdx.x * H;
  float v[PER];
  float acc = 0.0f;
#pragma unroll
  for (int k = 0; k < PER; ++k) {
    size_t i = base + threadIdx.x + k * T;
    __half sum = __float2half(__half2float(x[i]) + __half2float(res[i]));
    res[i] = sum;                    // the new residual goes back to memory: the next layer needs it
    v[k] = __half2float(sum);        // round to FP16 first, as the stored residual is
    acc += v[k] * v[k];
  }
  float rstd = rsqrtf(blockSum(acc, scratch) / H + EPS);
#pragma unroll
  for (int k = 0; k < PER; ++k) {
    int c = threadIdx.x + k * T;
    out[base + c] = __float2half(v[k] * rstd * __half2float(w[c]));
  }
}

int main() {
  const size_t n = (size_t)ROWS * H, bytes = n * sizeof(__half);
  std::vector<__half> hx(n), hres(n), hw(H), got(n), gotRes(n);
  std::vector<float> wantOut(n);
  unsigned s = 7;
  auto rnd = [&] { s = s * 1103515245u + 12345u; return ((s >> 9) & 0xffff) / 65536.0f - 0.5f; };
  for (size_t i = 0; i < n; ++i) { hx[i] = __float2half(rnd()); hres[i] = __float2half(rnd()); }
  for (int c = 0; c < H; ++c) hw[c] = __float2half(1.0f + 0.5f * rnd());
  for (int r = 0; r < ROWS; ++r) {  // CPU reference, same rounding of the residual
    double acc = 0;
    std::vector<float> row(H);
    for (int c = 0; c < H; ++c) {
      size_t i = (size_t)r * H + c;
      row[c] = __half2float(__float2half(__half2float(hx[i]) + __half2float(hres[i])));
      acc += (double)row[c] * row[c];
    }
    float rstd = 1.0f / std::sqrt((float)(acc / H) + EPS);
    for (int c = 0; c < H; ++c) wantOut[(size_t)r * H + c] = row[c] * rstd * __half2float(hw[c]);
  }

  __half *dx, *dres, *dresInit, *dw, *dout;
  float *drstd;
  HIP_CHECK(hipMalloc(&dx, bytes));
  HIP_CHECK(hipMalloc(&dres, bytes));
  HIP_CHECK(hipMalloc(&dresInit, bytes));
  HIP_CHECK(hipMalloc(&dout, bytes));
  HIP_CHECK(hipMalloc(&dw, H * sizeof(__half)));
  HIP_CHECK(hipMalloc(&drstd, ROWS * sizeof(float)));
  HIP_CHECK(hipMemcpy(dx, hx.data(), bytes, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(dresInit, hres.data(), bytes, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(dw, hw.data(), H * sizeof(__half), hipMemcpyHostToDevice));

  hipEvent_t a, b;
  HIP_CHECK(hipEventCreate(&a));
  HIP_CHECK(hipEventCreate(&b));
  std::printf("residual add + RMSNorm, %d rows x %d FP16\n", ROWS, H);
  hipDeviceProp_t prop;
  HIP_CHECK(hipGetDeviceProperties(&prop, 0));
  auto occ = [&](const void *k, int threads) {  // registers, resident threads per SM/CU
    hipFuncAttributes fa;
    HIP_CHECK(hipFuncGetAttributes(&fa, k));
    int blocks = 0;
    HIP_CHECK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, k, threads, 0));
    std::printf("   (%d registers/thread, %d of %d threads resident per SM/CU)\n", fa.numRegs,
                blocks * threads, prop.maxThreadsPerMultiProcessor);
  };
  std::printf("%-22s %10s %12s %10s %8s\n", "version", "time (ms)", "MB moved", "GB/s", "check");

  const char *names[] = {"1. unfused (3 kernels)", "2. fused,   64 threads", "2. fused,  128 threads",
                         "2. fused,  256 threads", "2. fused,  512 threads", "2. fused, 1024 threads"};
  for (int v = 0; v < 6; ++v) {
    auto run = [&] {
      switch (v) {
        case 0:
          addKernel<<<(n + 255) / 256, 256>>>(dx, dres, n);
          sumSquaresKernel<<<ROWS, 256>>>(dres, drstd);
          scaleKernel<<<(n + 255) / 256, 256>>>(dres, drstd, dw, dout);
          break;
        case 1: fusedAddRmsNorm<64><<<ROWS, 64>>>(dx, dres, dw, dout); break;
        case 2: fusedAddRmsNorm<128><<<ROWS, 128>>>(dx, dres, dw, dout); break;
        case 3: fusedAddRmsNorm<256><<<ROWS, 256>>>(dx, dres, dw, dout); break;
        case 4: fusedAddRmsNorm<512><<<ROWS, 512>>>(dx, dres, dw, dout); break;
        case 5: fusedAddRmsNorm<1024><<<ROWS, 1024>>>(dx, dres, dw, dout); break;
      }
    };
    // Check one run from the original residual. (The residual is updated in
    // place, so timed runs keep adding x into it; that does not change the
    // amount of work.)
    HIP_CHECK(hipMemcpy(dres, dresInit, bytes, hipMemcpyDeviceToDevice));
    run();
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipMemcpy(got.data(), dout, bytes, hipMemcpyDeviceToHost));
    double maxErr = 0;
    for (size_t i = 0; i < n; ++i)
      maxErr = std::fmax(maxErr, std::fabs(__half2float(got[i]) - wantOut[i]));
    bool ok = maxErr < 2e-2;  // FP16 output: about 3 decimal digits

    const int reps = 20;
    HIP_CHECK(hipEventRecord(a));
    for (int r = 0; r < reps; ++r) run();
    HIP_CHECK(hipEventRecord(b));
    HIP_CHECK(hipEventSynchronize(b));
    float ms = 0;
    HIP_CHECK(hipEventElapsedTime(&ms, a, b));
    ms /= reps;
    double moved = (v == 0 ? 6.0 : 4.0) * bytes;
    std::printf("%-22s %10.3f %12.0f %10.1f %8s\n", names[v], ms, moved / 1e6, moved / (ms * 1e6),
                ok ? "ok" : "WRONG");
    if (v == 1) occ((const void *)fusedAddRmsNorm<64>, 64);
    if (v == 2) occ((const void *)fusedAddRmsNorm<128>, 128);
    if (v == 3) occ((const void *)fusedAddRmsNorm<256>, 256);
    if (v == 4) occ((const void *)fusedAddRmsNorm<512>, 512);
    if (v == 5) occ((const void *)fusedAddRmsNorm<1024>, 1024);
  }
  HIP_CHECK(hipFree(dx));
  HIP_CHECK(hipFree(dres));
  HIP_CHECK(hipFree(dresInit));
  HIP_CHECK(hipFree(dout));
  HIP_CHECK(hipFree(dw));
  HIP_CHECK(hipFree(drstd));
  return 0;
}

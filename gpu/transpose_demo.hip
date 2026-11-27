// transpose_demo.hip
// Companion example for: topnotchnote.com/gpu/matrix_transpose.html
//
// Transposing a 4096 x 4096 float matrix (64 MB in, 64 MB out), four ways:
//   0. copy          : not a transpose; the speed a transpose should aim for
//   1. naive         : reads rows (coalesced), writes columns (strided)
//   2. shared tile   : a 32x32 tile goes through shared memory, so both the
//                      read and the write are row-wise; columns of the tile
//                      are read from shared memory and hit one bank
//   3. padded tile   : the same, with the tile 33 floats wide so a column
//                      spreads over all the banks
// All four use 32x8 thread blocks; each thread moves 4 elements of its tile.
// The pattern follows Mark Harris, "An Efficient Matrix Transpose in CUDA
// C/C++" (NVIDIA blog, 2013). Prints time and effective bandwidth
// (bytes read + bytes written, divided by time) and checks every element.
//
// Compile:  hipcc -O2 -o main transpose_demo.hip
// Nvidia:   hipcc also targets Nvidia (HIP_PLATFORM=nvidia), or swap the hip
//           prefix for cuda in the API calls and build with nvcc.

#include <hip/hip_runtime.h>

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

constexpr int N = 4096;      // matrix is N x N, N a multiple of TILE
constexpr int TILE = 32;     // tile is TILE x TILE elements
constexpr int ROWS = 8;      // block is TILE x ROWS threads

// 0. Copy with the same block shape and indexing: the target to aim for.
__global__ void copyKernel(const float *in, float *out) {
  int x = blockIdx.x * TILE + threadIdx.x;
  int y = blockIdx.y * TILE + threadIdx.y;
  for (int j = 0; j < TILE; j += ROWS)
    out[(size_t)(y + j) * N + x] = in[(size_t)(y + j) * N + x];
}

// 1. Naive. Neighbouring threads (consecutive x) read neighbouring floats,
// but write N floats apart: every write lands in a different memory segment.
__global__ void transposeNaive(const float *in, float *out) {
  int x = blockIdx.x * TILE + threadIdx.x;
  int y = blockIdx.y * TILE + threadIdx.y;
  for (int j = 0; j < TILE; j += ROWS)
    out[(size_t)x * N + (y + j)] = in[(size_t)(y + j) * N + x];
}

// 2. Through shared memory. Read a tile by rows, then write the transposed
// tile by rows too, swapping the block indices. The swap happens in shared
// memory, where reading a column is cheap, but not free: with a 32-wide tile
// every element of a column sits in the same bank.
__global__ void transposeShared(const float *in, float *out) {
  __shared__ float tile[TILE][TILE];
  int x = blockIdx.x * TILE + threadIdx.x;
  int y = blockIdx.y * TILE + threadIdx.y;
  for (int j = 0; j < TILE; j += ROWS)
    tile[threadIdx.y + j][threadIdx.x] = in[(size_t)(y + j) * N + x];
  __syncthreads();
  x = blockIdx.y * TILE + threadIdx.x;  // swapped block indices
  y = blockIdx.x * TILE + threadIdx.y;
  for (int j = 0; j < TILE; j += ROWS)
    out[(size_t)(y + j) * N + x] = tile[threadIdx.x][threadIdx.y + j];
}

// 3. Same as 2 with one extra column. Element (r, c) now sits in bank
// (r * 33 + c) % 32, so the 32 elements of a column use 32 different banks.
__global__ void transposePadded(const float *in, float *out) {
  __shared__ float tile[TILE][TILE + 1];
  int x = blockIdx.x * TILE + threadIdx.x;
  int y = blockIdx.y * TILE + threadIdx.y;
  for (int j = 0; j < TILE; j += ROWS)
    tile[threadIdx.y + j][threadIdx.x] = in[(size_t)(y + j) * N + x];
  __syncthreads();
  x = blockIdx.y * TILE + threadIdx.x;
  y = blockIdx.x * TILE + threadIdx.y;
  for (int j = 0; j < TILE; j += ROWS)
    out[(size_t)(y + j) * N + x] = tile[threadIdx.x][threadIdx.y + j];
}

using Kernel = void (*)(const float *, float *);

static float timeKernel(Kernel k, const float *in, float *out, int reps) {
  dim3 grid(N / TILE, N / TILE), block(TILE, ROWS);
  k<<<grid, block>>>(in, out);  // warm-up
  HIP_CHECK(hipGetLastError());
  hipEvent_t a, b;
  HIP_CHECK(hipEventCreate(&a));
  HIP_CHECK(hipEventCreate(&b));
  HIP_CHECK(hipEventRecord(a));
  for (int r = 0; r < reps; ++r) k<<<grid, block>>>(in, out);
  HIP_CHECK(hipEventRecord(b));
  HIP_CHECK(hipEventSynchronize(b));
  float ms = 0;
  HIP_CHECK(hipEventElapsedTime(&ms, a, b));
  HIP_CHECK(hipEventDestroy(a));
  HIP_CHECK(hipEventDestroy(b));
  return ms / reps;
}

int main() {
  const size_t count = (size_t)N * N, bytes = count * sizeof(float);
  std::vector<float> h(count), back(count);
  for (size_t i = 0; i < count; ++i) h[i] = (float)i;  // exact in float up to 2^24, enough to tell elements apart

  float *dIn, *dOut;
  HIP_CHECK(hipMalloc(&dIn, bytes));
  HIP_CHECK(hipMalloc(&dOut, bytes));
  HIP_CHECK(hipMemcpy(dIn, h.data(), bytes, hipMemcpyHostToDevice));

  struct { const char *name; Kernel k; bool transposes; } runs[] = {
      {"0. copy (target)", copyKernel, false},
      {"1. naive", transposeNaive, true},
      {"2. shared tile", transposeShared, true},
      {"3. padded tile", transposePadded, true},
  };

  std::printf("%d x %d floats, %zu MB in + %zu MB out\n", N, N, bytes >> 20, bytes >> 20);
  std::printf("%-18s %10s %12s %8s\n", "version", "time (ms)", "GB/s", "check");
  for (auto &r : runs) {
    HIP_CHECK(hipMemset(dOut, 0, bytes));
    float ms = timeKernel(r.k, dIn, dOut, 20);
    HIP_CHECK(hipMemcpy(back.data(), dOut, bytes, hipMemcpyDeviceToHost));
    bool ok = true;
    for (size_t row = 0; row < (size_t)N && ok; ++row)
      for (size_t col = 0; col < (size_t)N; ++col) {
        float want = r.transposes ? h[col * N + row] : h[row * N + col];
        if (back[row * N + col] != want) { ok = false; break; }
      }
    std::printf("%-18s %10.3f %12.1f %8s\n", r.name, ms, 2.0 * bytes / (ms * 1e6),
                ok ? "ok" : "WRONG");
  }
  HIP_CHECK(hipFree(dIn));
  HIP_CHECK(hipFree(dOut));
  return 0;
}

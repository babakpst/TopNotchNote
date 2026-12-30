// mask_divergence.hip
// Companion example for: topnotchnote.com/attention/mask_divergence.html
//
// The causal mask lets query i see keys 0..i only. This program runs the same
// softmax-style sum over the allowed keys in six ways, checks that the five masked
// ones give the same answer, and prints how many lane-steps each one runs next to its time.
// A lane-step is one lane of a wave (warp) going through one key.
//
//   1. no mask            every lane visits every key (a different result: the
//                         cost to compare against)
//   2. mask by value      visit every key, replace masked scores by -infinity
//   3. branch per key     visit every key, skip the work if (j > i)
//   4. loop to i          stop at the last allowed key; neighbor rows share a wave
//   5. loop to i, spread  same loop, but each wave holds rows from all over the
//                         matrix, so every wave waits for a long row
//   6. tiles              skip masked tiles, mask by value only in diagonal tiles
//
// Each version runs twice: with a cheap score (a few instructions per key) and
// with a costly one (64 more multiply-adds per key), because whether a branch
// per key pays off depends on how much work it skips.
//
// Compile:  hipcc -O2 -o main mask_divergence.hip
// Nvidia:   hipcc also targets Nvidia (HIP_PLATFORM=nvidia), or swap the hip
//           prefix for cuda in the API calls and build with nvcc.

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <type_traits>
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

constexpr int kRowTile = 128;  // query rows per block, one per thread
constexpr int kKeyTile = 64;   // keys per tile, for version 6
constexpr int kHeads = 16;     // independent N x N matrices, enough to keep the GPU full

// A made-up score for query i and key j. No memory traffic, so the time follows
// the instructions issued and nothing else. Extra adds that many multiply-adds.
template <int Extra>
__device__ inline float score(int i, int j) {
  float s = static_cast<float>((i * 31 + j * 17) & 255) * (1.0f / 64.0f) - 4.0f;
  for (int k = 0; k < Extra; ++k) s = s * 0.999f + 0.001f;
  return s;
}

template <int Extra>
__global__ void noMask(float *out, int n) {
  int block = blockIdx.x % (n / kRowTile), head = blockIdx.x / (n / kRowTile);
  int i = block * kRowTile + threadIdx.x;
  float sum = 0.0f;
  for (int j = 0; j < n; ++j) sum += expf(score<Extra>(i, j));
  out[head * n + i] = sum;
}

template <int Extra>
__global__ void maskByValue(float *out, int n) {
  int block = blockIdx.x % (n / kRowTile), head = blockIdx.x / (n / kRowTile);
  int i = block * kRowTile + threadIdx.x;
  float sum = 0.0f;
  for (int j = 0; j < n; ++j) {
    float s = score<Extra>(i, j);
    if (j > i) s = -INFINITY;
    sum += expf(s);
  }
  out[head * n + i] = sum;
}

template <int Extra>
__global__ void branchPerKey(float *out, int n) {
  int block = blockIdx.x % (n / kRowTile), head = blockIdx.x / (n / kRowTile);
  int i = block * kRowTile + threadIdx.x;
  float sum = 0.0f;
  for (int j = 0; j < n; ++j) {
    if (j <= i) sum += expf(score<Extra>(i, j));
  }
  out[head * n + i] = sum;
}

template <int Extra>
__global__ void loopToRow(float *out, int n) {
  int block = blockIdx.x % (n / kRowTile), head = blockIdx.x / (n / kRowTile);
  int i = block * kRowTile + threadIdx.x;
  float sum = 0.0f;
  for (int j = 0; j <= i; ++j) sum += expf(score<Extra>(i, j));
  out[head * n + i] = sum;
}

// Same loop. Thread t of block b takes row b + t * (blocks per head), so the
// rows of a wave are 32 apart (at N = 4096) instead of 1 apart.
template <int Extra>
__global__ void loopToRowSpread(float *out, int n) {
  int blocks = n / kRowTile, head = blockIdx.x / blocks;
  int i = blockIdx.x % blocks + threadIdx.x * blocks;
  float sum = 0.0f;
  for (int j = 0; j <= i; ++j) sum += expf(score<Extra>(i, j));
  out[head * n + i] = sum;
}

template <int Extra>
__global__ void tiles(float *out, int n) {
  int block = blockIdx.x % (n / kRowTile), head = blockIdx.x / (n / kRowTile);
  int i = block * kRowTile + threadIdx.x;
  int rowEnd = (block + 1) * kRowTile;  // same for the whole block
  float sum = 0.0f;
  for (int j0 = 0; j0 < rowEnd; j0 += kKeyTile) {      // skipped tiles never start
    bool edge = j0 + kKeyTile > block * kRowTile + 1;  // same for the block
    if (edge) {
      for (int j = j0; j < j0 + kKeyTile; ++j) {
        float s = score<Extra>(i, j);
        if (j > i) s = -INFINITY;
        sum += expf(s);
      }
    } else {
      for (int j = j0; j < j0 + kKeyTile; ++j) sum += expf(score<Extra>(i, j));
    }
  }
  out[head * n + i] = sum;
}

// Lane-steps a wave of W lanes spends: W times the longest lane.
static double loopSteps(int n, int W, bool spread) {
  double steps = 0;
  int blocks = n / kRowTile;
  for (int b = 0; b < blocks; ++b) {
    for (int w = 0; w < kRowTile; w += W) {
      int last = spread ? b + (w + W - 1) * blocks : b * kRowTile + w + W - 1;
      steps += static_cast<double>(W) * (last + 1);
    }
  }
  return steps;
}

int main() {
  hipDeviceProp_t p;
  HIP_CHECK(hipGetDeviceProperties(&p, 0));
  const int n = 4096;
  const double all = static_cast<double>(n) * n;
  const double useful = 0.5 * n * (n + 1);
  const int blocks = n / kRowTile;

  double tileSteps = 0;
  int full = 0, edge = 0, skipped = 0;
  for (int b = 0; b < blocks; ++b) {
    for (int j0 = 0; j0 < n; j0 += kKeyTile) {
      if (j0 >= (b + 1) * kRowTile) ++skipped;
      else if (j0 + kKeyTile > b * kRowTile + 1) ++edge;
      else ++full;
    }
  }
  tileSteps = static_cast<double>(full + edge) * kRowTile * kKeyTile;

  std::printf("%s, %d lanes per wave, %d heads, N = %d\n", p.name, p.warpSize, kHeads, n);
  std::printf("allowed (query, key) pairs: %.0f of %.0f (%.2f%%)\n", useful, all, 100 * useful / all);
  std::printf("tiles of %d x %d: %d full, %d on the diagonal, %d skipped\n\n",
              kRowTile, kKeyTile, full, edge, skipped);
  std::printf("loop to i, lane-steps per allowed pair\n");
  for (int W : {32, 64}) {
    std::printf("  %d lanes: neighbor rows %.3f, spread rows %.3f\n", W,
                loopSteps(n, W, false) / useful, loopSteps(n, W, true) / useful);
  }

  float *d_out = nullptr;
  HIP_CHECK(hipMalloc(&d_out, kHeads * n * sizeof(float)));
  hipEvent_t start, stop;
  HIP_CHECK(hipEventCreate(&start));
  HIP_CHECK(hipEventCreate(&stop));
  const int W = p.warpSize;

  auto runAll = [&](auto extra) {
    constexpr int E = decltype(extra)::value;
    std::vector<float> ref;
    double base = 0;
    std::printf("\n%d extra multiply-adds per key\n", E);
    std::printf("%-22s %14s %9s %8s\n", "version", "steps/allowed", "median ms", "vs 1");
    auto run = [&](const char *name, double steps, bool check, auto launch) {
      std::vector<float> ms(20);
      for (int k = 0; k < 5; ++k) launch();  // warmup
      HIP_CHECK(hipDeviceSynchronize());
      for (float &m : ms) {
        HIP_CHECK(hipEventRecord(start));
        launch();
        HIP_CHECK(hipEventRecord(stop));
        HIP_CHECK(hipEventSynchronize(stop));
        HIP_CHECK(hipEventElapsedTime(&m, start, stop));
      }
      HIP_CHECK(hipGetLastError());
      std::sort(ms.begin(), ms.end());
      double med = ms[ms.size() / 2];
      if (base == 0) base = med;
      std::vector<float> h(kHeads * n);
      HIP_CHECK(hipMemcpy(h.data(), d_out, h.size() * sizeof(float), hipMemcpyDeviceToHost));
      const char *verdict = "";
      if (check) {
        if (ref.empty()) ref = h;
        double worst = 0;
        for (size_t i = 0; i < h.size(); ++i) worst = std::max(worst, std::fabs(double(h[i]) - ref[i]) / ref[i]);
        verdict = worst < 1e-5 ? "same answer" : "DIFFERENT";
      }
      std::printf("%-22s %14.3f %9.3f %7.2fx  %s\n", name, steps / useful, med, med / base, verdict);
    };
    run("1 no mask", all, false, [&] { noMask<E><<<blocks * kHeads, kRowTile>>>(d_out, n); });
    run("2 mask by value", all, true, [&] { maskByValue<E><<<blocks * kHeads, kRowTile>>>(d_out, n); });
    run("3 branch per key", loopSteps(n, W, false), true, [&] { branchPerKey<E><<<blocks * kHeads, kRowTile>>>(d_out, n); });
    run("4 loop to i", loopSteps(n, W, false), true, [&] { loopToRow<E><<<blocks * kHeads, kRowTile>>>(d_out, n); });
    run("5 loop to i, spread", loopSteps(n, W, true), true, [&] { loopToRowSpread<E><<<blocks * kHeads, kRowTile>>>(d_out, n); });
    run("6 tiles", tileSteps, true, [&] { tiles<E><<<blocks * kHeads, kRowTile>>>(d_out, n); });
  };
  runAll(std::integral_constant<int, 0>{});
  runAll(std::integral_constant<int, 64>{});

  HIP_CHECK(hipEventDestroy(start));
  HIP_CHECK(hipEventDestroy(stop));
  HIP_CHECK(hipFree(d_out));
  return 0;
}

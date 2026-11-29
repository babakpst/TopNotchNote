// cublaslt_gemm_walkthrough_hip.cpp
// Companion example for: topnotchnote.com/gpu/cublaslt_gemm_walkthrough.html
//
// hipBLASLt port of cublaslt_gemm_walkthrough.cu: one FP32 GEMM,
// D = alpha * op(A) * op(B) + beta * C, in three cases (NN column-major,
// TN column-major, NN row-major), each checked against a CPU loop.
//
// The port is a rename (cublasLt -> hipblasLt, CUBLASLT_ -> HIPBLASLT_,
// CUBLAS_ -> HIPBLAS_, CUDA_R_ -> HIP_R_, cuda* -> hip*), with two changes:
//   - errors print the numeric status code, as AMD's own samples do;
//   - hipBLASLt's documented heuristic result has no wavesCount field, so
//     it is not printed.
// NOT RUN for the page: the site's only GPU is an Nvidia card, and hipBLASLt
// runs on AMD GPUs only.
//
// Compile (ROCm):  hipcc -O2 -o main cublaslt_gemm_walkthrough_hip.cpp -lhipblaslt
// Run:             ./main

#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#define CHECK_HIP(x)                                                          \
  do {                                                                         \
    hipError_t e_ = (x);                                                      \
    if (e_ != hipSuccess) {                                                   \
      fprintf(stderr, "HIP error %s at %s:%d\n", hipGetErrorString(e_),      \
              __FILE__, __LINE__);                                             \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)

#define CHECK_LT(x)                                                            \
  do {                                                                         \
    hipblasStatus_t s_ = (x);                                                   \
    if (s_ != HIPBLAS_STATUS_SUCCESS) {                                         \
      fprintf(stderr, "hipBLASLt error %d at %s:%d\n",                     \
              (int)s_, __FILE__, __LINE__);         \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)

// Element (r, c) of a stored rows x cols matrix with leading dimension ld.
static inline size_t at(bool rowMajor, int r, int c, int ld) {
  return rowMajor ? (size_t)r * ld + c : (size_t)c * ld + r;
}

struct Case {
  const char* name;
  hipblasOperation_t opA, opB;
  bool rowMajor;
};

static bool runCase(hipblasLtHandle_t lt, void* ws, size_t wsBytes,
                    hipStream_t stream, const Case& cs, int m, int n, int k) {
  // Shapes of A and B *as stored in memory*, before op() is applied.
  const int aRows = cs.opA == HIPBLAS_OP_N ? m : k;
  const int aCols = cs.opA == HIPBLAS_OP_N ? k : m;
  const int bRows = cs.opB == HIPBLAS_OP_N ? k : n;
  const int bCols = cs.opB == HIPBLAS_OP_N ? n : k;
  // Leading dimension: the distance between columns (column-major) or rows
  // (row-major). Packed matrices, so it is the row count or column count.
  const int lda = cs.rowMajor ? aCols : aRows;
  const int ldb = cs.rowMajor ? bCols : bRows;
  const int ldc = cs.rowMajor ? n : m;

  std::mt19937 rng(42);
  std::uniform_real_distribution<float> u(-1.f, 1.f);
  std::vector<float> hA((size_t)aRows * aCols), hB((size_t)bRows * bCols),
      hC((size_t)m * n), hD((size_t)m * n);
  for (auto& x : hA) x = u(rng);
  for (auto& x : hB) x = u(rng);
  for (auto& x : hC) x = u(rng);
  const float alpha = 1.5f, beta = 0.5f;  // nonzero beta, so C is really read

  float *dA, *dB, *dC, *dD;
  CHECK_HIP(hipMalloc(&dA, hA.size() * sizeof(float)));
  CHECK_HIP(hipMalloc(&dB, hB.size() * sizeof(float)));
  CHECK_HIP(hipMalloc(&dC, hC.size() * sizeof(float)));
  CHECK_HIP(hipMalloc(&dD, hD.size() * sizeof(float)));
  CHECK_HIP(hipMemcpy(dA, hA.data(), hA.size() * sizeof(float), hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(dB, hB.data(), hB.size() * sizeof(float), hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(dC, hC.data(), hC.size() * sizeof(float), hipMemcpyHostToDevice));

  // Step 2: matmul descriptor. Compute type = how products are accumulated;
  // scale type = the type of alpha and beta.
  hipblasLtMatmulDesc_t op;
  CHECK_LT(hipblasLtMatmulDescCreate(&op, HIPBLAS_COMPUTE_32F, HIP_R_32F));
  CHECK_LT(hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_TRANSA, &cs.opA, sizeof cs.opA));
  CHECK_LT(hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_TRANSB, &cs.opB, sizeof cs.opB));

  // Step 3: four matrix layouts (type, stored rows, stored cols, ld).
  hipblasLtMatrixLayout_t aL, bL, cL, dL;
  CHECK_LT(hipblasLtMatrixLayoutCreate(&aL, HIP_R_32F, aRows, aCols, lda));
  CHECK_LT(hipblasLtMatrixLayoutCreate(&bL, HIP_R_32F, bRows, bCols, ldb));
  CHECK_LT(hipblasLtMatrixLayoutCreate(&cL, HIP_R_32F, m, n, ldc));
  CHECK_LT(hipblasLtMatrixLayoutCreate(&dL, HIP_R_32F, m, n, ldc));
  if (cs.rowMajor) {
    hipblasLtOrder_t row = HIPBLASLT_ORDER_ROW;
    for (hipblasLtMatrixLayout_t L : {aL, bL, cL, dL})
      CHECK_LT(hipblasLtMatrixLayoutSetAttribute(L, HIPBLASLT_MATRIX_LAYOUT_ORDER, &row, sizeof row));
  }

  // Step 4: preference. The workspace limit defaults to 0 (no workspace).
  hipblasLtMatmulPreference_t pref;
  CHECK_LT(hipblasLtMatmulPreferenceCreate(&pref));
  uint64_t maxWs = wsBytes;
  CHECK_LT(hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &maxWs, sizeof maxWs));

  // Step 5: heuristic query. Ask for up to 4 candidates; check how many came back
  // and the state of each.
  hipblasLtMatmulHeuristicResult_t res[4] = {};
  int returned = 0;
  CHECK_LT(hipblasLtMatmulAlgoGetHeuristic(lt, op, aL, bL, cL, dL, pref, 4, res, &returned));
  printf("%-22s A %dx%d ld %d, B %dx%d ld %d: %d candidate(s)\n", cs.name, aRows,
         aCols, lda, bRows, bCols, ldb, returned);
  if (returned == 0) {
    printf("  no kernel supports this configuration\n");
    return false;
  }
  for (int i = 0; i < returned; ++i)
    printf("  #%d state %s, workspace %zu B\n", i,
           res[i].state == HIPBLAS_STATUS_SUCCESS ? "SUCCESS" : "not usable", res[i].workspaceSize);

  // Step 6: the matmul. Out of place: C is read, D is written.
  CHECK_LT(hipblasLtMatmul(lt, op, &alpha, dA, aL, dB, bL, &beta, dC, cL, dD, dL,
                          &res[0].algo, ws, wsBytes, stream));
  CHECK_HIP(hipStreamSynchronize(stream));
  CHECK_HIP(hipMemcpy(hD.data(), dD, hD.size() * sizeof(float), hipMemcpyDeviceToHost));

  // CPU reference: D(i,j) = alpha * sum_p op(A)(i,p) * op(B)(p,j) + beta * C(i,j)
  double maxErr = 0;
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < n; ++j) {
      double s = 0;
      for (int p = 0; p < k; ++p) {
        float a = cs.opA == HIPBLAS_OP_N ? hA[at(cs.rowMajor, i, p, lda)] : hA[at(cs.rowMajor, p, i, lda)];
        float b = cs.opB == HIPBLAS_OP_N ? hB[at(cs.rowMajor, p, j, ldb)] : hB[at(cs.rowMajor, j, p, ldb)];
        s += (double)a * b;
      }
      double ref = alpha * s + beta * hC[at(cs.rowMajor, i, j, ldc)];
      maxErr = fmax(maxErr, fabs(ref - hD[at(cs.rowMajor, i, j, ldc)]));
    }
  printf("  max |GPU - CPU| = %.2e  %s\n", maxErr, maxErr < 1e-3 ? "OK" : "WRONG");

  // Step 7: cleanup, in any order once the GPU is done with them.
  CHECK_LT(hipblasLtMatmulPreferenceDestroy(pref));
  CHECK_LT(hipblasLtMatrixLayoutDestroy(aL));
  CHECK_LT(hipblasLtMatrixLayoutDestroy(bL));
  CHECK_LT(hipblasLtMatrixLayoutDestroy(cL));
  CHECK_LT(hipblasLtMatrixLayoutDestroy(dL));
  CHECK_LT(hipblasLtMatmulDescDestroy(op));
  CHECK_HIP(hipFree(dA));
  CHECK_HIP(hipFree(dB));
  CHECK_HIP(hipFree(dC));
  CHECK_HIP(hipFree(dD));
  return maxErr < 1e-3;
}

int main() {
  const int m = 384, n = 256, k = 320;  // all different, so a swapped size fails

  // Step 1: one handle, created once and reused for every matmul.
  hipblasLtHandle_t lt;
  CHECK_LT(hipblasLtCreate(&lt));
  printf("hipBLASLt, m=%d n=%d k=%d\n", m, n, k);

  hipStream_t stream;
  CHECK_HIP(hipStreamCreate(&stream));
  const size_t wsBytes = 4u << 20;  // 4 MiB
  void* ws;
  CHECK_HIP(hipMalloc(&ws, wsBytes));

  const Case cases[] = {
      {"NN column-major", HIPBLAS_OP_N, HIPBLAS_OP_N, false},
      {"TN column-major", HIPBLAS_OP_T, HIPBLAS_OP_N, false},
      {"NN row-major", HIPBLAS_OP_N, HIPBLAS_OP_N, true},
  };
  int ok = 0;
  for (const Case& cs : cases) ok += runCase(lt, ws, wsBytes, stream, cs, m, n, k);

  CHECK_HIP(hipFree(ws));
  CHECK_HIP(hipStreamDestroy(stream));
  CHECK_LT(hipblasLtDestroy(lt));
  printf("%d of 3 cases correct\n", ok);
  return ok == 3 ? 0 : 1;
}

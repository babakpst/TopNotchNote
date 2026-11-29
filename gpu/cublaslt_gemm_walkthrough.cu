// cublaslt_gemm_walkthrough.cu
// Companion example for: topnotchnote.com/gpu/cublaslt_gemm_walkthrough.html
//
// One FP32 GEMM, D = alpha * op(A) * op(B) + beta * C, done with cuBLASLt from
// start to finish: handle, matmul descriptor, four matrix layouts, preference
// and workspace, heuristic query, matmul, cleanup. Every status is checked and
// every result is compared with a plain CPU loop.
//
// Three cases, all with the same m x n x k so a wrong rows/cols shows up:
//   1. NN, column-major      (the library default)
//   2. TN, column-major      (A is stored k x m and transposed by the library)
//   3. NN, row-major         (CUBLASLT_MATRIX_LAYOUT_ORDER = CUBLASLT_ORDER_ROW)
//
// The hipBLASLt port of this file is cublaslt_gemm_walkthrough_hip.cpp.
//
// Compile:  nvcc -O2 -o main cublaslt_gemm_walkthrough.cu -lcublasLt
// Run:      ./main

#include <cublasLt.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#define CHECK_CUDA(x)                                                          \
  do {                                                                         \
    cudaError_t e_ = (x);                                                      \
    if (e_ != cudaSuccess) {                                                   \
      fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_),      \
              __FILE__, __LINE__);                                             \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)

#define CHECK_LT(x)                                                            \
  do {                                                                         \
    cublasStatus_t s_ = (x);                                                   \
    if (s_ != CUBLAS_STATUS_SUCCESS) {                                         \
      fprintf(stderr, "cuBLASLt error %s (%d) at %s:%d\n",                     \
              cublasLtGetStatusName(s_), (int)s_, __FILE__, __LINE__);         \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)

// Element (r, c) of a stored rows x cols matrix with leading dimension ld.
static inline size_t at(bool rowMajor, int r, int c, int ld) {
  return rowMajor ? (size_t)r * ld + c : (size_t)c * ld + r;
}

struct Case {
  const char* name;
  cublasOperation_t opA, opB;
  bool rowMajor;
};

static bool runCase(cublasLtHandle_t lt, void* ws, size_t wsBytes,
                    cudaStream_t stream, const Case& cs, int m, int n, int k) {
  // Shapes of A and B *as stored in memory*, before op() is applied.
  const int aRows = cs.opA == CUBLAS_OP_N ? m : k;
  const int aCols = cs.opA == CUBLAS_OP_N ? k : m;
  const int bRows = cs.opB == CUBLAS_OP_N ? k : n;
  const int bCols = cs.opB == CUBLAS_OP_N ? n : k;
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
  CHECK_CUDA(cudaMalloc(&dA, hA.size() * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&dB, hB.size() * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&dC, hC.size() * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&dD, hD.size() * sizeof(float)));
  CHECK_CUDA(cudaMemcpy(dA, hA.data(), hA.size() * sizeof(float), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dB, hB.data(), hB.size() * sizeof(float), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dC, hC.data(), hC.size() * sizeof(float), cudaMemcpyHostToDevice));

  // Step 2: matmul descriptor. Compute type = how products are accumulated;
  // scale type = the type of alpha and beta.
  cublasLtMatmulDesc_t op;
  CHECK_LT(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
  CHECK_LT(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &cs.opA, sizeof cs.opA));
  CHECK_LT(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &cs.opB, sizeof cs.opB));

  // Step 3: four matrix layouts (type, stored rows, stored cols, ld).
  cublasLtMatrixLayout_t aL, bL, cL, dL;
  CHECK_LT(cublasLtMatrixLayoutCreate(&aL, CUDA_R_32F, aRows, aCols, lda));
  CHECK_LT(cublasLtMatrixLayoutCreate(&bL, CUDA_R_32F, bRows, bCols, ldb));
  CHECK_LT(cublasLtMatrixLayoutCreate(&cL, CUDA_R_32F, m, n, ldc));
  CHECK_LT(cublasLtMatrixLayoutCreate(&dL, CUDA_R_32F, m, n, ldc));
  if (cs.rowMajor) {
    cublasLtOrder_t row = CUBLASLT_ORDER_ROW;
    for (cublasLtMatrixLayout_t L : {aL, bL, cL, dL})
      CHECK_LT(cublasLtMatrixLayoutSetAttribute(L, CUBLASLT_MATRIX_LAYOUT_ORDER, &row, sizeof row));
  }

  // Step 4: preference. The workspace limit defaults to 0 (no workspace).
  cublasLtMatmulPreference_t pref;
  CHECK_LT(cublasLtMatmulPreferenceCreate(&pref));
  uint64_t maxWs = wsBytes;
  CHECK_LT(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &maxWs, sizeof maxWs));

  // Step 5: heuristic query. Ask for up to 4 candidates; check how many came back
  // and the state of each.
  cublasLtMatmulHeuristicResult_t res[4] = {};
  int returned = 0;
  CHECK_LT(cublasLtMatmulAlgoGetHeuristic(lt, op, aL, bL, cL, dL, pref, 4, res, &returned));
  printf("%-22s A %dx%d ld %d, B %dx%d ld %d: %d candidate(s)\n", cs.name, aRows,
         aCols, lda, bRows, bCols, ldb, returned);
  if (returned == 0) {
    printf("  no kernel supports this configuration\n");
    return false;
  }
  for (int i = 0; i < returned; ++i)
    printf("  #%d state %s, workspace %zu B, waves %.2f\n", i,
           cublasLtGetStatusName(res[i].state), res[i].workspaceSize, res[i].wavesCount);

  // Step 6: the matmul. Out of place: C is read, D is written.
  CHECK_LT(cublasLtMatmul(lt, op, &alpha, dA, aL, dB, bL, &beta, dC, cL, dD, dL,
                          &res[0].algo, ws, wsBytes, stream));
  CHECK_CUDA(cudaStreamSynchronize(stream));
  CHECK_CUDA(cudaMemcpy(hD.data(), dD, hD.size() * sizeof(float), cudaMemcpyDeviceToHost));

  // CPU reference: D(i,j) = alpha * sum_p op(A)(i,p) * op(B)(p,j) + beta * C(i,j)
  double maxErr = 0;
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < n; ++j) {
      double s = 0;
      for (int p = 0; p < k; ++p) {
        float a = cs.opA == CUBLAS_OP_N ? hA[at(cs.rowMajor, i, p, lda)] : hA[at(cs.rowMajor, p, i, lda)];
        float b = cs.opB == CUBLAS_OP_N ? hB[at(cs.rowMajor, p, j, ldb)] : hB[at(cs.rowMajor, j, p, ldb)];
        s += (double)a * b;
      }
      double ref = alpha * s + beta * hC[at(cs.rowMajor, i, j, ldc)];
      maxErr = fmax(maxErr, fabs(ref - hD[at(cs.rowMajor, i, j, ldc)]));
    }
  printf("  max |GPU - CPU| = %.2e  %s\n", maxErr, maxErr < 1e-3 ? "OK" : "WRONG");

  // Step 7: cleanup, in any order once the GPU is done with them.
  CHECK_LT(cublasLtMatmulPreferenceDestroy(pref));
  CHECK_LT(cublasLtMatrixLayoutDestroy(aL));
  CHECK_LT(cublasLtMatrixLayoutDestroy(bL));
  CHECK_LT(cublasLtMatrixLayoutDestroy(cL));
  CHECK_LT(cublasLtMatrixLayoutDestroy(dL));
  CHECK_LT(cublasLtMatmulDescDestroy(op));
  CHECK_CUDA(cudaFree(dA));
  CHECK_CUDA(cudaFree(dB));
  CHECK_CUDA(cudaFree(dC));
  CHECK_CUDA(cudaFree(dD));
  return maxErr < 1e-3;
}

int main() {
  const int m = 384, n = 256, k = 320;  // all different, so a swapped size fails

  // Step 1: one handle, created once and reused for every matmul.
  cublasLtHandle_t lt;
  CHECK_LT(cublasLtCreate(&lt));
  printf("cuBLASLt version %zu, m=%d n=%d k=%d\n", cublasLtGetVersion(), m, n, k);

  cudaStream_t stream;
  CHECK_CUDA(cudaStreamCreate(&stream));
  const size_t wsBytes = 4u << 20;  // 4 MiB
  void* ws;
  CHECK_CUDA(cudaMalloc(&ws, wsBytes));

  const Case cases[] = {
      {"NN column-major", CUBLAS_OP_N, CUBLAS_OP_N, false},
      {"TN column-major", CUBLAS_OP_T, CUBLAS_OP_N, false},
      {"NN row-major", CUBLAS_OP_N, CUBLAS_OP_N, true},
  };
  int ok = 0;
  for (const Case& cs : cases) ok += runCase(lt, ws, wsBytes, stream, cs, m, n, k);

  CHECK_CUDA(cudaFree(ws));
  CHECK_CUDA(cudaStreamDestroy(stream));
  CHECK_LT(cublasLtDestroy(lt));
  printf("%d of 3 cases correct\n", ok);
  return ok == 3 ? 0 : 1;
}

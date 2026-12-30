// mask_loops.cl
// Companion example for: topnotchnote.com/attention/mask_divergence.html
//
// Three ways to apply the causal mask, small enough to read the assembly.
// Compile for the MI300X (gfx942) with a ROCm clang; no GPU needed:
//
//   clang -x cl -cl-std=CL2.0 -target amdgcn-amd-amdhsa -mcpu=gfx942 -O2 \
//         -nogpulib -Xclang -finclude-default-header -S mask_loops.cl -o -
//
// Look for v_cndmask (select), s_and_saveexec + s_cbranch_execz (branch) and
// s_andn2 exec + s_cbranch_execnz (a loop that lanes leave one by one).

#define ID __builtin_amdgcn_workitem_id_x()
static inline float score(int i, int j) { return (float)((i * 31 + j * 17) & 255) * (1.0f / 64.0f) - 4.0f; }
__kernel void by_value(__global float *out, int n) {
  int i = ID; float sum = 0.0f;
  #pragma clang loop unroll(disable)
  for (int j = 0; j < n; ++j) { float s = score(i, j); if (j > i) s = -INFINITY; sum += __builtin_elementwise_exp2(s); }
  out[i] = sum;
}
__kernel void per_key(__global float *out, int n) {
  int i = ID; float sum = 0.0f;
  #pragma clang loop unroll(disable)
  for (int j = 0; j < n; ++j) { if (j <= i) sum += __builtin_elementwise_exp2(score(i, j)); }
  out[i] = sum;
}
__kernel void to_row(__global float *out, int n) {
  int i = ID; float sum = 0.0f;
  #pragma clang loop unroll(disable)
  for (int j = 0; j <= i; ++j) sum += __builtin_elementwise_exp2(score(i, j));
  out[i] = sum;
}

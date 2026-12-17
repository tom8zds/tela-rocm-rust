// ConvRot INT8 GEMM on the gfx11 tensor cores, via rocWMMA.
//
// Same contract as convrot_gemm.hip: acc[i][j] = sum_k q[i][k] * codes[j][k], int32.
// rocWMMA handles the per-lane fragment permutations, so no register layout is guessed
// here; the emitted ISA contains v_wmma_i32_16x16x16_iu8 (verified with --save-temps).
//
// Tiling: one wave computes one 16x16 output tile; a block holds 8 waves arranged as
// 4 rows x 2 cols, so the block tile is 64x32. k must be a multiple of 16.
//
// Default DiT kernel. The corrected 64x32x64 LDS experiment lives in
// convrot_gemm_lds.hip. Its original probe stored a partial 16-row fragment
// directly past the output, fixed and tested at m=2060 and m=2112.

#include <hip/hip_runtime.h>
#include <rocwmma/rocwmma.hpp>

using namespace rocwmma;

namespace {

constexpr int TILE_M = 64;
constexpr int TILE_N = 32;
constexpr int WAVES_PER_ROW = TILE_N / 16;   // 2
constexpr int WAVES = (TILE_M / 16) * WAVES_PER_ROW;  // 8

__global__ void convrot_gemm_i8_wmma_kernel(const int8_t* __restrict__ a,
                                            const int8_t* __restrict__ b,
                                            int32_t* __restrict__ c, int m, int n, int k) {
  const int wave = threadIdx.x >> 5;
  const int frag_row = wave / WAVES_PER_ROW;
  const int frag_col = wave % WAVES_PER_ROW;

  const int row = blockIdx.y * TILE_M + frag_row * 16;
  const int col = blockIdx.x * TILE_N + frag_col * 16;
  if (row >= m || col >= n) return;

  fragment<accumulator, 16, 16, 16, int32_t> acc;
  fill_fragment(acc, 0);

  for (int k0 = 0; k0 < k; k0 += 16) {
    fragment<matrix_a, 16, 16, 16, int8_t, row_major> fa;
    fragment<matrix_b, 16, 16, 16, int8_t, col_major> fb;
    // A is [m, k] row-major; B (the codes) is [n, k], which is col-major K x N.
    load_matrix_sync(fa, a + (size_t)row * k + k0, k);
    load_matrix_sync(fb, b + (size_t)col * k + k0, k);
    mma_sync(acc, fa, fb, acc);
  }

  store_matrix_sync(c + (size_t)row * n + col, acc, n, mem_row_major);
}

}  // namespace

extern "C" int hip_convrot_gemm_i8_wmma(const void* q, const void* codes, void* acc, int m, int n,
                                        int k) {
  // The edge check skips whole fragments only. Partial loads or stores would overrun.
  if (m <= 0 || n <= 0 || k <= 0 || m % 16 || n % 16 || k % 16) return (int)hipErrorInvalidValue;
  dim3 block(WAVES * 32);
  dim3 grid((n + TILE_N - 1) / TILE_N, (m + TILE_M - 1) / TILE_M);
  convrot_gemm_i8_wmma_kernel<<<grid, block>>>((const int8_t*)q, (const int8_t*)codes,
                                               (int32_t*)acc, m, n, k);
  return (int)hipDeviceSynchronize();
}
namespace {
// One wave computes 32x64. Two A fragments and four B fragments feed eight
// products per K step. No shared memory or block barriers are needed.
__global__ void gemm_register_kernel(const int8_t* __restrict__ a, const int8_t* __restrict__ b,
                                     int32_t* __restrict__ c, int n, int k) {
  const int wave = threadIdx.x / 32;
  const int row = blockIdx.y * 64 + (wave / 2) * 32;
  const int col = blockIdx.x * 128 + (wave % 2) * 64;
  fragment<accumulator, 16, 16, 16, int32_t> sums[2][4];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
#pragma unroll
    for (int j = 0; j < 4; ++j) fill_fragment(sums[i][j], 0);
  }
  for (int t = 0; t < k; t += 16) {
    fragment<matrix_a, 16, 16, 16, int8_t, row_major> left[2];
    fragment<matrix_b, 16, 16, 16, int8_t, col_major> right[4];
#pragma unroll
    for (int i = 0; i < 2; ++i) load_matrix_sync(left[i], a + (size_t)(row + i * 16) * k + t, k);
#pragma unroll
    for (int j = 0; j < 4; ++j) load_matrix_sync(right[j], b + (size_t)(col + j * 16) * k + t, k);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
      for (int j = 0; j < 4; ++j) mma_sync(sums[i][j], left[i], right[j], sums[i][j]);
    }
  }
#pragma unroll
  for (int i = 0; i < 2; ++i) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      store_matrix_sync(c + (size_t)(row + i * 16) * n + col + j * 16, sums[i][j], n, mem_row_major);
    }
  }
}
}  // namespace

extern "C" int hip_convrot_gemm_i8_reg(const void* q, const void* codes, void* acc, int m, int n, int k) {
  if (m <= 0 || n <= 0 || k <= 0 || m % 64 || n % 128 || k % 16) return (int)hipErrorInvalidValue;
  gemm_register_kernel<<<dim3(n / 128, m / 64), 128>>>(
      (const int8_t*)q, (const int8_t*)codes, (int32_t*)acc, n, k);
  const auto err = hipGetLastError();
  return (int)(err == hipSuccess ? hipDeviceSynchronize() : err);
}

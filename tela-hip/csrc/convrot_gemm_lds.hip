// The 64x32x64 kernel from fd106fc with bounded stores on partial tiles.
// Preserve its staging and fragment math so the old probe can isolate the
// writeback change. The original row < m check only guards a tile's origin.

#include <hip/hip_runtime.h>
#include <rocwmma/rocwmma.hpp>

using namespace rocwmma;

namespace {

constexpr int TILE_M = 64;
constexpr int TILE_N = 32;
constexpr int TILE_K = 64;
constexpr int WAVES_PER_ROW = TILE_N / 16;   // 2
constexpr int WAVES = (TILE_M / 16) * WAVES_PER_ROW;  // 8
constexpr int THREADS = WAVES * 32;

__global__ void convrot_gemm_i8_lds_kernel(const int8_t* __restrict__ a,
                                            const int8_t* __restrict__ b,
                                            int32_t* __restrict__ c, int m, int n, int k) {
  // 16-byte aligned: the staging copies are int4 (128-bit) loads and stores.
  __shared__ __align__(16) int8_t sA[TILE_M * TILE_K];
  __shared__ __align__(16) int8_t sB[TILE_N * TILE_K];

  const int wave = threadIdx.x >> 5;
  const int frag_row = wave / WAVES_PER_ROW;
  const int frag_col = wave % WAVES_PER_ROW;
  const int row0 = blockIdx.y * TILE_M;
  const int col0 = blockIdx.x * TILE_N;

  const int row = row0 + frag_row * 16;
  const int col = col0 + frag_col * 16;
  // Every thread must reach the `__syncthreads()` calls below, so out-of-range waves keep
  // participating in staging and only skip their own mma/store.
  const bool active = row < m && col < n;

  fragment<accumulator, 16, 16, 16, int32_t> acc;
  fill_fragment(acc, 0);

  for (int kt = 0; kt < k; kt += TILE_K) {
    for (int idx = threadIdx.x; idx < (TILE_M * TILE_K) / 16; idx += THREADS) {
      const int r = idx / (TILE_K / 16);
      const int cchunk = idx % (TILE_K / 16);
      const int gr = row0 + r;
      const int gk = kt + cchunk * 16;
      int4 v = make_int4(0, 0, 0, 0);
      if (gr < m && gk + 16 <= k) v = *(const int4*)(a + (size_t)gr * k + gk);
      *(int4*)&sA[r * TILE_K + cchunk * 16] = v;
    }
    const int bchunks = (TILE_N * TILE_K) / 16;
    for (int idx = threadIdx.x; idx < bchunks; idx += THREADS) {
      const int r = idx / (TILE_K / 16);
      const int cchunk = idx % (TILE_K / 16);
      const int gn = col0 + r;
      const int gk = kt + cchunk * 16;
      int4 v = make_int4(0, 0, 0, 0);
      if (gn < n && gk + 16 <= k) v = *(const int4*)(b + (size_t)gn * k + gk);
      *(int4*)&sB[r * TILE_K + cchunk * 16] = v;
    }
    __syncthreads();

    if (active) {
#pragma unroll
      for (int kk = 0; kk < TILE_K; kk += 16) {
        fragment<matrix_a, 16, 16, 16, int8_t, row_major> fa;
        fragment<matrix_b, 16, 16, 16, int8_t, col_major> fb;
        load_matrix_sync(fa, &sA[(frag_row * 16) * TILE_K + kk], TILE_K);
        load_matrix_sync(fb, &sB[(frag_col * 16) * TILE_K + kk], TILE_K);
        mma_sync(acc, fa, fb, acc);
      }
    }
    __syncthreads();
  }

  // Whole blocks on aligned outputs retain the original writeback. The
  // condition is block-uniform, including for the barrier in the edge path.
  if (m - row0 >= TILE_M && n - col0 >= TILE_N && n % 16 == 0) {
    store_matrix_sync(c + (size_t)row * n + col, acc, n, mem_row_major);
  } else {
    __shared__ __align__(16) int32_t edge[TILE_M][TILE_N];
    if (active) {
      store_matrix_sync(&edge[frag_row * 16][frag_col * 16], acc, TILE_N, mem_row_major);
    }
    __syncthreads();
#pragma unroll
    for (int i = threadIdx.x; i < TILE_M * TILE_N; i += THREADS) {
      const int r = i / TILE_N, x = i % TILE_N;
      if (row0 + r < m && col0 + x < n) {
        c[(size_t)(row0 + r) * n + col0 + x] = edge[r][x];
      }
    }
  }
}

}  // namespace

extern "C" int hip_convrot_gemm_i8_lds(const void* q, const void* codes, void* acc, int m, int n,
                                        int k) {
  if (m <= 0 || n <= 0 || k <= 0 || k % 16 || k > 0x7fffffff - TILE_K) {
    return (int)hipErrorInvalidValue;
  }
  dim3 block(THREADS);
  dim3 grid(1 + (n - 1) / TILE_N, 1 + (m - 1) / TILE_M);
  convrot_gemm_i8_lds_kernel<<<grid, block>>>((const int8_t*)q, (const int8_t*)codes,
                                               (int32_t*)acc, m, n, k);
  const auto error = hipGetLastError();
  if (error != hipSuccess) return (int)error;
  return (int)hipDeviceSynchronize();
}

namespace {
// 64x64x32: exactly one 16-byte global read per thread per tile. Two banks
// in LDS let the next store run without clobbering a slower wave's input.
constexpr int Depth = 32, Side = 64, Pitch = Depth + 16;
static_assert(2 * Side * Depth == THREADS * sizeof(uint4));

__device__ __forceinline__ uint4 read_pair(const int8_t* a, const int8_t* b, int r0, int c0,
                                           int m, int n, int k, int start) {
  const int tid = threadIdx.x;
  const bool left = tid < THREADS / 2;
  const int row = (left ? r0 : c0) + (tid / 2) % Side;
  const int col = start + (tid & 1) * 16;
  if (row >= (left ? m : n) || col >= k) return uint4{};
  return *reinterpret_cast<const uint4*>((left ? a : b) + (size_t)row * k + col);
}

__global__ __launch_bounds__(THREADS) void pipeline_gemm(const int8_t* __restrict__ a,
    const int8_t* __restrict__ b, int32_t* __restrict__ c, int m, int n, int k) {
  // A and B each occupy 64 rows of a bank. Pitch=48 keeps each vector aligned
  // and spreads consecutive 16-byte operand loads across the LDS banks.
  __shared__ __align__(16) int8_t banks[2][2 * Side][Pitch];
  const int r0 = blockIdx.y * Side, c0 = blockIdx.x * Side;
  const int tid = threadIdx.x, wave = tid / 32;
  const int r = (wave / 2) * 16, col = (wave % 2) * 32;
  const int local = tid / 2, offset = (tid & 1) * 16;
  fragment<accumulator, 16, 16, 16, int32_t> acc0, acc1;
  fill_fragment(acc0, 0);
  fill_fragment(acc1, 0);
  *reinterpret_cast<uint4*>(&banks[0][local][offset]) = read_pair(a, b, r0, c0, m, n, k, 0);
  __syncthreads();
  for (int t = 0; t < k; t += Depth) {
    const int bank = (t / Depth) & 1;
    // Issue the global read before the current WMMA instructions. Its value
    // is consumed only when the next tile is committed to the opposite bank.
    const bool more = t + Depth < k;
    uint4 upcoming = {};
    if (more) upcoming = read_pair(a, b, r0, c0, m, n, k, t + Depth);
#pragma unroll
    for (int j = 0; j < Depth; j += 16) {
      fragment<matrix_a, 16, 16, 16, int8_t, row_major> lhs;
      fragment<matrix_b, 16, 16, 16, int8_t, col_major> rhs0, rhs1;
      load_matrix_sync(lhs, &banks[bank][r][j], Pitch);
      load_matrix_sync(rhs0, &banks[bank][Side + col][j], Pitch);
      load_matrix_sync(rhs1, &banks[bank][Side + col + 16][j], Pitch);
      mma_sync(acc0, lhs, rhs0, acc0);
      mma_sync(acc1, lhs, rhs1, acc1);
    }
    if (more) {
      *reinterpret_cast<uint4*>(&banks[1-bank][local][offset]) = upcoming;
      __syncthreads();
    }
  }
  if (m - r0 >= Side && n - c0 >= Side && n % 16 == 0) {
    int32_t* dst = c + (size_t)(r0 + r) * n + c0 + col;
    store_matrix_sync(dst, acc0, n, mem_row_major);
    store_matrix_sync(dst + 16, acc1, n, mem_row_major);
  } else {
    // A 2060-row probe ends on a 12-row fragment. Never issue a full
    // 16-row global store there. All waves reach the barrier below.
    __shared__ __align__(16) int32_t edge[Side][Side];
    store_matrix_sync(&edge[r][col], acc0, Side, mem_row_major);
    store_matrix_sync(&edge[r][col + 16], acc1, Side, mem_row_major);
    __syncthreads();
    for (int i = tid; i < Side * Side; i += THREADS) {
      const int y = i / Side, x = i % Side;
      if (r0 + y < m && c0 + x < n) c[(size_t)(r0 + y) * n + c0 + x] = edge[y][x];
    }
  }
}
}  // namespace

extern "C" int hip_convrot_gemm_i8_pipeline_enqueue(const void* q, const void* codes, void* acc,
                                            int m, int n, int k) {
  if (m <= 0 || n <= 0 || k <= 0 || k % 16 || k > 0x7fffffff - Depth) return (int)hipErrorInvalidValue;
  dim3 grid(1 + (n - 1) / Side, 1 + (m - 1) / Side);
  pipeline_gemm<<<grid, THREADS>>>((const int8_t*)q, (const int8_t*)codes, (int32_t*)acc, m, n, k);
  return int(hipGetLastError());
}

extern "C" int hip_convrot_gemm_i8_pipeline(const void* q, const void* codes, void* acc,
                                            int m, int n, int k) {
  const int rc = hip_convrot_gemm_i8_pipeline_enqueue(q, codes, acc, m, n, k);
  return rc ? rc : int(hipDeviceSynchronize());
}

// Image-only path for the four ConvRot projections. N is a full multiple of
// 128, K a multiple of 32. M may end on any row. Each wave computes 32x64.
// Keep all eight accumulators in registers through the two FP32 multiplies.
#include <hip/hip_bf16.h>
namespace {
using Words = int __attribute__((ext_vector_type(4)));
using Sums = int __attribute__((ext_vector_type(8)));
struct ImagePanel { Words a[128][3], b[128][3]; };

__global__ __launch_bounds__(256) void image_gemm(const Words* __restrict__ a,
    const Words* __restrict__ b, const float* __restrict__ sx, const float* __restrict__ sw,
    __hip_bfloat16* __restrict__ out, int m, int n, int stride) {
#if defined(__gfx1100__)
  __shared__ ImagePanel panels[2];
  const int t = threadIdx.x, lane = t % 16, wave = t / 32, parity = t / 16 % 2;
  const int r0 = blockIdx.y * 128, c0 = blockIdx.x * 128;
  const int row = t / 2, khalf = t % 2;
  const int fr = (wave / 2) * 32, fc = (wave % 2) * 64;
  const size_t x = size_t(r0 + row) * stride + khalf;
  const size_t w = size_t(c0 + row) * stride + khalf;
  Sums acc[2][4] = {};
  panels[0].a[row][khalf] = r0 + row < m ? a[x] : Words{};
  panels[0].b[row][khalf] = b[w];
  __syncthreads();
  for (int k = 0; k < stride; k += 2) {
    const int bank = k / 2 % 2;
    const bool more = k + 2 < stride;
    const Words next_a = more && r0 + row < m ? a[x + k + 2] : Words{};
    const Words next_b = more ? b[w + k + 2] : Words{};
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const Words left0 = panels[bank].a[fr + lane][h];
      const Words left1 = panels[bank].a[fr + lane + 16][h];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const Words right = panels[bank].b[fc + lane + 16*j][h];
        acc[0][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true,left0,true,right,acc[0][j],false);
        acc[1][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true,left1,true,right,acc[1][j],false);
      }
    }
    if (more) {
      panels[bank ^ 1].a[row][khalf] = next_a;
      panels[bank ^ 1].b[row][khalf] = next_b;
      __syncthreads();
    }
  }
#pragma unroll
  for (int i = 0; i < 2; ++i) {
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const int r = r0 + fr + 16*i + 2*u + parity;
      if (r < m) {
        const float scale = sx[r];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int col = c0 + fc + lane + 16*j;
          const float value = float(acc[i][j][u]) * scale;
          out[size_t(r) * n + col] = __float2bfloat16(value * sw[col]);
        }
      }
    }
  }
#endif
}
} // namespace

extern "C" int hip_image_gemm_bf16(const Words* a, const Words* b, const float* sx,
    const float* sw, __hip_bfloat16* out, int m, int n, int k) {
#ifndef TELA_GFX1100
  return int(hipErrorNotSupported);
#else
  if (m <= 0 || m > 65535 || n <= 0 || n % 128 || k <= 0 || k % 32 || k > 65536)
    return int(hipErrorInvalidValue);
  image_gemm<<<dim3(n / 128, (m + 127) / 128), 256>>>(a,b,sx,sw,out,m,n,k/16);
  return int(hipGetLastError());
#endif
}

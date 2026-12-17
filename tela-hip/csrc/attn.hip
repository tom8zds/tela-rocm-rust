// Unmasked self-attention over a packed row sequence, bf16 in and out.
//
// One warp per (head, row): the head's 128 dims are split 4-per-lane, scores are reduced
// inside the warp, and the softmax weights live in shared memory per warp. This mirrors what
// the block does on the host today but keeps everything on the device.

#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>

namespace {

constexpr int kHeadDim = 128;
constexpr int kWarpsPerBlock = 8;
constexpr int kThreads = kWarpsPerBlock * 32;

__device__ __forceinline__ float warp_sum(float v) {
  for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffffffffffull, v, off);
  return v;
}

}  // namespace

// q/k/v are [rows, heads*head_dim]; out is [rows, heads*head_dim].
extern "C" __global__ void attn_kernel_legacy(const __hip_bfloat16* __restrict__ q,
                                       const __hip_bfloat16* __restrict__ k,
                                       const __hip_bfloat16* __restrict__ v,
                                       __hip_bfloat16* __restrict__ out, int rows, int heads,
                                       int head_dim, float scale, int max_rows) {
  extern __shared__ float scores[];  // kWarpsPerBlock * max_rows
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  // Warp count is chosen by the launcher so the per-warp score buffer fits in shared
  // memory; the block geometry is a runtime property, not a compile-time constant.
  const int warps = (int)(blockDim.x >> 5);
  const int job = blockIdx.x * warps + warp;
  if (job >= rows * heads) return;

  const int row = job / heads;
  const int head = job % heads;
  const int inner = heads * head_dim;
  const int base = head * head_dim;

  // 4 dims per lane.
  const int d0 = lane * 4;
  float qv[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    qv[i] = __bfloat162float(q[(long long)row * inner + base + d0 + i]);
  }

  float* sc = scores + warp * max_rows;
  float maxs = -INFINITY;
  for (int j = 0; j < rows; ++j) {
    const long long off = (long long)j * inner + base + d0;
    float part = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      part = fmaf(qv[i], __bfloat162float(k[off + i]), part);
    }
    part = __shfl_sync(0xffffffffffffffffull, warp_sum(part), 0) * scale;
    if (lane == 0) sc[j] = part;
    maxs = fmaxf(maxs, part);
  }
  __syncwarp();

  __hip_bfloat16* out_row = out + (long long)row * inner + base;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  float sum = 0.f;
  for (int j = 0; j < rows; ++j) {
    const float p = __expf(sc[j] - maxs);
    sum += p;
    const long long off = (long long)j * inner + base + d0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      acc[i] = fmaf(p, __bfloat162float(v[off + i]), acc[i]);
    }
  }
  const float inv = 1.f / sum;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    out_row[d0 + i] = __float2bfloat16(acc[i] * inv);
  }
}

extern "C" int hip_attn(const void* q, const void* k, const void* v, void* out, int rows, int heads,
                        int head_dim, float scale) {
  if (rows <= 0 || heads <= 0) return -2;
  // Each warp needs `rows` floats of scores; pick the number of warps that fits in 48 KiB of
  // shared memory (a 1088x1920 image has ~2060 rows, where 8 warps would need 64 KiB).
  constexpr size_t kSmemBudget = 48 * 1024;
  int warps = (int)(kSmemBudget / ((size_t)rows * sizeof(float)));
  if (warps > kWarpsPerBlock) warps = kWarpsPerBlock;
  if (warps < 1) warps = 1;
  const int jobs = rows * heads;
  const int blocks = (jobs + warps - 1) / warps;
  const size_t smem = (size_t)warps * rows * sizeof(float);
  attn_kernel_legacy<<<blocks, warps * 32, smem>>>((const __hip_bfloat16*)q, (const __hip_bfloat16*)k,
                                          (const __hip_bfloat16*)v, (__hip_bfloat16*)out, rows,
                                          heads, head_dim, scale, rows);
  return hipGetLastError() == hipSuccess ? 0 : 1;
}




// ---- flash-style attention -------------------------------------------------------------
//
// The legacy kernel gives every (row, head) its own warp and re-reads the whole K/V row set
// for each of them: at 2060 rows that is ~120 GB of traffic per block and 248 ms per call.
// This version tiles keys through shared memory and gives each warp four query rows of one
// head, so K/V is loaded once per tile and reused by every resident query.
namespace {

constexpr int kRowsPerWarp = 8;
constexpr int kFlashWarps = 8;
constexpr int kKeyTile = 64;
constexpr int kDims = 128;

__device__ __forceinline__ float warp_sum_bcast(float v) {
  for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffffffffffull, v, off);
  return __shfl_sync(0xffffffffffffffffull, v, 0);
}

}  // namespace

extern "C" __global__ void attn_flash_kernel(const __hip_bfloat16* __restrict__ q,
                                             const __hip_bfloat16* __restrict__ k,
                                             const __hip_bfloat16* __restrict__ v,
                                             __hip_bfloat16* __restrict__ out, int rows, int heads,
                                             int head_dim, float scale, int first_query) {
  __shared__ __hip_bfloat16 ks[kKeyTile * kDims];
  __shared__ __hip_bfloat16 vs[kKeyTile * kDims];

  const int head = blockIdx.y;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row0 = first_query + (blockIdx.x * kFlashWarps + warp) * kRowsPerWarp;
  const int inner = heads * head_dim;
  const int base = head * head_dim;
  const int d0 = lane * 4;

  bool live[kRowsPerWarp];
#pragma unroll
  for (int r = 0; r < kRowsPerWarp; ++r) live[r] = row0 + r < rows;
  float qv[kRowsPerWarp][4];
  float acc[kRowsPerWarp][4];
  float mx[kRowsPerWarp];
  float sum[kRowsPerWarp];
#pragma unroll
  for (int r = 0; r < kRowsPerWarp; ++r) {
    mx[r] = -INFINITY;
    sum[r] = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      acc[r][i] = 0.f;
      qv[r][i] = live[r] ? __bfloat162float(q[(long long)(row0 + r) * inner + base + d0 + i]) : 0.f;
    }
  }

  for (int kt = 0; kt < rows; kt += kKeyTile) {
    const int keys = min(kKeyTile, rows - kt);
    // 16 bytes (8 bf16) per thread-iteration: fully coalesced.
    for (int idx = threadIdx.x; idx < keys * (kDims / 8); idx += kFlashWarps * 32) {
      const int key = idx / (kDims / 8);
      const int chunk = idx % (kDims / 8);
      const long long src = (long long)(kt + key) * inner + base + chunk * 8;
      *(uint4*)&ks[key * kDims + chunk * 8] = *(const uint4*)&k[src];
      *(uint4*)&vs[key * kDims + chunk * 8] = *(const uint4*)&v[src];
    }
    __syncthreads();

    for (int key = 0; key < keys; ++key) {
      const long long off = (long long)key * kDims + d0;
      float kv[4], vv[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        kv[i] = __bfloat162float(ks[off + i]);
        vv[i] = __bfloat162float(vs[off + i]);
      }
#pragma unroll
      for (int r = 0; r < kRowsPerWarp; ++r) {
        if (!live[r]) continue;
        float part = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) part = fmaf(qv[r][i], kv[i], part);
        const float s = warp_sum_bcast(part) * scale;
        const float new_max = fmaxf(mx[r], s);
        const float corr = __expf(mx[r] - new_max);
        const float p = __expf(s - new_max);
        sum[r] = sum[r] * corr + p;
        mx[r] = new_max;
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[r][i] = acc[r][i] * corr + p * vv[i];
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int r = 0; r < kRowsPerWarp; ++r) {
    if (!live[r]) continue;
    const float inv = 1.f / sum[r];
    __hip_bfloat16* dst = out + (long long)(row0 + r) * inner + base + d0;
#pragma unroll
    for (int i = 0; i < 4; ++i) dst[i] = __float2bfloat16(acc[r][i] * inv);
  }
}

extern "C" int hip_attn_flash(const void* q, const void* k, const void* v, void* out, int rows,
                              int heads, int head_dim, float scale) {
  if (rows <= 0 || heads <= 0) return -2;
  const int per_block = kFlashWarps * kRowsPerWarp;
  // Bound each launch on long video sequences. Split only queries, so
  // every query still sees all K/V rows in exactly the same order.
  const int queries = rows <= 4096 ? 4096 : (rows <= 16384 ? 1024 : 256);
  static_assert(256 % per_block == 0, "query chunks must align to complete blocks");
  for (int start = 0; start < rows; start += queries) {
    const int count = rows - start < queries ? rows - start : queries;
    dim3 grid((count + per_block - 1) / per_block, heads);
    attn_flash_kernel<<<grid, kFlashWarps * 32>>>((const __hip_bfloat16*)q, (const __hip_bfloat16*)k,
                                                  (const __hip_bfloat16*)v, (__hip_bfloat16*)out,
                                                  rows, heads, head_dim, scale, start);
    const hipError_t rc = hipGetLastError();
    if (rc != hipSuccess) return int(rc);
  }
  return 0;
}

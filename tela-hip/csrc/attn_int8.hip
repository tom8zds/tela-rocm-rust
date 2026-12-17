// Dense DiT self-attention for ROCm 10 / gfx1100. All external tensors are
// [token, head, 128] bf16. The caller lends us its idle ConvRot workspace.
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>

namespace {
using Bf = __hip_bfloat16;
using Bytes16 = int __attribute__((ext_vector_type(4)));
using Acc = int __attribute__((ext_vector_type(8)));
constexpr int D = 128;
constexpr int Keys = 64;
constexpr int Waves = 8;
constexpr unsigned long long Mask = 0xffffffffffffffffull;

struct Packed {
  int8_t *q, *k, *vt;
  float *qs, *ks, *mean, *vs;
};

// K minus the mean shifts every logit of a query by the same amount. V has
// one independent scale per channel, which can be applied after the last PV.
__global__ void statistics(const Bf* k, const Bf* v, Packed p, int rows, int inner) {
  __shared__ float sums[8][32], peaks[8][32];
  const int lane = threadIdx.x % 32, wave = threadIdx.x / 32;
  const int channel = blockIdx.x * 32 + lane;
  float sum = 0, peak = 0;
  for (int r = wave; r < rows; r += 8) {
    const size_t i = (size_t)r * inner + channel;
    sum += __bfloat162float(k[i]);
    peak = fmaxf(peak, fabsf(__bfloat162float(v[i])));
  }
  sums[wave][lane] = sum;
  peaks[wave][lane] = peak;
  __syncthreads();
  if (wave == 0) {
#pragma unroll
    for (int w = 1; w < 8; ++w) {
      sum += sums[w][lane];
      peak = fmaxf(peak, peaks[w][lane]);
    }
    p.mean[channel] = sum / rows;
    p.vs[channel] = fmaxf(peak, 1.e-30f) / 127.f;
  }
}

__device__ __forceinline__ int8_t quant(float x) {
  return (int8_t)rintf(fminf(127.f, fmaxf(-127.f, x)));
}

// Each lane owns four consecutive channels. Apply the same orthogonal H64
// to the two halves of Q and K. The final 1/8 lives in the row scale.
__device__ __forceinline__ void rotate_pack(float (&x)[4], int8_t* dst, float* scale, int lane) {
  const float ab = x[0] + x[1], cd = x[2] + x[3];
  const float dab = x[0] - x[1], dcd = x[2] - x[3];
  x[0] = ab + dcd;
  x[1] = ab - dcd;
  x[2] = cd + dab;
  x[3] = cd - dab;
  float peak = 1.e-30f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
#pragma unroll
    for (int step = 1; step <= 4; step *= 4) {
      const float a = x[i];
      const float b = __shfl_xor_sync(Mask, a, step);
      const float c = __shfl_xor_sync(Mask, a, step * 2);
      const float d = __shfl_xor_sync(Mask, a, step * 3);
      x[i] = (a + b) + (c - d);
    }
    peak = fmaxf(peak, fabsf(x[i]));
  }
#pragma unroll
  for (int step = 16; step; step >>= 1) peak = fmaxf(peak, __shfl_xor_sync(Mask, peak, step));
  if (lane == 0) *scale = peak / (8.f * 127.f);
  const float inv = 127.f / peak;
#pragma unroll
  for (int i = 0; i < 4; ++i) dst[lane * 4 + i] = quant(x[i] * inv);
}

// A block packs 16 rows. V is transposed once into [head, group, dim, 16]
// so each matrix operand is an aligned 16-byte load in the attention loop.
__global__ void pack(const Bf* q, const Bf* k, const Bf* v, Packed p, int rows, int padded) {
  __shared__ int8_t values[16][D + 4];
  const int lane = threadIdx.x % 32, wave = threadIdx.x / 32;
  const int head = blockIdx.y, r = blockIdx.x * 16 + wave;
  const int channel = head * D + lane * 4;
  const size_t src = (size_t)r * gridDim.y * D + channel;
  const size_t dst = (size_t)head * padded + r;
  float a[4], b[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    a[i] = r < rows ? __bfloat162float(q[src + i]) : 0.f;
    b[i] = r < rows ? __bfloat162float(k[src + i]) - p.mean[channel + i] : 0.f;
    values[wave][4 * lane + i] = r < rows ? quant(__bfloat162float(v[src + i]) / p.vs[channel + i]) : 0;
  }
  rotate_pack(a, p.q + dst * D, p.qs + dst, lane);
  rotate_pack(b, p.k + dst * D, p.ks + dst, lane);
  __syncthreads();
  const int ch = threadIdx.x % D, first = threadIdx.x / D * 4;
  const size_t base = ((size_t)head * padded + blockIdx.x * 16) * D;
  uint32_t word = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) word |= (uint32_t)(uint8_t)values[first + i][ch] << (i * 8);
  *reinterpret_cast<uint32_t*>(p.vt + base + ch * 16 + first) = word;
}

// Wave32 gfx11 gives lane l column l%16 and rows 2*i + l/16. Transposing
// both products keeps one query in the same pair of lanes for the whole scan.
template<bool Stage>
__global__ void attend(Packed p, Bf* out, int rows, int padded, float scale, int first) {
#if defined(__gfx1100__)
  __shared__ Bytes16 keys[Keys][D / 16 + 1];
  __shared__ Bytes16 vals[D][Keys / 16 + 1];
  __shared__ float scales[Stage ? Keys : 1];
  const int tid = threadIdx.x, lane = tid % 16, odd = (tid / 16) % 2;
  const int head = blockIdx.y;
  const int row = first + (blockIdx.x * Waves + tid / 32) * 16 + lane;
  const size_t h = (size_t)head * padded;
  // The first K/V barrier publishes all channel scales to the workgroup.
  __shared__ float vs[Stage ? D : 1];
  if constexpr (Stage) {
    if (tid < D) vs[tid] = p.vs[head * D + tid];
  }
  // Even an entirely inactive wave participates in both barriers per tile.
  const size_t query = h + min(row, rows - 1);
  const float factor = p.qs[query] * scale * 1.44269504089f;
  Bytes16 q[D / 16];
#pragma unroll
  for (int f = 0; f < D / 16; ++f) q[f] = reinterpret_cast<const Bytes16*>(p.q + query * D)[f];
  float output[D / 16][8] = {};
  float maximum = -INFINITY, denom = 0.f;
  for (int start = 0; start < rows; start += Keys) {
    const size_t tile = (h + start) * D;
    const auto* k = reinterpret_cast<const Bytes16*>(p.k + tile);
    const auto* vt = reinterpret_cast<const Bytes16*>(p.vt + tile);
#pragma unroll
    for (int i = tid; i < Keys * D / 16; i += Waves * 32) {
      keys[i / 8][i % 8] = k[i];
      vals[i % D][i / D] = vt[i];
    }
    // All queries in the block use the same 64 padded K scales. Load
    // them once alongside the K/V tile, using its existing barrier.
    if constexpr (Stage) {
      if (tid < Keys) scales[tid] = p.ks[h + start + tid];
    }
    __syncthreads();

    float scores[Keys / 16][8];
    float peak = -INFINITY;
#pragma unroll
    for (int t = 0; t < Keys / 16; ++t) {
      Acc dots = {};
#pragma unroll
      for (int f = 0; f < D / 16; ++f) {
        dots = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
            true, keys[t * 16 + lane][f], true, q[f], dots, false);
      }
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int r = start + t * 16 + 2 * j + odd;
        if constexpr (Stage) {
          const float score = (float)dots[j] * factor * scales[t * 16 + 2 * j + odd];
          scores[t][j] = r < rows ? score : -INFINITY;
        } else {
          scores[t][j] = r < rows ? (float)dots[j] * factor * p.ks[h + r] : -INFINITY;
        }
        peak = fmaxf(peak, scores[t][j]);
      }
    }
    peak = fmaxf(peak, __shfl_xor_sync(Mask, peak, 16));
    // Normalize each tile separately before rounding P to u8. The factor of
    // 255 cancels against the unrounded FP32 denominator at the end.
    float mass = 0.f;
    Bytes16 probs[Keys / 16];
#pragma unroll
    for (int t = 0; t < Keys / 16; ++t) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float a = 255.f * __builtin_amdgcn_exp2f(scores[t][2 * i] - peak);
        const float b = 255.f * __builtin_amdgcn_exp2f(scores[t][2 * i + 1] - peak);
        mass += a + b;
        // Each half supplies alternate bytes of the same four-key word.
        const unsigned pair = (unsigned)rintf(a) | ((unsigned)rintf(b) << 16);
        const unsigned other = __shfl_xor_sync(Mask, pair, 16);
        probs[t][i] = (int)(odd ? (pair << 8) | other : pair | (other << 8));
      }
    }
    mass += __shfl_xor_sync(Mask, mass, 16);
    const float next = fmaxf(maximum, peak);
    const float old_weight = __builtin_amdgcn_exp2f(maximum - next);
    const float weight = __builtin_amdgcn_exp2f(peak - next);
    // Keep the compiler from scheduling PV operands while the packed
    // probabilities are live. This hint emits no hardware barrier.
    if constexpr (Stage) __builtin_amdgcn_sched_barrier(0);
    denom = denom * old_weight + mass * weight;
    maximum = next;
#pragma unroll
    for (int f = 0; f < D / 16; ++f) {
      Acc pv = {};
#pragma unroll
      for (int t = 0; t < Keys / 16; ++t) {
        pv = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
            true, vals[16 * f + lane][t], false, probs[t], pv, false);
      }
#pragma unroll
      for (int j = 0; j < 8; ++j) output[f][j] = output[f][j] * old_weight + (float)pv[j] * weight;
    }
    __syncthreads();
  }
  if (row >= rows) return;
  const float inv = 1.f / denom;
#pragma unroll
  for (int f = 0; f < D / 16; ++f) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int channel = head * D + 16 * f + 2 * j + odd;
      const float s = Stage ? vs[channel - head * D] : p.vs[channel];
      out[(size_t)row * gridDim.y * D + channel] = __float2bfloat16(output[f][j] * inv * s);
    }
  }
#endif
}
}  // namespace

extern "C" int hip_attn_int8(const Bf* q, const Bf* k, const Bf* v, Bf* out, int rows,
                             int heads, float scale, void* scratch, size_t bytes, int stage, hipEvent_t prepared) {
#ifndef TELA_GFX1100
  return (int)hipErrorNotSupported;
#else
  if (rows <= 0 || rows > 0x7fffffff - 128 || heads <= 0 || heads > 65535) return -2;
  const int padded = (rows + Keys - 1) / Keys * Keys;
  const size_t n = (size_t)heads * padded, elements = n * D;
  const int inner = heads * D;
  if (bytes < 3 * elements + 2 * (n + inner) * sizeof(float)) return -2;
  auto* data = static_cast<int8_t*>(scratch);
  auto* scales = reinterpret_cast<float*>(data + 3 * elements);
  Packed p{data, data + elements, data + 2 * elements, scales, scales + n,
           scales + 2 * n, scales + 2 * n + inner};
  statistics<<<inner / 32, 256>>>(k, v, p, rows, inner);
  hipError_t err = hipGetLastError();
  if (err != hipSuccess) return (int)err;
  pack<<<dim3(padded / 16, heads), 512>>>(q, k, v, p, rows, padded);
  err = hipGetLastError();
  if (err != hipSuccess) return (int)err;
  if (prepared && (err = hipEventRecord(prepared, nullptr)) != hipSuccess) return int(err);
  // Reuse the packed keys, values and statistics across query ranges. Keep
  // the measured single-launch path for images and shorter video sequences.
  constexpr int queries = 16384;
  static_assert(queries % (Waves * 16) == 0, "query chunks must align to complete blocks");
  for (int first = 0; first < rows; ) {
    const int count = rows - first < queries ? rows - first : queries;
    dim3 grid((count + Waves * 16 - 1) / (Waves * 16), heads);
    if (stage) attend<true><<<grid, Waves * 32>>>(p, out, rows, padded, scale, first);
    else attend<false><<<grid, Waves * 32>>>(p, out, rows, padded, scale, first);
    err = hipGetLastError();
    if (err != hipSuccess) return int(err);
    first += count;
  }
  return 0;
#endif
}

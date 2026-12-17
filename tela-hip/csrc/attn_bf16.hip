// Dense, noncausal attention for 128-channel image and video heads on gfx1100.
// All Q/K/V and P fragments are BF16, both products accumulate in FP32.
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>

namespace {
using Bf = __hip_bfloat16;
using Frag = short __attribute__((ext_vector_type(16)));
using Acc = float __attribute__((ext_vector_type(8)));
constexpr int D = 128;
constexpr unsigned long long Mask = 0xffffffffffffffffull;

// Pack V once into [head, key_group, channel, 16] using the dead QKV
// projection buffer. Only the last key group may contain zero padding.
__global__ void transpose_v(const short* v, Frag* vt, int rows) {
  __shared__ __align__(16) short tile[16][D + 8];
  const int head = blockIdx.y, t = threadIdx.x;
  const int row = blockIdx.x * 16 + t / 16, ch = (t % 16) * 8;
  const size_t offset = (size_t(row) * gridDim.y + head) * D + ch;
  *reinterpret_cast<uint4*>(&tile[t / 16][ch]) =
      row < rows ? *reinterpret_cast<const uint4*>(v + offset) : uint4{};
  __syncthreads();
  if (t < D) {
    Frag f;
#pragma unroll
    for (int i = 0; i < 16; ++i) f[i] = tile[i][t];
    vt[(size_t(head) * gridDim.x + blockIdx.x) * D + t] = f;
  }
}

// Round the FP32 softmax numerator to a BF16 pair. Two lanes hold
// alternating keys of a query. Both need all 16 keys for a WMMA column.
__device__ __forceinline__ unsigned round_bf16(float x) {
  const unsigned bits = __float_as_uint(x);
  return (bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16;
}
__device__ __forceinline__ void interleave(Frag& dst, unsigned a, int j, int odd) {
  const unsigned b = __shfl_xor_sync(Mask, a, 16);
  dst[2 * j] = short(odd ? b : a);
  dst[2 * j + 1] = short(odd ? a : b);
}

#if defined(__gfx1100__)
// All 32 lanes execute the full loop, including padded queries. RDNA3 can
// exchange the two half-waves without a masked shuffle or an LDS lookup.
__device__ __forceinline__ unsigned peer_bits(unsigned v) {
  return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, false, false);
}
__device__ __forceinline__ float peer_float(float x) {
  return __uint_as_float(peer_bits(__float_as_uint(x)));
}
using Packed = unsigned __attribute__((ext_vector_type(8)));
#endif

// With two probability fragments per key group the 16-key schedule avoids
// spilling the extra fragments on gfx1100. Keep the full attention range.
template<bool compensate, int Keys, int Waves, bool stream = false, bool local = false>
__global__ __launch_bounds__(Waves * 32, 6) void attend(const Frag* q, const Frag* k, const Frag* vt, Bf* out,
                       int rows, int groups, float scale, int first) {
#if defined(__gfx1100__)
  __shared__ Frag keys[Keys][D / 16 + 1], vals[Keys / 16][D];
  const int t = threadIdx.x, lane = t % 16, odd = (t / 16) % 2, head = blockIdx.y;
  const int row = first + (blockIdx.x * Waves + t / 32) * 16 + lane;
  const size_t qi = (size_t(min(row, rows - 1)) * gridDim.y + head) * (D / 16);
  Frag query[D / 16];
#pragma unroll
  for (int f = 0; f < D / 16; ++f) query[f] = q[qi + f];
  Acc output[D / 16] = {};
  float maximum = -INFINITY, denom = 0.f;
  // Global Q, K and packed V are immutable throughout this kernel. Only
  // the shared K/V panels are exchanged between waves at the two fences.
  static_assert(!local || stream);
  static_assert(!stream || (!compensate && Keys == 32 && Waves == 8));
  Frag next_k{}, next_v{};
  const int part = t / (D / 16), channel = t % (D / 16);
  const size_t kb = (size_t(part) * gridDim.y + head) * (D / 16) + channel;
  const size_t vb = size_t(head) * groups * D + t;
  if constexpr (stream) {
    if (part < rows) next_k = k[kb];
    next_v = vt[vb];
  }
  for (int start = 0; start < rows; start += Keys) {
    static_assert(Waves * 32 == Keys * (D / 16), "one fragment per thread");
    const int key = start + t / (D / 16), f = t % (D / 16);
    if constexpr (stream) {
      keys[part][channel] = next_k;
      vals[t / D][t % D] = next_v;
    } else {
      keys[t / (D / 16)][f] = key < rows ? k[(size_t(key) * gridDim.y + head) * (D / 16) + f] : Frag{};
      vals[t / D][t % D] = vt[(size_t(head) * groups + start / 16) * D + t];
    }
    if constexpr (local) __work_group_barrier(__CLK_LOCAL_MEM_FENCE);
    else __syncthreads();
    if constexpr (stream) {
      // Prefetch in registers while this panel remains live in shared memory.
      const int next = start + Keys;
      if (next < rows) {
        next_k = next + part < rows ? k[kb + size_t(next) * gridDim.y * (D / 16)] : Frag{};
        next_v = vt[vb + size_t(next / 16) * D];
      }
    }
    Acc scores[Keys / 16] = {};
    float peak = -INFINITY;
#pragma unroll
    for (int g = 0; g < Keys / 16; ++g) {
#pragma unroll
      for (int i = 0; i < D / 16; ++i) {
        scores[g] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
            keys[g * 16 + lane][i], query[i], scores[g]);
      }
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int r = start + g * 16 + 2 * j + odd;
        scores[g][j] = r < rows ? scores[g][j] * scale : -INFINITY;
        peak = fmaxf(peak, scores[g][j]);
      }
    }
    if constexpr (stream) peak = fmaxf(peak, peer_float(peak));
    else peak = fmaxf(peak, __shfl_xor_sync(Mask, peak, 16));
    const float next = fmaxf(maximum, peak);
    const float carry = __builtin_amdgcn_exp2f(maximum - next);
    maximum = next;
    float mass = 0.f;
    Frag probs[Keys / 16], residual[Keys / 16];
    Packed pairs[Keys / 16];
#pragma unroll
    for (int g = 0; g < Keys / 16; ++g) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float p = __builtin_amdgcn_exp2f(scores[g][j] - next);
        mass += p;
        if constexpr (stream) {
          const unsigned raw = __float_as_uint(p);
          const unsigned hi = raw + 0x7fffu + ((raw >> 16) & 1u);
          // Gather bytes 2,3 (local) and 6,7 (peer) in even-key order.
          pairs[g][j] = __builtin_amdgcn_perm(peer_bits(hi), hi, odd ? 0x03020706u : 0x07060302u);
        } else {
          const unsigned hi = round_bf16(p);
          interleave(probs[g], hi, j, odd);
          if constexpr (compensate) {
            const float lo = p - __uint_as_float(hi << 16);
            interleave(residual[g], round_bf16(lo), j, odd);
          }
        }
      }
    }
    if constexpr (stream) {
#pragma unroll
      for (int g = 0; g < Keys / 16; ++g) probs[g] = __builtin_bit_cast(Frag, pairs[g]);
      denom = denom * carry + (mass + peer_float(mass));
    } else {
      denom = denom * carry + (mass + __shfl_xor_sync(Mask, mass, 16));
    }
#pragma unroll
    for (int i = 0; i < D / 16; ++i) {
      Acc acc = output[i] * carry;
#pragma unroll
      for (int g = 0; g < Keys / 16; ++g) {
        const Frag value = vals[g][i * 16 + lane];
        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(value, probs[g], acc);
        if constexpr (compensate) {
          acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(value, residual[g], acc);
        }
      }
      output[i] = acc;
    }
    if constexpr (local) __work_group_barrier(__CLK_LOCAL_MEM_FENCE);
    else __syncthreads();
  }
  if (row >= rows) return;
  const float inv = 1.f / denom;
#pragma unroll
  for (int i = 0; i < D / 16; ++i) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      out[qi * 16 + 16 * i + 2 * j + odd] = __float2bfloat16(output[i][j] * inv);
    }
  }
#endif
}
}  // namespace

// Modes 0/1 keep the original plain/compensated paths. Mode 2 uses the
// same 32-key reduction as mode 0 with register prefetch and lane exchange.
// Mode 3 narrows the fence scope of mode 2 to workgroup-local storage.
extern "C" int hip_attn_bf16_chunked(const Frag* q, const Frag* k, const short* v, Bf* out,
                             int rows, int heads, float scale, Frag* vt, size_t bytes, int mode, hipEvent_t prepared, int queries) {
#ifndef TELA_GFX1100
  return int(hipErrorNotSupported);
#else
  if (rows < 1 || rows > 65535 || heads < 1 || heads > 65535) return -2;
  if (queries != 2048 && queries != 4096) return -2;
  if (mode < 0 || mode > 3) return -2;
  const int groups = (rows + 31) / 32 * 2;
  if (bytes < size_t(heads) * groups * D * sizeof(Frag)) return -2;
  transpose_v<<<dim3(groups, heads), 256>>>(v, vt, rows);
  hipError_t rc = hipGetLastError();
  if (rc != hipSuccess) return int(rc);
  if (prepared && (rc = hipEventRecord(prepared, nullptr)) != hipSuccess) return int(rc);
  for (int first = 0; first < rows; first += queries) {
    const int count = rows - first < queries ? rows - first : queries;
    const int Waves = mode == 1 ? 4 : 8;
    dim3 grid((count + Waves * 16 - 1) / (Waves * 16), heads);
    const float scale2 = scale * 1.44269504089f;
    if (mode == 3) {
      attend<false, 32, 8, true, true><<<grid, Waves * 32>>>(q, k, vt, out, rows, groups, scale2, first);
    } else if (mode == 2) {
      attend<false, 32, 8, true><<<grid, Waves * 32>>>(q, k, vt, out, rows, groups, scale2, first);
    } else if (mode == 1) {
      attend<true, 16, 4><<<grid, Waves * 32>>>(q, k, vt, out, rows, groups, scale2, first);
    } else {
      attend<false, 32, 8><<<grid, Waves * 32>>>(q, k, vt, out, rows, groups, scale2, first);
    }
    rc = hipGetLastError();
    if (rc != hipSuccess) return int(rc);
  }
  return 0;
#endif
}

// Keep production dispatch unchanged. Tests can cross the 16,384-row
// boundary without changing the number of keys, positions or input values.
extern "C" int hip_attn_bf16(const Frag* q, const Frag* k, const short* v, Bf* out,
                             int rows, int heads, float scale, Frag* vt, size_t bytes,
                             int mode, hipEvent_t prepared) {
  return hip_attn_bf16_chunked(q, k, v, out, rows, heads, scale, vt, bytes,
                               mode, prepared, rows > 16384 ? 2048 : 4096);
}

// SeedVR2 3B standalone video super-resolution kernels (HIP SIMT, f32 accumulate).
// DiT helpers, VAE causal conv/im2col, group norm, mid attention and pixel shuffle.
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>

#include <cmath>
#include <cstdint>
#include <cstddef>

namespace {

using bf16 = __hip_bfloat16;
using u8 = unsigned char;
using i8 = int8_t;

constexpr unsigned long long kWaveMask = 0xffffffffffffffffull;

__device__ __forceinline__ float bf2f(bf16 x) { return __bfloat162float(x); }
__device__ __forceinline__ bf16 f2bf(float x) {
  uint32_t u = __float_as_uint(x);
  if ((u & 0x7fffffffu) > 0x7f800000u) {
    return __ushort_as_bfloat16((unsigned short)((u >> 16) | 0x0040u));
  }
  const uint32_t lsb = (u >> 16) & 1u;
  u += 0x7fffu + lsb;
  return __ushort_as_bfloat16((unsigned short)(u >> 16));
}
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(kWaveMask, v, off, 32);
  return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(kWaveMask, v, off, 32));
  return v;
}
__device__ __forceinline__ float block_sum256(float v, float* red) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  v = warp_sum(v);
  if (lane == 0) red[warp] = v;
  __syncthreads();
  float total = 0.0f;
  if (warp == 0) {
    float x = (lane < 8) ? red[lane] : 0.0f;
    x = warp_sum(x);
    if (lane == 0) red[0] = x;
  }
  __syncthreads();
  total = red[0];
  __syncthreads();
  return total;
}
__device__ __forceinline__ float silu_f32(float v) { return v / (1.0f + __expf(-v)); }

inline unsigned grid_for(long long n, unsigned block) {
  return (unsigned)((n + block - 1) / block);
}

struct RowMeta {
  int src_idx;
  short ft;
  short fh;
  short fw;
  short win_t;
  short win_h;
  short win_w;
  short is_txt;
  short pad;
};

// ---------------------------------------------------------------------------
// DiT ops
// ---------------------------------------------------------------------------
__global__ void stage_ada_kernel(const bf16* __restrict__ emb, const bf16* __restrict__ p0,
                                 const bf16* __restrict__ p1, const bf16* __restrict__ p2,
                                 const bf16* __restrict__ p3, const bf16* __restrict__ p4,
                                 const bf16* __restrict__ p5, float* __restrict__ mod, int dim) {
  const int d = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (d >= dim) return;
  const bf16* ps[6] = {p0, p1, p2, p3, p4, p5};
  for (int k = 0; k < 6; ++k) {
    float v = bf2f(emb[(size_t)d * 6 + k]) + bf2f(ps[k][d]);
    if (k == 1 || k == 4) v -= 1.0f;
    mod[(size_t)k * dim + d] = v;
  }
}

__global__ void stage_vid_out_ada_kernel(const bf16* __restrict__ emb, const bf16* __restrict__ out_shift,
                                         const bf16* __restrict__ out_scale, float* __restrict__ shift,
                                         float* __restrict__ scale, int dim) {
  const int d = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (d >= dim) return;
  shift[d] = bf2f(emb[(size_t)d * 6]) + bf2f(out_shift[d]);
  scale[d] = bf2f(emb[(size_t)d * 6 + 1]) + bf2f(out_scale[d]) - 1.0f;
}

__global__ void ada_norm_kernel(const bf16* __restrict__ x, const bf16* __restrict__ w,
                                const float* __restrict__ shift, const float* __restrict__ scale,
                                bf16* __restrict__ out, int cols, float eps) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  __shared__ float red[8];
  const bf16* xr = x + (size_t)row * cols;
  bf16* yr = out + (size_t)row * cols;
  float ss = 0.0f;
  for (int c = tid; c < cols; c += 256) {
    const float v = bf2f(xr[c]);
    ss = fmaf(v, v, ss);
  }
  const float inv = rsqrtf(block_sum256(ss, red) / (float)cols + eps);
  for (int c = tid; c < cols; c += 256) {
    float n = bf2f(xr[c]) * inv;
    if (w) n *= bf2f(w[c]);
    const float y = n * (1.0f + scale[c]) + shift[c];
    yr[c] = f2bf(y);
  }
}

__global__ void patchify_kernel(const float* __restrict__ x, const float* __restrict__ cond, bf16* __restrict__ out,
                                int t, int h, int w) {
  const int hp = h >> 1, wp = w >> 1;
  const long long total = (long long)t * hp * wp * 132;
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int col = (int)(idx % 132);
  const long long tok = idx / 132;
  const int pw = (int)(tok % wp);
  const long long rem = tok / wp;
  const int ph = (int)(rem % hp);
  const int tt = (int)(rem / hp);
  const int sub = col / 33;
  const int ch = col - sub * 33;
  const int dh = sub >> 1, dw = sub & 1;
  const int hh = ph * 2 + dh, ww = pw * 2 + dw;
  float v;
  if (ch < 16) {
    const size_t off = (((size_t)ch * t + tt) * h + hh) * w + ww;
    v = x[off];
  } else if (ch < 32) {
    const size_t off = (((size_t)(ch - 16) * t + tt) * h + hh) * w + ww;
    v = cond[off];
  } else {
    v = 1.0f;
  }
  out[idx] = f2bf(v);
}

__global__ void unpatchify_kernel(const bf16* __restrict__ tok_in, float* __restrict__ out, int t, int h, int w) {
  const int hp = h >> 1, wp = w >> 1;
  const long long total = (long long)16 * t * h * w;
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int ww = (int)(idx % w);
  long long rem = idx / w;
  const int hh = (int)(rem % h);
  rem /= h;
  const int tt = (int)(rem % t);
  const int ch = (int)(rem / t);
  const int ph = hh >> 1, pw = ww >> 1;
  const int dh = hh & 1, dw = ww & 1;
  const long long tok = ((long long)tt * hp + ph) * wp + pw;
  const int col = (((dh << 1) | dw) * 16) + ch;
  out[idx] = bf2f(tok_in[tok * 64 + col]);
}

// Pack QKV rows in window order with per-head RMSNorm on Q/K, RoPE, BF16 output.
// head_dim is fixed at 128; each block handles one (row, head), 128 threads.
__global__ void pack_qkv_kernel(const bf16* __restrict__ vid_qkv, const bf16* __restrict__ txt_qkv,
                                const bf16* __restrict__ nq_v, const bf16* __restrict__ nk_v,
                                const bf16* __restrict__ nq_t, const bf16* __restrict__ nk_t,
                                const float* __restrict__ freqs, const RowMeta* __restrict__ meta,
                                bf16* __restrict__ out, int heads, int freqs_per_axis, int txt_len, int rope_kind,
                                float eps) {
  const int row = blockIdx.x;
  const int head = blockIdx.y;
  const int tid = threadIdx.x;  // 0..127
  const RowMeta m = meta[row];
  const bool is_txt = m.is_txt != 0;
  const int dim = heads * 128;
  const bf16* src = is_txt ? txt_qkv : vid_qkv;
  const bf16* nq = is_txt ? nq_t : nq_v;
  const bf16* nk = is_txt ? nk_t : nk_v;
  const size_t base_off = (size_t)m.src_idx * 3 * dim + (size_t)head * 128;
  const bf16* qraw = src + base_off;
  const bf16* kraw = qraw + dim;
  const bf16* vraw = qraw + 2 * dim;
  bf16* dst = out + (size_t)row * 3 * dim + (size_t)head * 128;
  dst[2 * dim + tid] = vraw[tid];

  const int lane = tid & 31;
  const int warp = tid >> 5;
  __shared__ float redq[4], redk[4];
  const float qv = bf2f(qraw[tid]);
  const float kv = bf2f(kraw[tid]);
  float qs = warp_sum(qv * qv);
  float ks = warp_sum(kv * kv);
  if (lane == 0) {
    redq[warp] = qs;
    redk[warp] = ks;
  }
  __syncthreads();
  const float invq = rsqrtf((redq[0] + redq[1] + redq[2] + redq[3]) * (1.0f / 128.0f) + eps);
  const float invk = rsqrtf((redk[0] + redk[1] + redk[2] + redk[3]) * (1.0f / 128.0f) + eps);
  __syncthreads();

  if (tid < 64) {
    const int p = tid;
    const int rot_pairs = 3 * freqs_per_axis;
    const int d0 = 2 * p, d1 = d0 + 1;
    float q0 = bf2f(qraw[d0]) * invq * bf2f(nq[d0]);
    float q1 = bf2f(qraw[d1]) * invq * bf2f(nq[d1]);
    float k0 = bf2f(kraw[d0]) * invk * bf2f(nk[d0]);
    float k1 = bf2f(kraw[d1]) * invk * bf2f(nk[d1]);
    if (p < rot_pairs) {
      const int axis = p / freqs_per_axis;
      const int fi = p - axis * freqs_per_axis;
      float c = 1.0f, s = 0.0f;
      if (rope_kind == 0) {
        float pos;
        if (is_txt)
          pos = (float)m.ft;
        else if (axis == 0)
          pos = (float)(txt_len + (int)m.ft);
        else if (axis == 1)
          pos = (float)m.fh;
        else
          pos = (float)m.fw;
        const float ang = pos * freqs[fi];
        sincosf(ang, &s, &c);
      } else {
        if (!is_txt) {
          const int idx_a = axis == 0 ? (int)m.ft : (axis == 1 ? (int)m.fh : (int)m.fw);
          const int n_a = axis == 0 ? (int)m.win_t : (axis == 1 ? (int)m.win_h : (int)m.win_w);
          const float pos = n_a <= 1 ? -1.0f : (-1.0f + 2.0f * (float)idx_a / (float)(n_a - 1));
          const float ang = pos * freqs[fi];
          sincosf(ang, &s, &c);
        }
      }
      const float rq0 = q0 * c - q1 * s;
      const float rq1 = q0 * s + q1 * c;
      const float rk0 = k0 * c - k1 * s;
      const float rk1 = k0 * s + k1 * c;
      q0 = rq0; q1 = rq1; k0 = rk0; k1 = rk1;
    }
    dst[d0] = f2bf(q0);
    dst[d1] = f2bf(q1);
    dst[dim + d0] = f2bf(k0);
    dst[dim + d1] = f2bf(k1);
  }
}

// Full attention inside each packed window segment, head_dim=128 (one warp per row/head).
__global__ void attn_packed_hd128_kernel(const bf16* __restrict__ qkv, bf16* __restrict__ out,
                                         const int* __restrict__ row_seg, const int* __restrict__ cu_seqlens,
                                         int rows, int heads) {
  const int global_warp = (int)(blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5));
  const long long jobs = (long long)rows * heads;
  if ((long long)global_warp >= jobs) return;
  const int lane = threadIdx.x & 31;
  const int row = global_warp / heads;
  const int head = global_warp - row * heads;
  const int dim = heads * 128;
  const int seg = row_seg[row];
  const int k0 = cu_seqlens[seg];
  const int k1 = cu_seqlens[seg + 1];
  const bf16* qrow = qkv + (size_t)row * 3 * dim + (size_t)head * 128;
  float q[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) q[j] = bf2f(qrow[lane + 32 * j]);
  float m = -INFINITY, l = 0.0f;
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int k = k0; k < k1; ++k) {
    const bf16* krow = qkv + (size_t)k * 3 * dim + dim + (size_t)head * 128;
    const bf16* vrow = krow + dim;
    float dot = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) dot = fmaf(q[j], bf2f(krow[lane + 32 * j]), dot);
    dot = warp_sum(dot) * 0.08838834764831845f;
    const float new_m = fmaxf(m, dot);
    const float alpha = (m == -INFINITY) ? 0.0f : expf(m - new_m);
    const float p = expf(dot - new_m);
    l = l * alpha + p;
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[j] = fmaf(p, bf2f(vrow[lane + 32 * j]), acc[j] * alpha);
    m = new_m;
  }
  const float inv = 1.0f / l;
  bf16* orow = out + (size_t)row * dim + (size_t)head * 128;
#pragma unroll
  for (int j = 0; j < 4; ++j) orow[lane + 32 * j] = f2bf(acc[j] * inv);
}

__global__ void unpack_vid_kernel(const bf16* __restrict__ win, bf16* __restrict__ vid_out,
                                  const int* __restrict__ scatter, long long total, int dim) {
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int r = (int)(idx / dim);
  const int c = (int)(idx - (long long)r * dim);
  const int src = scatter[r];
  vid_out[idx] = win[(size_t)src * dim + c];
}

__global__ void unpack_txt_kernel(const bf16* __restrict__ win, bf16* __restrict__ txt_out,
                                  const int* __restrict__ offsets, int txt_len, int num_windows, int dim) {
  const long long total = (long long)txt_len * dim;
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int r = (int)(idx / dim);
  const int c = (int)(idx - (long long)r * dim);
  float acc = 0.0f;
  for (int w = 0; w < num_windows; ++w) {
    const int src = offsets[w] + r;
    acc += bf2f(win[(size_t)src * dim + c]);
  }
  txt_out[idx] = f2bf(acc / (float)num_windows);
}

__global__ void scale_f32_kernel(float* __restrict__ x, long long count, float s) {
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) x[i] *= s;
}

__global__ void scale_add_f32_kernel(float* __restrict__ x, const float* __restrict__ v, long long count, float dt) {
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) x[i] = fmaf(v[i], dt, x[i]);
}

__device__ __forceinline__ uint32_t philox_mulhi(uint32_t a, uint32_t b) {
  return (uint32_t)(((uint64_t)a * (uint64_t)b) >> 32);
}
__device__ __forceinline__ uint4 philox_eval(uint4 ctr, uint2 key) {
  constexpr uint32_t m0 = 0xD2511F53u, m1 = 0xCD9E8D57u;
  constexpr uint32_t w0 = 0x9E3779B9u, w1 = 0xBB67AE85u;
#pragma unroll
  for (int round = 0; round < 10; ++round) {
    const uint32_t hi0 = philox_mulhi(m0, ctr.x);
    const uint32_t lo0 = m0 * ctr.x;
    const uint32_t hi1 = philox_mulhi(m1, ctr.z);
    const uint32_t lo1 = m1 * ctr.z;
    ctr = make_uint4(hi1 ^ ctr.y ^ key.x, lo1, hi0 ^ ctr.w ^ key.y, lo0);
    if (round < 9) {
      key.x += w0;
      key.y += w1;
    }
  }
  return ctr;
}
__device__ __forceinline__ void box_muller(uint32_t x, uint32_t y, float& out0, float& out1) {
  constexpr float inv = 2.3283064e-10f;
  constexpr float inv2pi = 2.3283064e-10f * 6.2831855f;
  const float u = (float)x * inv + (inv * 0.5f);
  const float v = (float)y * inv2pi + (inv2pi * 0.5f);
  const float s = sqrtf(-2.0f * logf(u));
  float sn = 0.0f, cs = 0.0f;
  sincosf(v, &sn, &cs);
  out0 = sn * s;
  out1 = cs * s;
}

// Reference Philox normal fill (kernels/common/philox.cuh normal_philox_kernel):
// outputs are strided by gridDim*blockDim, and the device grid is capped by
// SM count * threads-per-SM blocks exactly like philox_grid_x in the native code.
__device__ __forceinline__ void philox_add_ctr(uint4& ctr, uint64_t inc) {
  const uint32_t lo = (uint32_t)inc;
  const uint32_t hi = (uint32_t)(inc >> 32);
  ctr.x += lo;
  const uint32_t c0 = (ctr.x < lo) ? 1u : 0u;
  const uint32_t prev_y = ctr.y;
  ctr.y += hi + c0;
  const uint32_t c1 = (ctr.y < prev_y || (c0 && hi == 0xffffffffu)) ? 1u : 0u;
  if (c1) {
    ctr.z += 1u;
    if (ctr.z == 0u) ctr.w += 1u;
  }
}

__global__ void fill_normal_philox_kernel(float* __restrict__ out, size_t count, uint64_t seed) {
  const size_t idx = (size_t)blockIdx.x * 256u + threadIdx.x;
  const size_t stride = (size_t)gridDim.x * 256u;
  const size_t step = stride * 4u;
  const size_t rounded = ((count - 1u) / step + 1u) * step;
  const uint2 key = make_uint2((uint32_t)seed, (uint32_t)(seed >> 32));
  uint4 ctr = make_uint4(0u, 0u, (uint32_t)idx, (uint32_t)(idx >> 32));
  uint4 cur = philox_eval(ctr, key);
  for (size_t linear = idx; linear < rounded; linear += step) {
    uint4 words = cur;
    uint4 nxt = make_uint4(0u, 0u, 0u, 0u);
    if (linear + step < rounded) {
      philox_add_ctr(ctr, 1u);
      nxt = philox_eval(ctr, key);
    }
    cur = nxt;
    float a0, a1, b0, b1;
    box_muller(words.x, words.y, a0, a1);
    box_muller(words.z, words.w, b0, b1);
    const float vals[4] = {a0, a1, b0, b1};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const size_t pos = linear + stride * (size_t)i;
      if (pos < count) out[pos] = vals[i];
    }
  }
}

// ---------------------------------------------------------------------------
// VAE ops
// ---------------------------------------------------------------------------
__global__ void rgb_u8_to_bf16_pad_kernel(const u8* __restrict__ rgb, bf16* __restrict__ out, int t_in, int h_in,
                                          int w_in, int t_pad, int h_pad, int w_pad) {
  const long long total = (long long)t_pad * h_pad * w_pad * 3;
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int c = (int)(idx % 3);
  long long rem = idx / 3;
  const int x = (int)(rem % w_pad);
  rem /= w_pad;
  const int y = (int)(rem % h_pad);
  const int f = (int)(rem / h_pad);
  float v = -1.0f;
  if (y < h_in && x < w_in) {
    const int src_f = f < t_in ? f : (t_in - 1);
    const size_t s_off = ((size_t)src_f * h_in + y) * w_in * 3 + (size_t)x * 3 + c;
    v = (float)rgb[s_off] * (2.0f / 255.0f) - 1.0f;
  }
  out[idx] = f2bf(v);
}

// im2col for causal 3D conv, K order [dt, kh, kw, ci] (matches packed GEMM weights).
__global__ void im2col_3d_kernel(const bf16* __restrict__ x, const bf16* __restrict__ cache,
                                 bf16* __restrict__ col, int row_start, int row_count, int c_len, int h_in, int w_in,
                                 int channels, int kt, int stride_t, int c_pad_t, int replicate,
                                 int stride, int pad, int h_out, int w_out) {
  const long long taps = (long long)kt * 9;
  const long long row_width = taps * channels;
  const long long total = (long long)row_count * row_width;
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int c = (int)(idx % channels);
  long long rem = idx / channels;
  const int spatial_tap = (int)(rem % 9);
  rem /= 9;
  const int dt = (int)(rem % kt);
  rem /= kt;
  const int global_row = row_start + (int)rem;
  const long long hw_out = (long long)h_out * w_out;
  const int to = (int)(global_row / hw_out);
  const int rem2 = (int)(global_row - (long long)to * hw_out);
  const int oh2 = rem2 / w_out;
  const int ow2 = rem2 - oh2 * w_out;
  const int kh = spatial_tap / 3;
  const int kw = spatial_tap - kh * 3;
  const int ih = oh2 * stride + kh - pad;
  const int iw = ow2 * stride + kw - pad;
  if (ih < 0 || ih >= h_in || iw < 0 || iw >= w_in) {
    col[idx] = f2bf(0.0f);
    return;
  }
  const int src_t = to * stride_t - c_pad_t + dt;
  const size_t in_frame = (size_t)h_in * w_in * channels;
  const bf16* fptr = nullptr;
  if (src_t >= 0)
    fptr = x + (size_t)src_t * in_frame;
  else if (c_len > 0 && src_t + c_len >= 0)
    fptr = cache + (size_t)(src_t + c_len) * in_frame;
  else if (replicate)
    fptr = x;
  col[idx] = fptr ? fptr[((size_t)ih * w_in + iw) * channels + c] : f2bf(0.0f);
}

__global__ void collapse_t1_weights_kernel(const bf16* __restrict__ w, bf16* __restrict__ out,
                                           long long out_elems, int c_out, int c_in) {
  // w layout [co][dt=3][9][ci]; out layout [co][9][ci].
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= out_elems) return;
  const int co = (int)(idx / ((long long)9 * c_in));
  const long long rem = idx - (long long)co * 9 * c_in;
  const size_t base = (size_t)co * 3 * 9 * c_in + (size_t)rem;
  const size_t step = (size_t)9 * c_in;
  const float sum = bf2f(w[base]) + bf2f(w[base + step]) + bf2f(w[base + 2 * step]);
  out[idx] = f2bf(sum);
}

__global__ void cache_update_kernel(bf16* __restrict__ dst, const bf16* __restrict__ old_cache,
                                    const bf16* __restrict__ x, int frames_in, int cache_sz, long long frame_elems,
                                    int has_prev) {
  const long long total = (long long)cache_sz * frame_elems;
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int j = (int)(idx / frame_elems);
  const long long e = idx - (long long)j * frame_elems;
  const int from_x = frames_in < cache_sz ? frames_in : cache_sz;
  const int keep_prev = cache_sz - from_x;
  const bf16* src;
  if (j < keep_prev) {
    if (has_prev) {
      src = old_cache + (size_t)(cache_sz - keep_prev + j) * frame_elems;
    } else {
      src = x;
    }
  } else {
    const int xf = frames_in - from_x + (j - keep_prev);
    src = x + (size_t)xf * frame_elems;
  }
  dst[idx] = src[e];
}

__global__ void group_norm_kernel(const bf16* __restrict__ x, const float* __restrict__ w,
                                  const float* __restrict__ b, bf16* __restrict__ out, int frames, int hw,
                                  int channels, int groups, float eps, int silu) {
  const int block = blockIdx.x;
  const int f = block / groups;
  const int g = block - f * groups;
  const int cg = channels / groups;
  const int c0 = g * cg;
  const int tid = threadIdx.x;
  __shared__ float red[8];
  const bf16* xf = x + (size_t)f * hw * channels;
  bf16* yf = out + (size_t)f * hw * channels;
  const float inv_n = 1.0f / ((float)cg * hw);
  float sum = 0.0f;
  for (int p = tid; p < hw; p += 256) {
    const bf16* xp = xf + (size_t)p * channels + c0;
    for (int ci = 0; ci < cg; ++ci) sum += bf2f(xp[ci]);
  }
  const float mean = block_sum256(sum, red) * inv_n;
  float var = 0.0f;
  for (int p = tid; p < hw; p += 256) {
    const bf16* xp = xf + (size_t)p * channels + c0;
    for (int ci = 0; ci < cg; ++ci) {
      const float d = bf2f(xp[ci]) - mean;
      var = fmaf(d, d, var);
    }
  }
  const float inv = rsqrtf(block_sum256(var, red) * inv_n + eps);
  for (int p = tid; p < hw; p += 256) {
    const bf16* xp = xf + (size_t)p * channels + c0;
    bf16* yp = yf + (size_t)p * channels + c0;
    for (int ci = 0; ci < cg; ++ci) {
      const int ch = c0 + ci;
      float v = (bf2f(xp[ci]) - mean) * inv * w[ch] + b[ch];
      if (silu) v = silu_f32(v);
      yp[ci] = f2bf(v);
    }
  }
}

// VAE mid attention: one block per (frame, query row), 256 threads (8 warps).
// Reference semantics: scale 1/sqrt(ch), probs rounded to BF16 before PV, BF16 out.
__global__ void mid_attn_kernel(const bf16* __restrict__ q, const bf16* __restrict__ k, const bf16* __restrict__ v,
                                bf16* __restrict__ out, int hw, int ch, int frame_stride) {
  const int block_id = (int)blockIdx.x;
  const int f = block_id / hw;
  const int qi = block_id - f * hw;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  __shared__ float qsh[512];
  __shared__ float red[8];
  __shared__ float part[8][512];
  const bf16* qf = q + (size_t)f * frame_stride;
  const bf16* kf = k + (size_t)f * frame_stride;
  const bf16* vf = v + (size_t)f * frame_stride;
  const bf16* qrow = qf + (size_t)qi * ch;
  for (int d = tid; d < ch; d += 256) qsh[d] = bf2f(qrow[d]);
  __syncthreads();
  const float scale = rsqrtf((float)ch);

  // Pass 1: max over keys assigned to this warp (k = warp, warp+8, ...).
  float lmax = -INFINITY;
  for (int ki = warp; ki < hw; ki += 8) {
    const bf16* krow = kf + (size_t)ki * ch;
    float dot = 0.0f;
    for (int d = lane; d < ch; d += 32) dot = fmaf(qsh[d], bf2f(krow[d]), dot);
    dot = warp_sum(dot) * scale;
    lmax = fmaxf(lmax, dot);
  }
  if (lane == 0) red[warp] = lmax;
  __syncthreads();
  float gmax = red[0];
  for (int w = 1; w < 8; ++w) gmax = fmaxf(gmax, red[w]);
  __syncthreads();

  // Pass 2: sum exp.
  float lsum = 0.0f;
  for (int ki = warp; ki < hw; ki += 8) {
    const bf16* krow = kf + (size_t)ki * ch;
    float dot = 0.0f;
    for (int d = lane; d < ch; d += 32) dot = fmaf(qsh[d], bf2f(krow[d]), dot);
    dot = warp_sum(dot) * scale;
    lsum += expf(dot - gmax);
  }
  lsum = warp_sum(lsum);
  if (lane == 0) red[warp] = lsum;
  __syncthreads();
  float gsum = 0.0f;
  for (int w = 0; w < 8; ++w) gsum += red[w];
  const float inv_sum = 1.0f / gsum;
  __syncthreads();

  // Pass 3: probs (BF16 rounded) * V accumulated per warp over up to 512 channels.
  float acc[16];
#pragma unroll
  for (int j = 0; j < 16; ++j) acc[j] = 0.0f;
  const int ch_j = (ch + 31) >> 5;
  for (int ki = warp; ki < hw; ki += 8) {
    const bf16* krow = kf + (size_t)ki * ch;
    const bf16* vrow = vf + (size_t)ki * ch;
    float dot = 0.0f;
    for (int d = lane; d < ch; d += 32) dot = fmaf(qsh[d], bf2f(krow[d]), dot);
    dot = warp_sum(dot) * scale;
    const float prob = bf2f(f2bf(expf(dot - gmax) * inv_sum));
    for (int j = 0; j < ch_j; ++j) {
      const int d = lane + 32 * j;
      if (d < ch) acc[j] = fmaf(prob, bf2f(vrow[d]), acc[j]);
    }
  }
  for (int j = 0; j < ch_j; ++j) {
    const int d = lane + 32 * j;
    if (d < ch) part[warp][d] = acc[j];
  }
  __syncthreads();
  bf16* orow = out + (size_t)(f * hw + qi) * ch;
  for (int d = tid; d < ch; d += 256) {
    float s = 0.0f;
    for (int w = 0; w < 8; ++w) s += part[w][d];
    orow[d] = f2bf(s);
  }
}

__global__ void pixel_shuffle_3d_kernel(const bf16* __restrict__ src, bf16* __restrict__ dst, int frames_out, int h,
                                        int w, int channels, int tr, int drop_head) {
  const int ho = h << 1, wo = w << 1;
  const long long total = (long long)frames_out * ho * wo * channels;
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int c = (int)(idx % channels);
  long long rem = idx / channels;
  const int ox = (int)(rem % wo);
  rem /= wo;
  const int oy = (int)(rem % ho);
  const int of = (int)(rem / ho);
  const int ih = oy >> 1, si = oy & 1;
  const int iw = ox >> 1, sj = ox & 1;
  int in_f = of, t_phase = 0;
  if (tr == 2) {
    if (drop_head) {
      if (of == 0) {
        in_f = 0;
        t_phase = 0;
      } else {
        const int shifted = of + 1;
        in_f = shifted >> 1;
        t_phase = shifted & 1;
      }
    } else {
      in_f = of >> 1;
      t_phase = of & 1;
    }
  }
  const int sub_slot = (si * 2 + sj) * tr + t_phase;
  const size_t in_pix = ((size_t)in_f * h + ih) * w + iw;
  const size_t in_ch_stride = (size_t)(4 * tr) * channels;
  const size_t s_off = in_pix * in_ch_stride + (size_t)sub_slot * channels + c;
  dst[idx] = src[s_off];
}

__global__ void split_latent_kernel(const bf16* __restrict__ enc, float* __restrict__ lat, int t_lat, int h_lat,
                                    int w_lat, float scale) {
  const long long total = (long long)16 * t_lat * h_lat * w_lat;
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int x = (int)(idx % w_lat);
  long long rem = idx / w_lat;
  const int y = (int)(rem % h_lat);
  rem /= h_lat;
  const int f = (int)(rem % t_lat);
  const int c = (int)(rem / t_lat);
  const size_t s_off = (((size_t)f * h_lat + y) * w_lat + x) * 32 + c;
  lat[idx] = bf2f(enc[s_off]) * scale;
}

__global__ void unscale_latent_kernel(const float* __restrict__ lat, bf16* __restrict__ dst, int t_lat, int h_lat,
                                      int w_lat, float inv_scale) {
  const long long total = (long long)t_lat * h_lat * w_lat * 16;
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int c = (int)(idx & 15);
  long long rem = idx >> 4;
  const int x = (int)(rem % w_lat);
  rem /= w_lat;
  const int y = (int)(rem % h_lat);
  const int f = (int)(rem / h_lat);
  const size_t s_off = (((size_t)c * t_lat + f) * h_lat + y) * w_lat + x;
  dst[idx] = f2bf(lat[s_off] * inv_scale);
}

}  // namespace

extern "C" int seedvr2_stage_ada(const void* emb, const void* p0, const void* p1, const void* p2, const void* p3,
                                 const void* p4, const void* p5, float* mod, int dim) {
  stage_ada_kernel<<<grid_for(dim, 256), 256>>>((const bf16*)emb, (const bf16*)p0, (const bf16*)p1,
                                                (const bf16*)p2, (const bf16*)p3, (const bf16*)p4,
                                                (const bf16*)p5, mod, dim);
  return (int)hipGetLastError();
}
extern "C" int seedvr2_stage_vid_out_ada(const void* emb, const void* out_shift, const void* out_scale,
                                         float* shift, float* scale, int dim) {
  stage_vid_out_ada_kernel<<<grid_for(dim, 256), 256>>>((const bf16*)emb, (const bf16*)out_shift,
                                                        (const bf16*)out_scale, shift, scale, dim);
  return (int)hipGetLastError();
}
extern "C" int seedvr2_ada_norm(const void* x, const void* w, const float* shift, const float* scale, void* out,
                                int rows, int cols, float eps) {
  if (rows <= 0 || cols <= 0) return (int)hipErrorInvalidValue;
  ada_norm_kernel<<<rows, 256>>>((const bf16*)x, (const bf16*)w, shift, scale, (bf16*)out, cols, eps);
  return (int)hipGetLastError();
}
extern "C" int seedvr2_patchify(const float* x, const float* cond, void* out, int t, int h, int w) {
  const long long total = (long long)t * (h >> 1) * (w >> 1) * 132;
  patchify_kernel<<<grid_for(total, 256), 256>>>(x, cond, (bf16*)out, t, h, w);
  return (int)hipGetLastError();
}
extern "C" int seedvr2_unpatchify(const void* tok, float* out, int t, int h, int w) {
  const long long total = (long long)16 * t * h * w;
  unpatchify_kernel<<<grid_for(total, 256), 256>>>((const bf16*)tok, out, t, h, w);
  return (int)hipGetLastError();
}
extern "C" int seedvr2_pack_qkv(const void* vid_qkv, const void* txt_qkv, const void* nq_v, const void* nk_v,
                                const void* nq_t, const void* nk_t, const float* freqs, const void* meta, void* out,
                                int total_rows, int heads, int freqs_per_axis, int txt_len, int rope_kind,
                                float eps) {
  if (total_rows <= 0 || heads <= 0) return (int)hipErrorInvalidValue;
  dim3 grid((unsigned)total_rows, (unsigned)heads);
  pack_qkv_kernel<<<grid, 128>>>((const bf16*)vid_qkv, (const bf16*)txt_qkv, (const bf16*)nq_v, (const bf16*)nk_v,
                                 (const bf16*)nq_t, (const bf16*)nk_t, freqs, (const RowMeta*)meta, (bf16*)out, heads,
                                 freqs_per_axis, txt_len, rope_kind, eps);
  return (int)hipGetLastError();
}
extern "C" int seedvr2_attn_packed(const void* qkv, void* out, const int* row_seg, const int* cu_seqlens, int rows,
                                   int heads) {
  const long long jobs = (long long)rows * heads;
  attn_packed_hd128_kernel<<<grid_for(jobs, 8), 256>>>((const bf16*)qkv, (bf16*)out, row_seg, cu_seqlens, rows,
                                                       heads);
  return (int)hipGetLastError();
}
extern "C" int seedvr2_unpack_vid(const void* win, void* vid_out, const int* scatter, int vid_rows, int dim) {
  const long long total = (long long)vid_rows * dim;
  unpack_vid_kernel<<<grid_for(total, 256), 256>>>((const bf16*)win, (bf16*)vid_out, scatter, total, dim);
  return (int)hipGetLastError();
}
extern "C" int seedvr2_unpack_txt(const void* win, void* txt_out, const int* offsets, int txt_len, int num_windows,
                                  int dim) {
  const long long total = (long long)txt_len * dim;
  unpack_txt_kernel<<<grid_for(total, 256), 256>>>((const bf16*)win, (bf16*)txt_out, offsets, txt_len, num_windows,
                                                   dim);
  return (int)hipGetLastError();
}
extern "C" int seedvr2_scale_f32(float* x, long long count, float s) {
  if (count <= 0) return 0;
  scale_f32_kernel<<<grid_for(count, 256), 256>>>(x, count, s);
  return (int)hipGetLastError();
}
extern "C" int seedvr2_scale_add_f32(float* x, const float* v, long long count, float dt) {
  if (count <= 0) return 0;
  scale_add_f32_kernel<<<grid_for(count, 256), 256>>>(x, v, count, dt);
  return (int)hipGetLastError();
}
extern "C" int seedvr2_rgb_u8_to_bf16_pad(const u8* rgb, void* out, int t_in, int h_in, int w_in, int t_pad,
                                          int h_pad, int w_pad) {
  const long long total = (long long)t_pad * h_pad * w_pad * 3;
  rgb_u8_to_bf16_pad_kernel<<<grid_for(total, 256), 256>>>(rgb, (bf16*)out, t_in, h_in, w_in, t_pad, h_pad, w_pad);
  return (int)hipGetLastError();
}
extern "C" int seedvr2_im2col_3d(const void* x, const void* cache, void* col, int row_start, int row_count,
                                 int frames_in, int c_len, int h_in, int w_in, int channels, int kt, int stride_t,
                                 int pad_t, int replicate, int stride, int pad, int h_out, int w_out) {
  (void)frames_in;
  const long long total = (long long)row_count * kt * 9 * channels;
  im2col_3d_kernel<<<grid_for(total, 256), 256>>>((const bf16*)x, (const bf16*)cache, (bf16*)col, row_start,
                                                  row_count, c_len, h_in, w_in, channels, kt, stride_t, pad_t,
                                                  replicate, stride, pad, h_out, w_out);
  return (int)hipGetLastError();
}
extern "C" int seedvr2_collapse_t1(const void* w, void* out, int c_out, int c_in) {
  const long long elems = (long long)c_out * 9 * c_in;
  collapse_t1_weights_kernel<<<grid_for(elems, 256), 256>>>((const bf16*)w, (bf16*)out, elems, c_out, c_in);
  return (int)hipGetLastError();
}
extern "C" int seedvr2_cache_update(void* dst, const void* old_cache, const void* x, int frames_in, int cache_sz,
                                    long long frame_elems, int has_prev) {
  const long long total = (long long)cache_sz * frame_elems;
  cache_update_kernel<<<grid_for(total, 256), 256>>>((bf16*)dst, (const bf16*)old_cache, (const bf16*)x, frames_in,
                                                     cache_sz, frame_elems, has_prev);
  return (int)hipGetLastError();
}
extern "C" int seedvr2_group_norm(const void* x, const float* w, const float* b, void* out, int frames, int hw,
                                  int channels, int groups, float eps, int silu) {
  const int blocks = frames * groups;
  group_norm_kernel<<<blocks, 256>>>((const bf16*)x, w, b, (bf16*)out, frames, hw, channels, groups, eps, silu);
  return (int)hipGetLastError();
}
extern "C" int seedvr2_mid_attn(const void* q, const void* k, const void* v, void* out, int frames, int hw, int ch) {
  const int blocks = frames * hw;
  mid_attn_kernel<<<blocks, 256>>>((const bf16*)q, (const bf16*)k, (const bf16*)v, (bf16*)out, hw, ch, hw * ch);
  return (int)hipGetLastError();
}
extern "C" int seedvr2_pixel_shuffle_3d(const void* src, void* dst, int frames_out, int h, int w, int channels,
                                        int tr, int drop_head) {
  const long long total = (long long)frames_out * (h << 1) * (w << 1) * channels;
  pixel_shuffle_3d_kernel<<<grid_for(total, 256), 256>>>((const bf16*)src, (bf16*)dst, frames_out, h, w, channels, tr,
                                                         drop_head);
  return (int)hipGetLastError();
}
extern "C" int seedvr2_split_latent(const void* enc, float* lat, int t_lat, int h_lat, int w_lat, float scale) {
  const long long total = (long long)16 * t_lat * h_lat * w_lat;
  split_latent_kernel<<<grid_for(total, 256), 256>>>((const bf16*)enc, lat, t_lat, h_lat, w_lat, scale);
  return (int)hipGetLastError();
}
extern "C" int seedvr2_unscale_latent(const float* lat, void* dst, int t_lat, int h_lat, int w_lat, float inv_scale) {
  const long long total = (long long)t_lat * h_lat * w_lat * 16;
  unscale_latent_kernel<<<grid_for(total, 256), 256>>>(lat, (bf16*)dst, t_lat, h_lat, w_lat, inv_scale);
  return (int)hipGetLastError();
}

extern "C" int seedvr2_fill_normal_f32(float* out, long long count, unsigned long long seed) {
  if (count <= 0) return 0;
  const uint64_t n = (uint64_t)count;
  int dev = 0;
  hipDeviceProp_t prop{};
  int sms = 1;
  int max_threads = 1024;
  if (hipGetDevice(&dev) == hipSuccess && hipGetDeviceProperties(&prop, dev) == hipSuccess) {
    if (prop.multiProcessorCount > 0) sms = prop.multiProcessorCount;
    if (prop.maxThreadsPerMultiProcessor > 0) max_threads = prop.maxThreadsPerMultiProcessor;
  }
  const uint64_t blocks_per_sm = max_threads >= 256 ? (uint64_t)(max_threads / 256) : 4u;
  const uint64_t max_grid = (uint64_t)(sms > 0 ? sms : 1) * blocks_per_sm;
  const uint64_t need_grid = (n + 255u) / 256u;
  const uint64_t grid = need_grid < max_grid ? need_grid : max_grid;
  fill_normal_philox_kernel<<<(unsigned)grid, 256>>>((float*)out, (size_t)n, (uint64_t)seed);
  return (int)hipGetLastError();
}

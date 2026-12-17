// H3 3D-Conv latent upscaler kernels (HIP port of
// reference/tela/native/src/models/h3/kernels/latent_upscaler_kernels.cu and
// the conv3d/group-norm kernels it calls).
//
// BF16 values are stored as raw unsigned short bits; FP32 accumulation and
// round-to-nearest-even BF16 conversion match the reference contract.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace {

using BF = unsigned short;

__device__ __forceinline__ float widen(BF x) {
  return __uint_as_float(static_cast<unsigned>(x) << 16);
}

__device__ __forceinline__ BF round_bf16(float x) {
  const unsigned bits = __float_as_uint(x);
  if ((bits & 0x7fffffffu) > 0x7f800000u) return BF((bits >> 16) | 0x40u);
  const unsigned hi = bits >> 16;
  const unsigned lo = bits & 0xffffu;
  return BF(hi + unsigned(lo > 0x8000u || (lo == 0x8000u && (hi & 1u))));
}

__device__ __forceinline__ float silu_fast(float v) {
  return v / (1.0f + __expf(-v));
}

constexpr int k_threads = 256;

__global__ void renorm_kernel(const float* __restrict__ src, const float* __restrict__ mean,
                              const float* __restrict__ std_dev, BF* __restrict__ dst,
                              long long total, long long thw, int c_in, int c_padded) {
  const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int c = static_cast<int>(idx % c_padded);
  if (c >= c_in) {
    dst[idx] = 0;
    return;
  }
  const long long pix = idx / c_padded;
  const float v = (src[static_cast<size_t>(c) * thw + pix] - mean[c]) / std_dev[c];
  dst[idx] = round_bf16(v);
}

__global__ void unrenorm_kernel(const BF* __restrict__ src, const float* __restrict__ mean,
                                const float* __restrict__ std_dev, float* __restrict__ dst,
                                long long total, long long thw, int c_out) {
  const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int c = static_cast<int>(idx / thw);
  const long long pix = idx - static_cast<long long>(c) * thw;
  const float y = widen(src[pix * c_out + c]);
  dst[idx] = fmaf(y, std_dev[c], mean[c]);
}

template <int Kind>
__global__ void transpose_conv3d_kernel(const void* __restrict__ src_raw, BF* __restrict__ dst,
                                        int c_out, int c_in, int c_in_padded, int kt) {
  const size_t total = static_cast<size_t>(kt) * c_out * 9 * c_in_padded;
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int ci = static_cast<int>(idx % c_in_padded);
  if (ci >= c_in) {
    dst[idx] = 0;
    return;
  }
  size_t rem = idx / c_in_padded;
  const int sp = static_cast<int>(rem % 9);
  rem /= 9;
  const int co = static_cast<int>(rem % c_out);
  const int dt = static_cast<int>(rem / c_out);
  const size_t src_idx = ((static_cast<size_t>(co) * c_in + ci) * kt + dt) * 9 + sp;
  if constexpr (Kind == 2) {
    // BF16 source: copy the bit pattern unchanged.
    dst[idx] = static_cast<const BF*>(src_raw)[src_idx];
  } else if constexpr (Kind == 1) {
    const __half* src = static_cast<const __half*>(src_raw);
    dst[idx] = round_bf16(__half2float(src[src_idx]));
  } else {
    const float* src = static_cast<const float*>(src_raw);
    dst[idx] = round_bf16(src[src_idx]);
  }
}

__global__ void gn_stats_kernel(const BF* __restrict__ x, float2* __restrict__ stats,
                                long long thw, int channels, int groups, float eps) {
  __shared__ double s_sum[k_threads];
  __shared__ double s_sq[k_threads];
  const int g = blockIdx.x;
  const int tid = threadIdx.x;
  const int c_per_g = channels / groups;
  double sum = 0.0, sq = 0.0;
  for (int c = g * c_per_g; c < (g + 1) * c_per_g; ++c) {
    for (long long p = tid; p < thw; p += blockDim.x) {
      const double v = static_cast<double>(widen(x[p * channels + c]));
      sum += v;
      sq += v * v;
    }
  }
  s_sum[tid] = sum;
  s_sq[tid] = sq;
  __syncthreads();
  for (int step = k_threads / 2; step > 0; step >>= 1) {
    if (tid < step) {
      s_sum[tid] += s_sum[tid + step];
      s_sq[tid] += s_sq[tid + step];
    }
    __syncthreads();
  }
  if (tid == 0) {
    const double n = static_cast<double>(thw) * c_per_g;
    const double mean = s_sum[0] / n;
    double var = s_sq[0] / n - mean * mean;
    if (var < 0.0) var = 0.0;
    const float rstd = static_cast<float>(1.0 / sqrt(var + static_cast<double>(eps)));
    stats[g] = make_float2(static_cast<float>(mean), rstd);
  }
}

__global__ void gn_apply_kernel(const BF* __restrict__ x, const float2* __restrict__ stats,
                                const float* __restrict__ weight, const float* __restrict__ bias,
                                BF* __restrict__ out, long long count, int channels, int groups,
                                int silu, int fast_mode) {
  const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= count) return;
  const int c = static_cast<int>(idx % channels);
  const int c_per_g = channels / groups;
  const float2 st = stats[c / c_per_g];
  const float xv = widen(x[idx]);
  float v;
  if (fast_mode) {
    const float a = st.y * weight[c];
    const float d = fmaf(-st.x, a, bias[c]);
    v = fmaf(xv, a, d);
  } else {
    v = (xv - st.x) * st.y;
    if (weight != nullptr) v *= weight[c];
    if (bias != nullptr) v += bias[c];
  }
  if (silu) v = silu_fast(v);
  out[idx] = round_bf16(v);
}

// Shared-memory tiled implicit GEMM 3D conv: out[to, oy, ox, co] =
// bias[co] (+ residual) + sum_{dt,kh,kw,ci} x * weight. Weight layout is the
// reference transposed layout [kt=3][c_out][9][c_in_pad] in BF16. K is grouped
// as (dt, sp, ci); spatial padding is 1 and temporal stride is 1.
__global__ __launch_bounds__(256) void conv3d_kernel(
    const BF* __restrict__ x, const BF* __restrict__ weight,
    const float* __restrict__ bias, const BF* __restrict__ residual,
    BF* __restrict__ out, int frames, int frames_in, int h, int w,
    int c_in_pad, int c_out, int pad_t) {
  __shared__ float xs[64][33];
  __shared__ float ws[64][33];
  __shared__ int row_info[64][3];  // to, oy, ox for each M row of the tile

  const int t = threadIdx.x;
  const int ty = t >> 4;
  const int tx = t & 15;
  const int hw = h * w;
  const int m_total = frames * hw;
  const int k_total = 27 * c_in_pad;
  const int row0 = blockIdx.y * 64;
  const int col0 = blockIdx.x * 64;

  if (t < 64) {
    const int row = row0 + t;
    if (row < m_total) {
      const int to = row / hw;
      const int pix = row - to * hw;
      const int oy = pix / w;
      const int ox = pix - oy * w;
      row_info[t][0] = to;
      row_info[t][1] = oy;
      row_info[t][2] = ox;
    } else {
      row_info[t][0] = -1;
      row_info[t][1] = 0;
      row_info[t][2] = 0;
    }
  }
  __syncthreads();

  float bias_val[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int co = col0 + 4 * tx + j;
    bias_val[j] = (bias != nullptr && co < c_out) ? bias[co] : 0.f;
  }

  float acc[4][4] = {};
  for (int k0 = 0; k0 < k_total; k0 += 32) {
    // k0 is 32-aligned and c_in_pad is a multiple of 32, so each 32-wide
    // chunk belongs to a single (dt, kh, kw) tap.
    const int tap = k0 / c_in_pad;
    const int ci_base = k0 - tap * c_in_pad;
    const int dt = tap / 9;
    const int sp = tap - dt * 9;
    const int kh = sp / 3;
    const int kw = sp - kh * 3;

    for (int idx = t; idx < 64 * 32; idx += 256) {
      const int rr = idx >> 5;
      const int kk = idx & 31;
      const int ci = ci_base + kk;
      float xv = 0.f;
      const int to = row_info[rr][0];
      if (to >= 0) {
        const int oy = row_info[rr][1];
        const int ox = row_info[rr][2];
        const int src_t = to - pad_t + dt;
        const int iy = oy + kh - 1;
        const int ix = ox + kw - 1;
        if (src_t >= 0 && src_t < frames_in && iy >= 0 && iy < h && ix >= 0 && ix < w) {
          const size_t off =
              ((static_cast<size_t>(src_t) * hw + static_cast<size_t>(iy) * w + ix) * c_in_pad) + ci;
          xv = widen(x[off]);
        }
      }
      xs[rr][kk] = xv;

      const int co = col0 + rr;
      float wv = 0.f;
      if (co < c_out) {
        const size_t woff = ((static_cast<size_t>(dt) * c_out + co) * 9 + sp) * c_in_pad + ci;
        wv = widen(weight[woff]);
      }
      ws[rr][kk] = wv;
    }
    __syncthreads();
    const int r0 = 4 * ty;
    const int c0 = 4 * tx;
#pragma unroll 8
    for (int kk = 0; kk < 32; ++kk) {
      const float wv0 = ws[c0 + 0][kk];
      const float wv1 = ws[c0 + 1][kk];
      const float wv2 = ws[c0 + 2][kk];
      const float wv3 = ws[c0 + 3][kk];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float xv = xs[r0 + i][kk];
        acc[i][0] = fmaf(xv, wv0, acc[i][0]);
        acc[i][1] = fmaf(xv, wv1, acc[i][1]);
        acc[i][2] = fmaf(xv, wv2, acc[i][2]);
        acc[i][3] = fmaf(xv, wv3, acc[i][3]);
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int row = row0 + 4 * ty + i;
    if (row >= m_total) continue;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int co = col0 + 4 * tx + j;
      if (co >= c_out) continue;
      const size_t at = static_cast<size_t>(row) * c_out + co;
      float v = acc[i][j] + bias_val[j];
      if (residual != nullptr) v += widen(residual[at]);
      out[at] = round_bf16(v);
    }
  }
}

// Dense BF16 GEMM: y[m,n] = bf16(bias[n] + sum_k x[m,k] * w[n,k]).
__global__ __launch_bounds__(256) void dense_gemm_kernel(
    const BF* __restrict__ x, const BF* __restrict__ w, const BF* __restrict__ bias,
    BF* __restrict__ y, int m, int n, int k) {
  __shared__ float xs[64][33];
  __shared__ float ws[64][33];
  const int t = threadIdx.x;
  const int ty = t >> 4;
  const int tx = t & 15;
  const int row0 = blockIdx.y * 64;
  const int col0 = blockIdx.x * 64;
  float bias_val[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int col = col0 + 4 * tx + j;
    bias_val[j] = (bias != nullptr && col < n) ? widen(bias[col]) : 0.f;
  }
  float acc[4][4] = {};
  for (int k0 = 0; k0 < k; k0 += 32) {
    for (int idx = t; idx < 64 * 32; idx += 256) {
      const int rr = idx >> 5;
      const int kk = idx & 31;
      const int col = k0 + kk;
      const int gr = row0 + rr;
      float xv = 0.f;
      if (gr < m && col < k) xv = widen(x[static_cast<size_t>(gr) * k + col]);
      xs[rr][kk] = xv;
      const int gn = col0 + rr;
      float wv = 0.f;
      if (gn < n && col < k) wv = widen(w[static_cast<size_t>(gn) * k + col]);
      ws[rr][kk] = wv;
    }
    __syncthreads();
    const int r0 = 4 * ty;
    const int c0 = 4 * tx;
#pragma unroll 8
    for (int kk = 0; kk < 32; ++kk) {
      const float wv0 = ws[c0 + 0][kk];
      const float wv1 = ws[c0 + 1][kk];
      const float wv2 = ws[c0 + 2][kk];
      const float wv3 = ws[c0 + 3][kk];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float xv = xs[r0 + i][kk];
        acc[i][0] = fmaf(xv, wv0, acc[i][0]);
        acc[i][1] = fmaf(xv, wv1, acc[i][1]);
        acc[i][2] = fmaf(xv, wv2, acc[i][2]);
        acc[i][3] = fmaf(xv, wv3, acc[i][3]);
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int row = row0 + 4 * ty + i;
    if (row >= m) continue;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int col = col0 + 4 * tx + j;
      if (col >= n) continue;
      y[static_cast<size_t>(row) * n + col] = round_bf16(acc[i][j] + bias_val[j]);
    }
  }
}

__global__ void temporal_dwconv_kernel(const BF* __restrict__ src, const float* __restrict__ weight,
                                       const float* __restrict__ bias, BF* __restrict__ dst,
                                       int frames_in, int frames_out, int t_offset, long long hw,
                                       int channels, int kt) {
  const long long frame_elems = hw * channels;
  const long long total = static_cast<long long>(frames_out) * frame_elems;
  const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int to = static_cast<int>(idx / frame_elems);
  const long long rem = idx - static_cast<long long>(to) * frame_elems;
  const int c = static_cast<int>(rem % channels);
  const int pix = static_cast<int>(rem / channels);
  const int radius = kt >> 1;
  const int tc = to + t_offset;
  float acc = (bias != nullptr) ? bias[c] : 0.f;
  for (int dt = 0; dt < kt; ++dt) {
    const int ti = tc + dt - radius;
    if (ti < 0 || ti >= frames_in) continue;
    const float v = widen(src[(static_cast<long long>(ti) * hw + pix) * channels + c]);
    acc = fmaf(v, weight[c * kt + dt], acc);
  }
  dst[idx] = round_bf16(acc);
}

__global__ void resize_bilinear_kernel(const BF* __restrict__ src, BF* __restrict__ dst,
                                       int frames, int h_in, int w_in, int h_out, int w_out,
                                       int channels, float scale_y, float scale_x) {
  const size_t out_frame = static_cast<size_t>(h_out) * w_out * channels;
  const size_t in_frame = static_cast<size_t>(h_in) * w_in * channels;
  const size_t total = static_cast<size_t>(frames) * out_frame;
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int f = static_cast<int>(idx / out_frame);
  size_t rem = idx - static_cast<size_t>(f) * out_frame;
  const int c = static_cast<int>(rem % channels);
  rem /= channels;
  const int ox = static_cast<int>(rem % w_out);
  const int oy = static_cast<int>(rem / w_out);
  const float sy = fminf(fmaxf((static_cast<float>(oy) + 0.5f) * scale_y - 0.5f, 0.0f),
                         static_cast<float>(h_in - 1));
  const float sx = fminf(fmaxf((static_cast<float>(ox) + 0.5f) * scale_x - 0.5f, 0.0f),
                         static_cast<float>(w_in - 1));
  const int y0 = static_cast<int>(floorf(sy));
  const int x0 = static_cast<int>(floorf(sx));
  const int y1 = min(y0 + 1, h_in - 1);
  const int x1 = min(x0 + 1, w_in - 1);
  const float fy = sy - static_cast<float>(y0);
  const float fx = sx - static_cast<float>(x0);
  const float w00 = (1.0f - fy) * (1.0f - fx);
  const float w01 = (1.0f - fy) * fx;
  const float w10 = fy * (1.0f - fx);
  const float w11 = fy * fx;
  const BF* fptr = src + static_cast<size_t>(f) * in_frame;
  const float v00 = widen(fptr[(static_cast<size_t>(y0) * w_in + x0) * channels + c]);
  const float v01 = widen(fptr[(static_cast<size_t>(y0) * w_in + x1) * channels + c]);
  const float v10 = widen(fptr[(static_cast<size_t>(y1) * w_in + x0) * channels + c]);
  const float v11 = widen(fptr[(static_cast<size_t>(y1) * w_in + x1) * channels + c]);
  const float out = fmaf(v00, w00, fmaf(v01, w01, fmaf(v10, w10, v11 * w11)));
  dst[idx] = round_bf16(out);
}

__global__ void add_inplace_kernel(BF* __restrict__ dst, const BF* __restrict__ src,
                                   long long count) {
  const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  dst[i] = round_bf16(widen(dst[i]) + widen(src[i]));
}

unsigned grid_for(long long total) {
  return static_cast<unsigned>((total + k_threads - 1) / k_threads);
}

}  // namespace

extern "C" int tela_lu_renorm(const float* src, const float* mean, const float* std_dev, void* dst,
                              long long total, long long thw, int c_in, int c_padded) {
  if (src == nullptr || mean == nullptr || std_dev == nullptr || dst == nullptr || total <= 0 ||
      thw <= 0 || c_in <= 0 || c_padded < c_in)
    return static_cast<int>(hipErrorInvalidValue);
  renorm_kernel<<<grid_for(total), k_threads>>>(src, mean, std_dev, static_cast<BF*>(dst), total,
                                                 thw, c_in, c_padded);
  return static_cast<int>(hipGetLastError());
}

extern "C" int tela_lu_unrenorm(const void* src, const float* mean, const float* std_dev, float* dst,
                                long long total, long long thw, int c_out) {
  if (src == nullptr || mean == nullptr || std_dev == nullptr || dst == nullptr || total <= 0 ||
      thw <= 0 || c_out <= 0)
    return static_cast<int>(hipErrorInvalidValue);
  unrenorm_kernel<<<grid_for(total), k_threads>>>(static_cast<const BF*>(src), mean, std_dev, dst,
                                                  total, thw, c_out);
  return static_cast<int>(hipGetLastError());
}

extern "C" int tela_lu_transpose_conv3d(const void* src, int dtype, void* dst, int c_out, int c_in,
                                        int c_in_pad, int kt) {
  if (src == nullptr || dst == nullptr || c_out <= 0 || c_in <= 0 || c_in_pad < c_in ||
      (kt != 1 && kt != 3) || (dtype != 0 && dtype != 1 && dtype != 2))
    return static_cast<int>(hipErrorInvalidValue);
  const size_t total = static_cast<size_t>(kt) * c_out * 9 * c_in_pad;
  const unsigned grid = static_cast<unsigned>((total + k_threads - 1) / k_threads);
  BF* out = static_cast<BF*>(dst);
  switch (dtype) {
    case 0:
      transpose_conv3d_kernel<0><<<grid, k_threads>>>(src, out, c_out, c_in, c_in_pad, kt);
      break;
    case 1:
      transpose_conv3d_kernel<1><<<grid, k_threads>>>(src, out, c_out, c_in, c_in_pad, kt);
      break;
    default:
      transpose_conv3d_kernel<2><<<grid, k_threads>>>(src, out, c_out, c_in, c_in_pad, kt);
      break;
  }
  return static_cast<int>(hipGetLastError());
}

extern "C" int tela_lu_gn_stats(const void* x, float* stats, long long thw, int channels,
                                int groups, float eps) {
  if (x == nullptr || stats == nullptr || thw <= 0 || channels <= 0 || groups <= 0 ||
      (channels % groups) != 0 || !(eps > 0.f) || !std::isfinite(eps))
    return static_cast<int>(hipErrorInvalidValue);
  gn_stats_kernel<<<groups, k_threads>>>(static_cast<const BF*>(x),
                                         reinterpret_cast<float2*>(stats), thw, channels, groups,
                                         eps);
  return static_cast<int>(hipGetLastError());
}

extern "C" int tela_lu_gn_apply(const void* x, const float* stats, const float* weight,
                                const float* bias, void* out, long long count, int channels,
                                int groups, int silu, int fast_mode) {
  if (x == nullptr || stats == nullptr || out == nullptr || count <= 0 || channels <= 0 ||
      groups <= 0 || (channels % groups) != 0)
    return static_cast<int>(hipErrorInvalidValue);
  gn_apply_kernel<<<grid_for(count), k_threads>>>(
      static_cast<const BF*>(x), reinterpret_cast<const float2*>(stats), weight, bias,
      static_cast<BF*>(out), count, channels, groups, silu, fast_mode);
  return static_cast<int>(hipGetLastError());
}

extern "C" int tela_lu_conv3d(const void* x, const void* weight, const float* bias,
                              const void* residual, void* out, int frames, int frames_in, int h,
                              int w, int c_in_pad, int c_out, int pad_t) {
  if (x == nullptr || weight == nullptr || out == nullptr || frames <= 0 || frames_in <= 0 ||
      h <= 0 || w <= 0 || c_in_pad <= 0 || (c_in_pad % 32) != 0 || c_out <= 0 || pad_t < 0)
    return static_cast<int>(hipErrorInvalidValue);
  const int m = frames * h * w;
  const unsigned gx = static_cast<unsigned>((c_out + 63) / 64);
  const unsigned gy = static_cast<unsigned>((m + 63) / 64);
  conv3d_kernel<<<dim3(gx, gy), 256>>>(
      static_cast<const BF*>(x), static_cast<const BF*>(weight), bias,
      static_cast<const BF*>(residual), static_cast<BF*>(out), frames, frames_in, h, w, c_in_pad,
      c_out, pad_t);
  return static_cast<int>(hipGetLastError());
}

extern "C" int tela_lu_dense_gemm(const void* x, const void* w, const void* bias, void* y, int m,
                                  int n, int k) {
  if (x == nullptr || w == nullptr || y == nullptr || m <= 0 || n <= 0 || k <= 0 ||
      (k % 32) != 0)
    return static_cast<int>(hipErrorInvalidValue);
  const unsigned gx = static_cast<unsigned>((n + 63) / 64);
  const unsigned gy = static_cast<unsigned>((m + 63) / 64);
  dense_gemm_kernel<<<dim3(gx, gy), 256>>>(static_cast<const BF*>(x), static_cast<const BF*>(w),
                                           static_cast<const BF*>(bias), static_cast<BF*>(y), m, n,
                                           k);
  return static_cast<int>(hipGetLastError());
}

extern "C" int tela_lu_temporal_dwconv(const void* src, const float* weight, const float* bias,
                                       void* dst, int frames_in, int frames_out, int t_offset,
                                       long long hw, int channels, int kt) {
  if (src == nullptr || weight == nullptr || dst == nullptr || frames_in <= 0 ||
      frames_out <= 0 || t_offset < 0 || t_offset + frames_out > frames_in || hw <= 0 ||
      channels <= 0 || kt < 1 || (kt & 1) == 0)
    return static_cast<int>(hipErrorInvalidValue);
  const long long total = static_cast<long long>(frames_out) * hw * channels;
  temporal_dwconv_kernel<<<grid_for(total), k_threads>>>(
      static_cast<const BF*>(src), weight, bias, static_cast<BF*>(dst), frames_in, frames_out,
      t_offset, hw, channels, kt);
  return static_cast<int>(hipGetLastError());
}

extern "C" int tela_lu_resize(const void* src, void* dst, int frames, int h_in, int w_in,
                              int h_out, int w_out, int channels) {
  if (src == nullptr || dst == nullptr || frames <= 0 || h_in <= 0 || w_in <= 0 || h_out <= 0 ||
      w_out <= 0 || channels <= 0)
    return static_cast<int>(hipErrorInvalidValue);
  const size_t total = static_cast<size_t>(frames) * h_out * w_out * channels;
  const unsigned grid = static_cast<unsigned>((total + k_threads - 1) / k_threads);
  const float scale_y = static_cast<float>(h_in) / static_cast<float>(h_out);
  const float scale_x = static_cast<float>(w_in) / static_cast<float>(w_out);
  resize_bilinear_kernel<<<grid, k_threads>>>(static_cast<const BF*>(src), static_cast<BF*>(dst),
                                              frames, h_in, w_in, h_out, w_out, channels, scale_y,
                                              scale_x);
  return static_cast<int>(hipGetLastError());
}

extern "C" int tela_lu_add_inplace(void* dst, const void* src, long long count) {
  if (dst == nullptr || src == nullptr || count < 0)
    return static_cast<int>(hipErrorInvalidValue);
  if (count == 0) return 0;
  add_inplace_kernel<<<grid_for(count), k_threads>>>(static_cast<BF*>(dst),
                                                     static_cast<const BF*>(src), count);
  return static_cast<int>(hipGetLastError());
}

// Element-wise block kernels: the parts that were running on the host and dominated the
// per-block time (two AdaNorm passes plus the SwiGLU activation, every block, every step).
//
// Everything works on bf16 rows kept in device memory, matching tela's kernels:
//   ada_norm:   h = residual * gate + h                (bf16 rounded)
//               out = bf16( rmsnorm(h) * weight * (1 + scale) + shift )
//   swiglu:     out = bf16( silu(gate) * up )
//
// `mod_index[row]` selects which modulation slot a row uses: MiniMax-H3 packs text and video
// into one sequence and each segment kind has its own shift/scale/gate (`t * 3 + tag`).

#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>

namespace {

constexpr int kThreads = 256;

__device__ __forceinline__ float warp_reduce_sum(float v) {
  for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffffffffffull, v, off);
  return v;
}

__device__ __forceinline__ float block_reduce_sum(float v, float* shared) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  v = warp_reduce_sum(v);
  if (lane == 0) shared[warp] = v;
  __syncthreads();
  const int warps = blockDim.x >> 5;
  v = (threadIdx.x < warps) ? shared[threadIdx.x] : 0.f;
  if (threadIdx.x < 32) v = warp_reduce_sum(v);
  return v;
}

}  // namespace

// One block per row: residual accumulation, RMS norm, then the adaln affine.
extern "C" __global__ void ada_norm_kernel(__hip_bfloat16* __restrict__ h,
                                           const __hip_bfloat16* __restrict__ residual,
                                           const float* __restrict__ gate, float eps,
                                           const __hip_bfloat16* __restrict__ weight,
                                           const float* __restrict__ shift,
                                           const float* __restrict__ scale, int cols,
                                           const int* __restrict__ mod_index,
                                           __hip_bfloat16* __restrict__ dst) {
  const int row = blockIdx.x;
  __hip_bfloat16* hr = h + (long long)row * cols;
  const long long off = (long long)row * cols;
  const int mrow = (mod_index != nullptr) ? mod_index[row] : 0;
  const float* sh = shift + (long long)mrow * cols;
  const float* sc = scale + (long long)mrow * cols;
  const float* gr = gate ? gate + (long long)mrow * cols : nullptr;

  __shared__ float shared[32];
  __shared__ float s_inv;

  if (residual != nullptr) {
    const __hip_bfloat16* rr = residual + off;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
      const float g = (gate != nullptr) ? gr[c] : 1.f;
      hr[c] = __float2bfloat16(fmaf(__bfloat162float(rr[c]), g, __bfloat162float(hr[c])));
    }
    __syncthreads();
  }

  float ss = 0.f;
  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    const float v = __bfloat162float(hr[c]);
    ss = fmaf(v, v, ss);
  }
  ss = block_reduce_sum(ss, shared);
  if (threadIdx.x == 0) s_inv = rsqrtf(ss / float(cols) + eps);
  __syncthreads();
  const float inv = s_inv;
  __hip_bfloat16* out = dst ? dst + off : hr;

  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    const float normed = __bfloat162float(hr[c]) * inv * __bfloat162float(weight[c]);
    out[c] = __float2bfloat16(normed * (1.f + sc[c]) + sh[c]);
  }
}

// Video diagnostic: 5376 = 21 * 256. The same thread owns each channel
// throughout the hidden update, reduction and affine. Even in the fused
// variant the value used for the sum of squares has already rounded to BF16.
namespace {
constexpr int kVideoCols = 5376;
constexpr int kVideoItems = kVideoCols / kThreads;
static_assert(kVideoItems * kThreads == kVideoCols);

template <bool Residual>
__global__ __launch_bounds__(kThreads) void video_norm_cached(
    __hip_bfloat16* __restrict__ h, __hip_bfloat16* __restrict__ dst,
    const __hip_bfloat16* __restrict__ branch, const float* __restrict__ gate,
    const __hip_bfloat16* __restrict__ weight, const float* __restrict__ shift,
    const float* __restrict__ scale, const int* __restrict__ slots, float eps) {
  const int row = blockIdx.x, tid = threadIdx.x;
  const int off = row * kVideoCols, mod = slots[row] * kVideoCols;
  __shared__ float shared[32];
  __shared__ float s_inv;
  float x[kVideoItems];
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < kVideoItems; ++i) {
    const int c = tid + i * kThreads;
    __hip_bfloat16 v = h[off + c];
    if constexpr (Residual) {
      v = __float2bfloat16(fmaf(__bfloat162float(branch[off + c]), gate[mod + c],
                                __bfloat162float(v)));
      h[off + c] = v;
    }
    x[i] = __bfloat162float(v);
    ss = fmaf(x[i], x[i], ss);
  }
  ss = block_reduce_sum(ss, shared);
  if (tid == 0) s_inv = rsqrtf(ss / float(kVideoCols) + eps);
  __syncthreads();
  const float inv = s_inv;
#pragma unroll
  for (int i = 0; i < kVideoItems; ++i) {
    const int c = tid + i * kThreads;
    const float normalized = x[i] * inv * __bfloat162float(weight[c]);
    dst[off + c] = __float2bfloat16(normalized * (1.f + scale[mod + c]) + shift[mod + c]);
  }
}
}  // namespace

extern "C" int tela_video_norm_cached(void* hidden, void* dst, const void* branch,
                                        const float* gate, const void* weight,
                                        const float* shift, const float* scale,
                                        const int* slots, int rows, float eps) {
  if (!hidden || !dst || hidden == dst || !weight || !shift || !scale || !slots ||
      rows < 1 || rows > 65535 || (branch == nullptr) != (gate == nullptr) ||
      branch == hidden || branch == dst) return int(hipErrorInvalidValue);
  using BF = __hip_bfloat16;
  auto* h = static_cast<BF*>(hidden);
  auto* out = static_cast<BF*>(dst);
  const auto* w = static_cast<const BF*>(weight);
  if (branch)
    video_norm_cached<true><<<rows, kThreads>>>(h, out, static_cast<const BF*>(branch),
                                                gate, w, shift, scale, slots, eps);
  else
    video_norm_cached<false><<<rows, kThreads>>>(h, out, nullptr, nullptr, w, shift, scale, slots, eps);
  return int(hipGetLastError());
}

// `out = bf16(silu(gate) * up)`, one element per thread.
extern "C" __global__ void swiglu_kernel(const __hip_bfloat16* __restrict__ gate,
                                         const __hip_bfloat16* __restrict__ up,
                                         __hip_bfloat16* __restrict__ out, long long n) {
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float g = __bfloat162float(gate[i]);
  const float s = g / (1.f + __expf(-g));
  out[i] = __float2bfloat16(s * __bfloat162float(up[i]));
}

// `h += branch * gate` (bf16 rounded), one block per row; the gate is per row segment.
extern "C" __global__ void gated_residual_kernel(__hip_bfloat16* __restrict__ h,
                                                 const __hip_bfloat16* __restrict__ branch,
                                                 const float* __restrict__ gate, int cols,
                                                 const int* __restrict__ mod_index) {
  const int row = blockIdx.x;
  const long long off = (long long)row * cols;
  __hip_bfloat16* hr = h + off;
  const __hip_bfloat16* br = branch + off;
  const int mrow = (mod_index != nullptr) ? mod_index[row] : 0;
  const float* gr = gate + (long long)mrow * cols;
  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    hr[c] = __float2bfloat16(fmaf(__bfloat162float(br[c]), gr[c], __bfloat162float(hr[c])));
  }
}

extern "C" int hip_ada_norm(void* h, const void* residual, const float* gate, float eps,
                            const void* weight, const float* shift, const float* scale, int rows,
                            int cols, const int* mod_index) {
  ada_norm_kernel<<<rows, kThreads>>>((__hip_bfloat16*)h, (const __hip_bfloat16*)residual, gate,
                                      eps, (const __hip_bfloat16*)weight, shift, scale, cols,
                                      mod_index, nullptr);
  return hipGetLastError() == hipSuccess ? 0 : 1;
}

// Image tiles preserve the residual input for the next branch. Write the
// normalized row directly to the projection scratch instead of copying first.
extern "C" int hip_image_norm_into(void* h, void* dst, float eps, const void* weight,
                                    const float* shift, const float* scale, int rows,
                                    int cols, const int* mod_index) {
  if (h == dst || !dst || !h || rows <= 0 || cols <= 0) return int(hipErrorInvalidValue);
  ada_norm_kernel<<<rows, kThreads>>>((__hip_bfloat16*)h, nullptr, nullptr, eps,
      (const __hip_bfloat16*)weight, shift, scale, cols, mod_index, (__hip_bfloat16*)dst);
  return int(hipGetLastError());
}

extern "C" int hip_swiglu(const void* gate, const void* up, void* out, long long n) {
  const long long blocks = (n + kThreads - 1) / kThreads;
  swiglu_kernel<<<(unsigned)blocks, kThreads>>>((const __hip_bfloat16*)gate,
                                                (const __hip_bfloat16*)up, (__hip_bfloat16*)out, n);
  return hipGetLastError() == hipSuccess ? 0 : 1;
}

extern "C" int hip_gated_residual(void* h, const void* branch, const float* gate, int rows,
                                  int cols, const int* mod_index) {
  gated_residual_kernel<<<rows, kThreads>>>((__hip_bfloat16*)h, (const __hip_bfloat16*)branch,
                                            gate, cols, mod_index);
  return hipGetLastError() == hipSuccess ? 0 : 1;
}


// Split a fused qkv row block [rows, 3*inner] into three [rows, inner] buffers, so the
// attention kernels get plain pointers instead of strided views.
extern "C" __global__ void split3_kernel(const __hip_bfloat16* __restrict__ qkv,
                                         __hip_bfloat16* __restrict__ q,
                                         __hip_bfloat16* __restrict__ k,
                                         __hip_bfloat16* __restrict__ v, int rows, int inner) {
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (long long)rows * inner) return;
  const int row = int(idx / inner);
  const int col = int(idx % inner);
  const long long src = (long long)row * 3 * inner + col;
  q[idx] = qkv[src];
  k[idx] = qkv[src + inner];
  v[idx] = qkv[src + 2 * inner];
}

extern "C" int hip_split3(const void* qkv, void* q, void* k, void* v, int rows, int inner) {
  const long long total = (long long)rows * inner;
  const long long blocks = (total + kThreads - 1) / kThreads;
  split3_kernel<<<(unsigned)blocks, kThreads>>>((const __hip_bfloat16*)qkv, (__hip_bfloat16*)q,
                                                (__hip_bfloat16*)k, (__hip_bfloat16*)v, rows, inner);
  return hipGetLastError() == hipSuccess ? 0 : 1;
}

// Copy `src` into `dst` (bf16), used for the normalisation scratch.
extern "C" __global__ void copy_kernel(const __hip_bfloat16* __restrict__ src,
                                       __hip_bfloat16* __restrict__ dst, long long n) {
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = src[i];
}

extern "C" int hip_copy_bf16(const void* src, void* dst, long long n) {
  const long long blocks = (n + kThreads - 1) / kThreads;
  copy_kernel<<<(unsigned)blocks, kThreads>>>((const __hip_bfloat16*)src, (__hip_bfloat16*)dst, n);
  return hipGetLastError() == hipSuccess ? 0 : 1;
}

// Split a row block [rows, 2*w] into two [rows, w] buffers (fc1 -> gate/up).
extern "C" __global__ void split2_kernel(const __hip_bfloat16* __restrict__ src,
                                         __hip_bfloat16* __restrict__ a,
                                         __hip_bfloat16* __restrict__ b, int rows, int w) {
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (long long)rows * w) return;
  const int row = int(idx / w);
  const int col = int(idx % w);
  const long long base = (long long)row * 2 * w + col;
  a[idx] = src[base];
  b[idx] = src[base + w];
}

extern "C" int hip_split2(const void* src, void* a, void* b, int rows, int w) {
  const long long total = (long long)rows * w;
  const long long blocks = (total + kThreads - 1) / kThreads;
  split2_kernel<<<(unsigned)blocks, kThreads>>>((const __hip_bfloat16*)src, (__hip_bfloat16*)a,
                                                (__hip_bfloat16*)b, rows, w);
  return hipGetLastError() == hipSuccess ? 0 : 1;
}

// The two halves of the video FC1 result are adjacent inside each row.
// Read them directly, preserving the same FP32 operations as swiglu_kernel.
__global__ void packed_swiglu(const __hip_bfloat16* __restrict__ gu,
                              __hip_bfloat16* __restrict__ out, int width) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col >= width) return;
  const size_t base = size_t(blockIdx.y) * 2 * width + col;
  const float g = __bfloat162float(gu[base]);
  const float s = g / (1.f + __expf(-g));
  out[size_t(blockIdx.y) * width + col] = __float2bfloat16(s * __bfloat162float(gu[base + width]));
}

extern "C" int hip_packed_swiglu(const __hip_bfloat16* gu, __hip_bfloat16* out, int rows, int width) {
  if (rows <= 0 || rows > 65535 || width <= 0) return -2;
  packed_swiglu<<<dim3((width + kThreads - 1) / kThreads, rows), kThreads>>>(gu, out, width);
  return int(hipGetLastError());
}

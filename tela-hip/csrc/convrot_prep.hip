// ConvRot activation prep: Hadamard rotation + per-row int8 quantisation, on the GPU.
//
// Matches the host reference exactly:
//   xr[row, col] = sum_i x[row, group*256 + i] * H[i, col%256]   (f64 accumulate)
//   sx[row]      = max|xr[row, :]| / 127                          (f64, floored at 1e-30)
//   q[row, col]  = round_ties_even(xr / sx) clamped to +-127
//
// Keeping the accumulation in f64 is what makes the GPU codes bit-identical to the CPU
// ones; the rotation costs little because it is only m*k*256 multiply-adds.

#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>

namespace {

constexpr int GROUP = 256;

// bf16 variant: the activation stream stays bf16 on the device, so the rotation reads it
// directly instead of requiring an f32 staging copy.
__global__ void rotate_bf16_kernel(const __hip_bfloat16* __restrict__ x,
                                   const double* __restrict__ h, double* __restrict__ xr, int m,
                                   int k) {
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  const long long total = (long long)m * k;
  if (idx >= total) return;
  const int row = int(idx / k);
  const int col = int(idx % k);
  const int group = col / GROUP;
  const int j = col % GROUP;
  const __hip_bfloat16* src = x + (long long)row * k + (long long)group * GROUP;
  double acc = 0.0;
  for (int i = 0; i < GROUP; ++i) {
    acc += (double)__bfloat162float(src[i]) * h[i * GROUP + j];
  }
  xr[idx] = acc;
}

// The DiT basis is (H4/2) tensor-powered four times. Each column of H4
// has its only minus sign at the reversed index, unlike the Sylvester basis.
// One block owns a whole group. Each thread transforms a quartet, then the
// next stage reads along a different base-4 digit through a second LDS bank.
__device__ __forceinline__ double widen(float x) { return (double)x; }
__device__ __forceinline__ double widen(__half x) { return (double)__half2float(x); }
__device__ __forceinline__ double widen(__hip_bfloat16 x) { return (double)__bfloat162float(x); }

template <typename T>
__global__ void rotate_h4_kernel(const T* __restrict__ x,
                                      double* __restrict__ xr) {
  __shared__ double tmp[2][GROUP];
  const int t = threadIdx.x;
  const size_t offset = (size_t)blockIdx.x * GROUP;
#pragma unroll
  for (int stage = 0; stage < 4; ++stage) {
    const int stride = 64 >> (2 * stage);
    const int base = (t / stride) * (4 * stride) + t % stride;
    double v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int i = base + j * stride;
      v[j] = stage == 0 ? widen(x[offset + i]) : tmp[(stage + 1) & 1][i];
    }
    const double ab = v[0] + v[1], cd = v[2] + v[3];
    const double dab = v[0] - v[1], dcd = v[2] - v[3];
    const double y[4] = {ab + dcd, ab - dcd, dab + cd, cd - dab};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int i = base + j * stride;
      if (stage == 3) xr[offset + i] = y[j] * (1.0 / 16.0);
      else tmp[stage & 1][i] = y[j];
    }
    if (stage != 3) __syncthreads();
  }
}

// Video VAE only. Keep a row of rotated doubles in registers until the
// global row scale is known. Each cohort of 64 threads handles one H4
// group per pass. The two shared banks are reused across passes.
template<int K, int Threads, typename T>
__global__ __launch_bounds__(Threads) void vae_prepare_row(const T* __restrict__ x,
        int8_t* __restrict__ q, float* __restrict__ sx) {
  constexpr int passes = K / (Threads * 4);
  static_assert(Threads % 64 == 0 && passes * Threads * 4 == K);
  __shared__ double bank[2][Threads / 64][GROUP];
  const int tid = threadIdx.x, t = tid % 64, cohort = tid / 64;
  const int row = blockIdx.x;
  double rotated[passes][4];
  double peak = 0.;
#pragma unroll
  for (int pass = 0; pass < passes; ++pass) {
    const int start = row * K + pass * Threads * 4 + cohort * GROUP;
#pragma unroll
    for (int stage = 0; stage < 4; ++stage) {
      const int stride = 64 >> (2 * stage);
      const int base = (t / stride) * (4 * stride) + t % stride;
      double v[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int i = base + j * stride;
        v[j] = stage == 0 ? widen(x[start + i]) : bank[(stage + 1) & 1][cohort][i];
      }
      const double ab = v[0] + v[1], cd = v[2] + v[3];
      const double dab = v[0] - v[1], dcd = v[2] - v[3];
      const double y[4] = {ab + dcd, ab - dcd, dab + cd, cd - dab};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        if (stage == 3) {
          const double value = y[j] * (1. / 16.);
          rotated[pass][j] = value;
          if (fabs(value) > peak) peak = fabs(value);
        } else {
          bank[stage & 1][cohort][base + j * stride] = y[j];
        }
      }
      // This fence also protects the last read before the next pass
      // reuses bank zero or the reduction overwrites the shared storage.
      __work_group_barrier(__CLK_LOCAL_MEM_FENCE);
    }
  }
  // Each wave contributes one maximum. Recycle a shared bank now dead.
  const int lane = tid & 31, wave = tid >> 5;
#pragma unroll
  for (int d = 16; d; d >>= 1) peak = fmax(peak, __shfl_xor(peak, d, 32));
  if (lane == 0) bank[0][0][wave] = peak;
  __work_group_barrier(__CLK_LOCAL_MEM_FENCE);
  peak = lane < Threads / 32 ? bank[0][0][lane] : 0.;
#pragma unroll
  for (int d = Threads / 64; d; d >>= 1) peak = fmax(peak, __shfl_xor(peak, d, 32));
  // Broadcast lane zero within each wave, including lanes above wave count.
  const double maximum = __shfl(peak, 0, 32);
  const double scale = (maximum > 1e-30 ? maximum : 1e-30) / 127.;
  if (tid == 0) sx[row] = float(scale);
#pragma unroll
  for (int pass = 0; pass < passes; ++pass) {
    uint32_t word = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      double value = rint(rotated[pass][j] / scale);
      if (value > 127.) value = 127.;
      if (value < -127.) value = -127.;
      word |= uint32_t(uint8_t(int8_t(value))) << (8 * j);
    }
    reinterpret_cast<uint32_t*>(q)[row * (K / 4) + pass * Threads + tid] = word;
  }
}

__global__ void rotate_kernel(const float* __restrict__ x, const double* __restrict__ h,
                              double* __restrict__ xr, int m, int k) {
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  const long long total = (long long)m * k;
  if (idx >= total) return;
  const int row = int(idx / k);
  const int col = int(idx % k);
  const int group = col / GROUP;
  const int j = col % GROUP;
  const float* src = x + (long long)row * k + (long long)group * GROUP;
  double acc = 0.0;
  for (int i = 0; i < GROUP; ++i) {
    acc += (double)src[i] * h[i * GROUP + j];
  }
  xr[idx] = acc;
}

__global__ void quantize_kernel(const double* __restrict__ xr, int m, int k, signed char* __restrict__ q,
                                float* __restrict__ sx) {
  const int row = blockIdx.x;
  if (row >= m) return;

  const double* src = xr + (long long)row * k;
  double amax = 0.0;
  for (int c = threadIdx.x; c < k; c += blockDim.x) {
    const double v = fabs(src[c]);
    if (v > amax) amax = v;
  }
  __shared__ double shared[256];
  shared[threadIdx.x] = amax;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s && shared[threadIdx.x + s] > shared[threadIdx.x]) {
      shared[threadIdx.x] = shared[threadIdx.x + s];
    }
    __syncthreads();
  }
  const double scale = (shared[0] > 1e-30 ? shared[0] : 1e-30) / 127.0;
  if (threadIdx.x == 0) sx[row] = (float)scale;

  signed char* dst = q + (long long)row * k;
  for (int c = threadIdx.x; c < k; c += blockDim.x) {
    double v = rint(src[c] / scale);
    if (v > 127.0) v = 127.0;
    if (v < -127.0) v = -127.0;
    dst[c] = (signed char)v;
  }
}

}  // namespace

// Scratch (`xr`) is supplied by the caller so the hot path does no allocation.
extern "C" int hip_convrot_prepare_bf16(const __hip_bfloat16* x, const double* h, double* xr, int m,
                                        int k, signed char* q, float* sx, const hipEvent_t* events, int queued) {
  const long long total = (long long)m * k;
  const int block = 256;
  if (m <= 0 || k <= 0 || k % GROUP != 0 || total / GROUP > 0x7fffffff) return -2;
  if (events && hipEventRecord(events[0], nullptr) != hipSuccess) return 4;
  // A null basis explicitly selects the fixed DiT H4 transform.
  if (h) {
    rotate_bf16_kernel<<<(unsigned)(total / GROUP), block>>>(x, h, xr, m, k);
  } else {
    rotate_h4_kernel<<<(unsigned)(total / GROUP), GROUP / 4>>>(x, xr);
  }
  hipError_t err = hipGetLastError();
  if (err != hipSuccess) return 2;
  if (events && hipEventRecord(events[1], nullptr) != hipSuccess) return 4;
  quantize_kernel<<<m, 256>>>(xr, m, k, q, sx);
  err = hipGetLastError();
  if (err != hipSuccess) return int(err);
  if (events && hipEventRecord(events[2], nullptr) != hipSuccess) return 4;
  if (queued) return 0;
  err = hipDeviceSynchronize();
  return err == hipSuccess ? 0 : 3;
}

extern "C" int hip_convrot_prepare_enqueue(const float* x, const double* h, double* xr, int m, int k,
                                   signed char* q, float* sx) {
  const long long total = (long long)m * k;
  const int block = 256;
  if (m <= 0 || k <= 0 || k % GROUP != 0 || total / GROUP > 0x7fffffff) return -2;
  if (h) {
    rotate_kernel<<<(unsigned)(total / GROUP), block>>>(x, h, xr, m, k);
  } else {
    rotate_h4_kernel<<<(unsigned)(total / GROUP), GROUP / 4>>>(x, xr);
  }
  hipError_t err = hipGetLastError();
  if (err != hipSuccess) return int(err);
  quantize_kernel<<<m, 256>>>(xr, m, k, q, sx);
  return int(hipGetLastError());
}

// Existing callers depend on a synchronous result. Only the video decoder
// owns all of these buffers until the end of a complete tile.
extern "C" int hip_convrot_prepare(const float* x, const double* h, double* xr, int m, int k,
                                   signed char* q, float* sx) {
  const int rc = hip_convrot_prepare_enqueue(x, h, xr, m, k, q, sx);
  if (rc) return rc;
  return hipDeviceSynchronize() == hipSuccess ? 0 : 3;
}

// Only the two production video decoder widths may use this schedule.
template<typename T>
static int prepare_video_rows(const T* x, int8_t* q, float* sx, int rows, int k) {
  if (rows < 1 || rows > 4*(7*16*16+5) || !x || !q || !sx) return int(hipErrorInvalidValue);
  if (k == 2048) vae_prepare_row<2048, 256><<<rows,256>>>(x,q,sx);
  else if (k == 8192) vae_prepare_row<8192, 512><<<rows,512>>>(x,q,sx);
  else return int(hipErrorInvalidValue);
  return int(hipGetLastError());
}

extern "C" int tela_vd_prepare_row(const float* x, int8_t* q, float* sx, int rows, int k) {
  return prepare_video_rows(x, q, sx, rows, k);
}
// The two residual projections already have FP16 inputs. Convert in the
// first H4 stage instead of writing and rereading a full FP32 tensor.
extern "C" int tela_vd_prepare_half(const __half* x, int8_t* q, float* sx, int rows, int k) {
  return prepare_video_rows(x, q, sx, rows, k);
}

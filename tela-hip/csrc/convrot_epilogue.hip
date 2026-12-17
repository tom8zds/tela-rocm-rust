// Device-side GEMM epilogue.
//
// The int8 GEMM leaves int32 accumulators in device memory; this turns them into the layer's
// bf16 output without a round trip to the host:
//   out = bf16( f32(acc) * sx[row] * sw[col] + bias[col] )
// which is the same operation order the host reference uses.

#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>

extern "C" __global__ void convrot_epilogue_kernel(const int* __restrict__ acc,
                                                   const float* __restrict__ sx,
                                                   const float* __restrict__ sw,
                                                   const float* __restrict__ bias,
                                                   __hip_bfloat16* __restrict__ out, int m, int n) {
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (long long)m * n) return;
  const int row = int(idx / n);
  const int col = int(idx % n);
  float v = (float)acc[idx] * sx[row];
  v *= sw[col];
  if (bias != nullptr) v += bias[col];
  out[idx] = __float2bfloat16(v);
}

extern "C" int hip_convrot_epilogue(const int* acc, const float* sx, const float* sw,
                                    const float* bias, void* out, int m, int n) {
  const long long total = (long long)m * n;
  const int threads = 256;
  const long long blocks = (total + threads - 1) / threads;
  convrot_epilogue_kernel<<<(unsigned)blocks, threads>>>(acc, sx, sw, bias,
                                                         (__hip_bfloat16*)out, m, n);
  return hipGetLastError() == hipSuccess ? 0 : 1;
}

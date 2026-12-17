// INT8 GEMM for the ConvRot linear layer: acc[i][j] = sum_k q[i][k] * codes[j][k].
//
// A deliberately plain tiled kernel: this exists so the M0 parity test can prove that the
// same integers come out of the GPU as out of the numpy reference. It is NOT the fast
// path -- the port will replace it with a WMMA kernel (or hipBLASLt once the large-shape
// crash documented in docs/ROCm开发环境.md section 3 is worked around).
//
// Note on shapes: this is only ever run on the small M0 fixture (m=64, n=128, k=512).
// Large GEMMs through hipBLASLt have wedged the display driver on this machine; this
// kernel shares none of that code path, but keep the shapes small anyway.

#include <hip/hip_runtime.h>

#define TILE 16

__global__ void convrot_gemm_i8_kernel(const signed char* __restrict__ q,
                                       const signed char* __restrict__ codes,
                                       int* __restrict__ acc, int m, int n, int k) {
  __shared__ int qs[TILE][TILE];
  __shared__ int cs[TILE][TILE];

  int row = blockIdx.y * TILE + threadIdx.y;
  int col = blockIdx.x * TILE + threadIdx.x;
  int tx = threadIdx.x;
  int ty = threadIdx.y;

  int sum = 0;
  for (int t0 = 0; t0 < k; t0 += TILE) {
    // q[row][t0 + tx]
    qs[ty][tx] = (row < m && (t0 + tx) < k) ? (int)q[row * k + t0 + tx] : 0;
    // codes[col][t0 + ty]  (transposed load so both tiles are [row][k] layout)
    cs[tx][ty] = (col < n && (t0 + ty) < k) ? (int)codes[col * k + t0 + ty] : 0;
    __syncthreads();

#pragma unroll
    for (int t = 0; t < TILE; ++t) {
      sum += qs[ty][t] * cs[tx][t];
    }
    __syncthreads();
  }

  if (row < m && col < n) {
    acc[row * n + col] = sum;
  }
}

extern "C" int hip_convrot_gemm_i8(const void* q, const void* codes, void* acc, int m, int n,
                                   int k) {
  dim3 block(TILE, TILE);
  dim3 grid((n + TILE - 1) / TILE, (m + TILE - 1) / TILE);
  convrot_gemm_i8_kernel<<<grid, block>>>((const signed char*)q, (const signed char*)codes,
                                          (int*)acc, m, n, k);
  return (int)hipDeviceSynchronize();
}

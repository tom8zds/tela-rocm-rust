// gfx1030: Q[M,K] * codes[N,K]^T. W4A8 codes have already been decoded to
// signed bytes by hip_w4a8_to_i8. No activation repacking or scale changes.
#include <hip/hip_runtime.h>
#include <cstdint>

namespace {
constexpr int Side = 64, Depth = 32, Words = Depth / 4;

__device__ __forceinline__ int word(const int8_t* src, int row, int rows, int col, int k) {
    if (row >= rows || col >= k) return 0;
    const auto* p = src + size_t(row) * k + col;
    int v = 0;
    if (col + 4 <= k) {
        __builtin_memcpy(&v, p, 4);
    } else {
#pragma unroll
        for (int i = 0; i < 3; ++i)
            if (col + i < k) reinterpret_cast<int8_t*>(&v)[i] = p[i];
    }
    return v;
}

// H3 projections have complete N and K panels. Select this specialization
// once per launch so it has no byte loads or K-tail branches in the loop.
template<bool FullPanels>
__global__ __launch_bounds__(256) void convrot_dot4(const int8_t* q, const int8_t* codes,
                                                    int* acc, int m, int n, int k) {
    // Each group of eight lanes loads a contiguous K panel. Pad LDS pitch
    // by one word for the transposed reads of the 4x4 register tile.
    __shared__ int a[Side][Words + 1], b[Side][Words + 1];
    const int t = threadIdx.x, y = t / 16, x = t % 16;
    const int row = blockIdx.y * Side, col = blockIdx.x * Side;
    int sum[4][4] = {};
    for (int base = 0; base < k; base += Depth) {
#pragma unroll
        for (int r = t / Words; r < Side; r += 256 / Words) {
            const int w = t % Words, off = base + 4 * w;
            if constexpr (FullPanels) {
                int av = 0, bv;
                if (row + r < m)
                    __builtin_memcpy(&av, q + size_t(row + r) * k + off, 4);
                __builtin_memcpy(&bv, codes + size_t(col + r) * k + off, 4);
                a[r][w] = av;
                b[r][w] = bv;
            } else {
                a[r][w] = word(q, row + r, m, off, k);
                b[r][w] = word(codes, col + r, n, off, k);
            }
        }
        __syncthreads();
#pragma unroll
        for (int w = 0; w < Words; ++w) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    sum[i][j] = __builtin_amdgcn_sdot4(a[y + i * 16][w], b[x + j * 16][w],
                                                       sum[i][j], false);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int r = row + y + 16 * i, c = col + x + 16 * j;
            if (r < m && (FullPanels || c < n)) acc[size_t(r) * n + c] = sum[i][j];
        }
    }
}
} // namespace

extern "C" int hip_convrot_gemm_i8_dot4_enqueue(const void* q, const void* codes, void* acc,
                                               int m, int n, int k) {
    // Worst signed product is (-128)*(-128). Bound the exact INT32 sum.
    if (!q || !codes || !acc || m <= 0 || m > 65535 * Side || n <= 0 || k <= 0 || k > 131071)
        return int(hipErrorInvalidValue);
    dim3 grid(1 + (n - 1) / Side, 1 + (m - 1) / Side);
    auto a = static_cast<const int8_t*>(q), b = static_cast<const int8_t*>(codes);
    if (n % Side == 0 && k % Depth == 0)
        convrot_dot4<true><<<grid, 256>>>(a, b, static_cast<int*>(acc), m, n, k);
    else
        convrot_dot4<false><<<grid, 256>>>(a, b, static_cast<int*>(acc), m, n, k);
    return int(hipGetLastError());
}

extern "C" int hip_convrot_gemm_i8_dot4(const void* q, const void* codes, void* acc,
                                       int m, int n, int k) {
    const int rc = hip_convrot_gemm_i8_dot4_enqueue(q, codes, acc, m, n, k);
    return rc ? rc : int(hipDeviceSynchronize());
}

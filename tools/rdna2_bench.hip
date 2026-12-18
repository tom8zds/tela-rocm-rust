// Standalone gfx1030 instruction and memory checks. No checkpoint or Cargo build needed.
#include <hip/hip_runtime.h>
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

// Use the production code directly so all three launches can be timed without
// a host fence, including the scalar kernel with its synchronous public ABI.
#include "../tela-hip/csrc/convrot_gemm.hip"
#include "../tela-hip/csrc/convrot_gemm_dot4.hip"

static void check(hipError_t rc) {
    if (rc != hipSuccess) {
        std::fprintf(stderr, "HIP: %s\n", hipGetErrorString(rc));
        std::exit(1);
    }
}

static void verify(bool ok, const char* name) {
    if (!ok) {
        std::fprintf(stderr, "%s failed validation\n", name);
        std::exit(1);
    }
}

template<class Launch>
static double measure(const char* name, double work, const char* unit, Launch launch) {
    hipEvent_t start, stop;
    check(hipEventCreate(&start));
    check(hipEventCreate(&stop));
    for (int i = 0; i < 5; ++i) launch();
    check(hipGetLastError());
    std::array<float, 21> samples;
    for (auto& ms : samples) {
        check(hipEventRecord(start));
        launch();
        check(hipGetLastError());
        check(hipEventRecord(stop));
        check(hipEventSynchronize(stop));
        check(hipEventElapsedTime(&ms, start, stop));
        verify(ms > 0, name);
    }
    check(hipEventDestroy(stop));
    check(hipEventDestroy(start));
    std::sort(samples.begin(), samples.end());
    double ms = samples[samples.size() / 2];
    std::printf("%-18s median_ms=%.4f min_ms=%.4f max_ms=%.4f %.3f %s\n",
                name, ms, samples.front(), samples.back(), work * 1000. / ms, unit);
    return ms;
}

using Half2 = _Float16 __attribute__((ext_vector_type(2)));
constexpr int Threads = 256, Blocks = 2048, Chains = 8, Steps = 1024;
enum Op { Fma, Packed, Dot2, Dot4, Dot8 };

// Operands are kernel parameters so the compiler cannot fold the dot products.
// Check every chain separately, including both halves of the packed FMA.
template<Op op, class Input, class Sum>
__global__ void arithmetic(Input x, Input y, Sum* dst) {
    Sum a[Chains];
#pragma unroll
    for (int i = 0; i < Chains; ++i) a[i] = Sum(i);
#pragma unroll 8
    for (int t = 0; t < Steps; ++t) {
#pragma unroll
        for (int i = 0; i < Chains; ++i) {
            if constexpr (op == Fma) a[i] = __builtin_fmaf(x, y, a[i]);
            if constexpr (op == Packed) a[i] = __builtin_elementwise_fma(x, y, a[i]);
            if constexpr (op == Dot2) a[i] = __builtin_amdgcn_fdot2(x, y, a[i], false);
            if constexpr (op == Dot4) a[i] = __builtin_amdgcn_sdot4(x, y, a[i], false);
            if constexpr (op == Dot8) a[i] = __builtin_amdgcn_sdot8(x, y, a[i], false);
        }
    }
#pragma unroll
    for (int i = 0; i < Chains; ++i)
        dst[(blockIdx.x * Chains + i) * Threads + threadIdx.x] = a[i];
}

template<Op op, class Input, class Sum>
static void compute(const char* name, int lanes, Input x, Input y, Sum value, void* buf) {
    auto dst = static_cast<Sum*>(buf);
    measure(name, 2.e-12 * lanes * Blocks * Threads * Chains * Steps,
            op >= Dot4 ? "TOPS" : "TFLOP/s", [&] {
        arithmetic<op><<<Blocks, Threads>>>(x, y, dst);
    });
    Sum output[Chains * Threads];
    check(hipMemcpy(output, dst, sizeof(output), hipMemcpyDeviceToHost));
    for (int i = 0; i < Chains * Threads; ++i) {
        Sum expected = value + Sum(i / Threads);
        verify(std::memcmp(output + i, &expected, sizeof(Sum)) == 0, name);
    }
}

__global__ void copy_vectors(const uint4* src, uint4* dst) {
    int i = blockIdx.x * Threads + threadIdx.x;
    dst[i] = src[i];
}

constexpr int Reads = 128;
__global__ void lds_reads(unsigned* dst) {
    __shared__ volatile unsigned tile[Chains][Threads];
    int t = threadIdx.x;
    for (int j = 0; j < Chains; ++j) tile[j][t] = t + j;
    __syncthreads();
    unsigned sum = 0;
    for (int i = 0; i < Reads; ++i) {
#pragma unroll
        for (int j = 0; j < Chains; ++j) sum += tile[j][(t + i) % Threads];
    }
    dst[blockIdx.x * Threads + t] = sum;
}

// Match the scalar 16x16 tiling with two FP16 values per load and FP32
// accumulation. This diagnostic only receives complete 16x16x32 tiles.
__global__ void gemm_dot2(const Half2* a, const Half2* b, float* out, int n, int pairs) {
    __shared__ Half2 x[16][16], y[16][16];
    int tx = threadIdx.x, ty = threadIdx.y;
    int i = blockIdx.y * 16 + ty, j = blockIdx.x * 16 + tx;
    float sum = 0;
    for (int t = 0; t < pairs; t += 16) {
        x[ty][tx] = a[i * pairs + t + tx];
        y[tx][ty] = b[j * pairs + t + ty];
        __syncthreads();
#pragma unroll
        for (int l = 0; l < 16; ++l) sum = __builtin_amdgcn_fdot2(x[ty][l], y[tx][l], sum, false);
        __syncthreads();
    }
    out[i * n + j] = sum;
}

template<class T>
static T* upload(const std::vector<T>& input) {
    T* ptr;
    size_t bytes = input.size() * sizeof(T);
    check(hipMalloc(&ptr, bytes));
    check(hipMemcpy(ptr, input.data(), bytes, hipMemcpyHostToDevice));
    return ptr;
}

static Half2* halves(const std::vector<int8_t>& bytes) {
    std::vector<Half2> v(bytes.size() / 2);
    for (size_t i = 0; i < v.size(); ++i)
        v[i] = Half2{_Float16(bytes[2*i]), _Float16(bytes[2*i+1])};
    return upload(v);
}

static void gemm(int m, int n, int k, bool compare) {
    unsigned seed = 12345;
    auto random_byte = [&]() -> int8_t {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        return int8_t(seed);
    };
    std::vector<int8_t> q(m*k), w(n*k);
    std::generate(q.begin(), q.end(), random_byte);
    std::generate(w.begin(), w.end(), random_byte);
    auto a = upload(q), b = upload(w);
    int* out;
    check(hipMalloc(&out, m*n*sizeof(int)));
    auto ops = 2.e-12 * m * n * k;
    std::printf("M=%d N=%d K=%d int8_buffer_bytes=%zu\n", m, n, k, q.size()+w.size()+m*n*sizeof(int));
    auto dot4 = [&] {
        check(hipError_t(hip_convrot_gemm_i8_dot4_enqueue(a, b, out, m, n, k)));
    };
    dot4();
    std::vector<int> result(m*n);
    check(hipMemcpy(result.data(), out, m*n*sizeof(int), hipMemcpyDeviceToHost));
    // Check all baseline outputs, then sample every row and both ends of the
    // K-strided weights at H3 sizes. Include every 64-column tile boundary.
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            if (!compare && j % 64 != 0 && j != n-1 && j != (i * 997) % n) continue;
            int ref = 0;
            for (int t = 0; t < k; ++t) ref += int(q[i*k+t]) * int(w[j*k+t]);
            verify(ref == result[i*n+j], "CPU vs DOT4");
        }
    }
    if (compare) {
        // K <= 1024 keeps every possible signed INT8 partial sum exact in FP32.
        verify(m%16 == 0 && n%16 == 0 && k%32 == 0 && k <= 1024, "baseline shape");
        dim3 grid(n/16, m/16), block(16, 16);
        measure("scalar INT8", ops, "TOPS", [&] {
            convrot_gemm_i8_kernel<<<grid, block>>>(a, b, out, m, n, k);
        });
        std::vector<int> scalar(m*n);
        check(hipMemcpy(scalar.data(), out, m*n*sizeof(int), hipMemcpyDeviceToHost));
        verify(scalar == result, "scalar vs DOT4");
        auto x = halves(q), y = halves(w);
        measure("tiled FP16 DOT2", ops, "TFLOP/s", [&] {
            gemm_dot2<<<grid, block>>>(x, y, reinterpret_cast<float*>(out), n, k/2);
        });
        std::vector<float> fp(m*n);
        check(hipMemcpy(fp.data(), out, m*n*sizeof(float), hipMemcpyDeviceToHost));
        for (int i = 0; i < m*n; ++i) verify(fp[i] == result[i], "FP16 vs DOT4");
        check(hipFree(x));
        check(hipFree(y));
    }
    measure("tiled INT8 DOT4", ops, "TOPS", dot4);
    check(hipFree(a));
    check(hipFree(b));
    check(hipFree(out));
}

int main() {
    hipDeviceProp_t p{};
    check(hipGetDeviceProperties(&p, 0));
    verify(std::strncmp(p.gcnArchName, "gfx1030", 7) == 0 && p.warpSize == 32, "gfx1030 wave32");
    int runtime;
    check(hipRuntimeGetVersion(&runtime));
    std::printf("%s %s wave=%d HIP=%d warmup=5 samples=21\n", p.name, p.gcnArchName, p.warpSize, runtime);
    constexpr size_t bytes = 256 << 20;
    uint4 *src, *dst;
    check(hipMalloc(&src, bytes));
    check(hipMalloc(&dst, bytes));
    compute<Fma>("FP32 FMA", 1, 1.f, 1.f, float(Steps), dst);
    compute<Packed>("packed FP16 FMA", 2, Half2{1, 1}, Half2{1, -1}, Half2{Steps, -Steps}, dst);
    compute<Dot2>("FP16 DOT2", 2, Half2{1, 2}, Half2{3, -1}, float(Steps), dst);
    compute<Dot4>("INT8 DOT4", 4, 0x010203fe, 0x04020506, 11 * Steps, dst);
    compute<Dot8>("INT4 DOT8", 8, 0x11111111, int(0xf2345678), 18 * Steps, dst);
    check(hipMemset(src, 0x5a, bytes));
    measure("global copy", 2.e-9 * bytes, "GB/s", [&] {
        copy_vectors<<<bytes / sizeof(uint4) / Threads, Threads>>>(src, dst);
    });
    unsigned last;
    check(hipMemcpy(&last, dst + bytes / sizeof(uint4) - 1, sizeof(last), hipMemcpyDeviceToHost));
    verify(last == 0x5a5a5a5a, "global copy");
    measure("LDS read", 4.e-9 * Blocks * Threads * Chains * Reads, "GB/s", [&] {
        lds_reads<<<Blocks, Threads>>>(reinterpret_cast<unsigned*>(dst));
    });
    check(hipMemcpy(&last, dst, sizeof(last), hipMemcpyDeviceToHost));
    verify(last == Reads * Chains * (Reads + Chains - 2) / 2, "LDS read");
    check(hipFree(src));
    check(hipFree(dst));
    std::puts("instruction and memory checks passed");
    gemm(512, 1024, 1024, true);
    for (int m : {262, 2060}) {
        gemm(m, 21504, 5376, false);
        gemm(m, 5376, 7168, false);
        gemm(m, 28672, 5376, false);
        gemm(m, 5376, 14336, false);
    }
    std::puts("GEMM checks passed");
}

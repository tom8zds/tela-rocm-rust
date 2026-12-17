// Rust <-> HIP bridge for the tela-rocm-rust toolchain probe.
//
// Compiled by hipcc and linked into the Rust binary. Everything is extern "C"
// and plain-old-data so the Rust side needs no bindgen.

#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>

#include <chrono>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

char g_summary[1024];

__global__ void vecadd_kernel(const float* a, const float* b, float* c, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) c[i] = a[i] + b[i];
}

__global__ void gemm_bf16_naive(const hip_bfloat16* a, const hip_bfloat16* b,
                                float* c, int m, int n, int k) {
  int row = blockIdx.y * blockDim.y + threadIdx.y;
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= m || col >= n) return;
  float acc = 0.f;
  for (int t = 0; t < k; ++t) {
    acc += (float)(a[row * k + t]) * (float)(b[t * n + col]);
  }
  c[row * n + col] = acc;
}

__global__ void fill_bf16(hip_bfloat16* p, int n, float v) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) p[i] = hip_bfloat16(v);
}

double now_ms() {
  using clock = std::chrono::steady_clock;
  return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

}  // namespace

extern "C" {

// Human-readable description of device 0 plus the build-time feature probe.
const char* hip_probe_device_summary() {
  hipDeviceProp_t prop{};
  hipError_t err = hipGetDeviceProperties(&prop, 0);
  if (err != hipSuccess) {
    std::snprintf(g_summary, sizeof(g_summary), "hipGetDeviceProperties failed: %s",
                  hipGetErrorString(err));
    return g_summary;
  }
  size_t free_b = 0, total_b = 0;
  hipMemGetInfo(&free_b, &total_b);
  int runtime_ver = 0, driver_ver = 0;
  hipRuntimeGetVersion(&runtime_ver);
  hipDriverGetVersion(&driver_ver);

  std::snprintf(g_summary, sizeof(g_summary),
                "name=%s\n"
                "gcnArchName=%s\n"
                "warpSize=%d\n"
                "multiProcessorCount=%d\n"
                "maxThreadsPerBlock=%d\n"
                "sharedMemPerBlock=%zu\n"
                "sharedMemPerMultiprocessor=%zu\n"
                "regsPerBlock=%d\n"
                "memoryClockRateKHz=%d\n"
                "memoryBusWidthBits=%d\n"
                "totalGlobalMemGiB=%.2f\n"
                "freeGlobalMemGiB=%.2f\n"
                "hipRuntimeVersion=%d\n"
                "hipDriverVersion=%d",
                prop.name, prop.gcnArchName, prop.warpSize, prop.multiProcessorCount,
                prop.maxThreadsPerBlock, prop.sharedMemPerBlock, prop.sharedMemPerMultiprocessor,
                prop.regsPerBlock, prop.memoryClockRate, prop.memoryBusWidth,
                double(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0),
                double(free_b) / (1024.0 * 1024.0 * 1024.0), runtime_ver, driver_ver);
  return g_summary;
}

// Build-time facts about what this hipcc can emit for the target arch.
const char* hip_probe_build_features() {
  std::snprintf(g_summary, sizeof(g_summary),
                "targetArch=%s\n"
                "hasWmmaBf16Builtin=%d\n"
                "hasWmmaI8Builtin=%d\n"
                "hasAmdgcnWaveBuiltin=%d\n"
                "sizeof_bfloat16=%zu",
#if defined(__gfx1100__)
                "gfx1100",
#elif defined(__gfx1101__)
                "gfx1101",
#elif defined(__gfx1102__)
                "gfx1102",
#elif defined(__gfx1200__)
                "gfx1200",
#elif defined(__gfx1201__)
                "gfx1201",
#else
                "other",
#endif
                (int)__has_builtin(__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32),
                (int)__has_builtin(__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32),
                (int)__has_builtin(__builtin_amdgcn_wave_barrier), sizeof(hip_bfloat16));
  return g_summary;
}

// Runs a vector add on the GPU and returns 0 when the result is correct.
int hip_probe_vecadd(int n) {
  std::vector<float> h_a(n), h_b(n), h_c(n, 0.f);
  for (int i = 0; i < n; ++i) {
    h_a[i] = float(i % 97) * 0.5f;
    h_b[i] = float(i % 31) * 0.25f;
  }
  float *d_a = nullptr, *d_b = nullptr, *d_c = nullptr;
  if (hipMalloc(&d_a, n * sizeof(float)) != hipSuccess) return 1;
  if (hipMalloc(&d_b, n * sizeof(float)) != hipSuccess) return 2;
  if (hipMalloc(&d_c, n * sizeof(float)) != hipSuccess) return 3;
  hipMemcpy(d_a, h_a.data(), n * sizeof(float), hipMemcpyHostToDevice);
  hipMemcpy(d_b, h_b.data(), n * sizeof(float), hipMemcpyHostToDevice);

  int block = 256;
  int grid = (n + block - 1) / block;
  vecadd_kernel<<<grid, block>>>(d_a, d_b, d_c, n);
  hipError_t err = hipDeviceSynchronize();
  if (err != hipSuccess) return 4;
  hipMemcpy(h_c.data(), d_c, n * sizeof(float), hipMemcpyDeviceToHost);

  int bad = 0;
  for (int i = 0; i < n; ++i) {
    float want = float(i % 97) * 0.5f + float(i % 31) * 0.25f;
    if (h_c[i] != want) ++bad;
  }
  hipFree(d_a);
  hipFree(d_b);
  hipFree(d_c);
  return bad;
}

// Naive bf16 GEMM; returns achieved GFLOP/s, or a negative number on failure.
double hip_probe_gemm_bf16(int m, int n, int k, int iters) {
  hip_bfloat16 *d_a = nullptr, *d_b = nullptr;
  float* d_c = nullptr;
  if (hipMalloc(&d_a, size_t(m) * k * sizeof(hip_bfloat16)) != hipSuccess) return -1;
  if (hipMalloc(&d_b, size_t(k) * n * sizeof(hip_bfloat16)) != hipSuccess) return -2;
  if (hipMalloc(&d_c, size_t(m) * n * sizeof(float)) != hipSuccess) return -3;

  int tn = 256;
  fill_bf16<<<(int(m) * k + tn - 1) / tn, tn>>>(d_a, m * k, 1.f);
  fill_bf16<<<(int(k) * n + tn - 1) / tn, tn>>>(d_b, k * n, 1.f);
  if (hipDeviceSynchronize() != hipSuccess) return -4;

  dim3 block(16, 16);
  dim3 grid((n + 15) / 16, (m + 15) / 16);
  gemm_bf16_naive<<<grid, block>>>(d_a, d_b, d_c, m, n, k);
  hipError_t err = hipDeviceSynchronize();
  if (err != hipSuccess) return -5;

  double t0 = now_ms();
  for (int i = 0; i < iters; ++i) {
    gemm_bf16_naive<<<grid, block>>>(d_a, d_b, d_c, m, n, k);
  }
  err = hipDeviceSynchronize();
  double t1 = now_ms();
  if (err != hipSuccess) return -6;

  hipFree(d_a);
  hipFree(d_b);
  hipFree(d_c);
  double flops = 2.0 * double(m) * double(n) * double(k) * double(iters);
  return flops / ((t1 - t0) / 1000.0) / 1e9;
}

// Null-stream alloc/free round trip, to prove the memory API works.
int hip_probe_alloc(size_t bytes) {
  void* p = nullptr;
  if (hipMalloc(&p, bytes) != hipSuccess) return 1;
  if (hipMemset(p, 0, bytes) != hipSuccess) return 2;
  if (hipFree(p) != hipSuccess) return 3;
  return 0;
}

}  // extern "C"


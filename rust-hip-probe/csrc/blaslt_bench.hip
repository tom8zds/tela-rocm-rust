// hipBLASLt GEMM benchmark for the shapes that matter to a tela port.
// Built standalone with hipcc; complements csrc/wmma_bench.hip (which only measures the
// instruction issue rate). This one runs a real matmul through hipBLASLt.
//
// ################################ READ THIS ################################
// DANGER: on ROCm 10.2 (hipBLASLt 1.5.0) + gfx1100 + Windows, hipBLASLt's heuristic
// selects a kernel that FAILS TO LAUNCH for the large tela layer shapes. The failed
// launch wedges the Windows display driver stack: hipInfo/clinfo hang, the process
// becomes unkillable, and the whole desktop dies until a reboot.
//
// Observed OK   : 4096x4096x4096 (bf16 and int8)
// Observed FATAL: 8192x14336x5376, 8192x28672x5376, 8192x14336x1024, 1024x1024x5376
//
// The guard below therefore refuses any job larger than 4096^3 unless the operator
// explicitly sets BLASLT_BENCH_UNSAFE=1, and says so loudly. Do not lift it on a
// machine you are not prepared to reboot.
// ##########################################################################
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <string>

#define HIP_CHECK(x)                                                       \
  do {                                                                     \
    hipError_t e_ = (x);                                                   \
    if (e_ != hipSuccess) {                                                \
      printf("HIP error %s at %s:%d\n", hipGetErrorString(e_), __FILE__, __LINE__); \
      std::exit(1);                                                        \
    }                                                                      \
  } while (0)

#define LT_CHECK(x)                                                        \
  do {                                                                     \
    hipblasStatus_t s_ = (x);                                              \
    if (s_ != HIPBLAS_STATUS_SUCCESS) {                                    \
      printf("hipBLASLt error %d at %s:%d\n", (int)s_, __FILE__, __LINE__); \
      std::exit(1);                                                        \
    }                                                                      \
  } while (0)

static double now_ms() {
  using clock = std::chrono::steady_clock;
  return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

// Runs one GEMM of the given precision; returns GFLOP/s.
static double bench(int m, int n, int k, bool int8, int iters) {
  const hipDataType ab_type = int8 ? HIP_R_8I : HIP_R_16BF;
  const hipDataType cd_type = int8 ? HIP_R_32I : HIP_R_16BF;
  const hipblasComputeType_t compute =
      int8 ? HIPBLAS_COMPUTE_32I : HIPBLAS_COMPUTE_32F;
  const hipDataType scale_type = int8 ? HIP_R_32I : HIP_R_32F;
  const size_t ab_size = size_t(m) * k * (int8 ? 1 : 2);
  const size_t b_size = size_t(k) * n * (int8 ? 1 : 2);
  const size_t cd_size = size_t(m) * n * (int8 ? 4 : 2);

  void* dA = nullptr;
  void* dB = nullptr;
  void* dC = nullptr;
  void* dD = nullptr;
  HIP_CHECK(hipMalloc(&dA, ab_size));
  HIP_CHECK(hipMalloc(&dB, b_size));
  HIP_CHECK(hipMalloc(&dC, cd_size));
  HIP_CHECK(hipMalloc(&dD, cd_size));
  HIP_CHECK(hipMemset(dA, 1, ab_size));
  HIP_CHECK(hipMemset(dB, 1, b_size));
  HIP_CHECK(hipMemset(dC, 0, cd_size));
  HIP_CHECK(hipMemset(dD, 0, cd_size));

  hipblasLtHandle_t handle = nullptr;
  LT_CHECK(hipblasLtCreate(&handle));

  hipblasLtMatmulDesc_t op = nullptr;
  LT_CHECK(hipblasLtMatmulDescCreate(&op, compute, scale_type));

  hipblasLtMatrixLayout_t Ad = nullptr, Bd = nullptr, Cd = nullptr, Dd = nullptr;
  LT_CHECK(hipblasLtMatrixLayoutCreate(&Ad, ab_type, m, k, k));
  LT_CHECK(hipblasLtMatrixLayoutCreate(&Bd, ab_type, k, n, n));
  LT_CHECK(hipblasLtMatrixLayoutCreate(&Cd, cd_type, m, n, n));
  LT_CHECK(hipblasLtMatrixLayoutCreate(&Dd, cd_type, m, n, n));

  hipblasLtMatmulPreference_t pref = nullptr;
  LT_CHECK(hipblasLtMatmulPreferenceCreate(&pref));
  size_t ws_size = 256ull * 1024 * 1024;
  LT_CHECK(hipblasLtMatmulPreferenceSetAttribute(
      pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_size, sizeof(ws_size)));

  hipblasLtMatmulHeuristicResult_t heur{};
  int returned = 0;
  LT_CHECK(hipblasLtMatmulAlgoGetHeuristic(handle, op, Ad, Bd, Cd, Dd, pref, 1, &heur, &returned));
  if (returned == 0) {
    printf("no algorithm for m=%d n=%d k=%d int8=%d\n", m, n, k, (int)int8);
    return -1;
  }
  ws_size = heur.workspaceSize;
  void* ws = nullptr;
  HIP_CHECK(hipMalloc(&ws, ws_size ? ws_size : 1));

  int alpha_i = 1, beta_i = 0;
  float alpha_f = 1.f, beta_f = 0.f;
  const void* alpha = int8 ? (const void*)&alpha_i : (const void*)&alpha_f;
  const void* beta = int8 ? (const void*)&beta_i : (const void*)&beta_f;

  hipStream_t stream = nullptr;
  HIP_CHECK(hipStreamCreate(&stream));

  auto launch = [&]() {
    return hipblasLtMatmul(handle, op, alpha, dA, Ad, dB, Bd, beta, dC, Cd, dD, Dd,
                           &heur.algo, ws, ws_size, stream);
  };
  LT_CHECK(launch());
  HIP_CHECK(hipStreamSynchronize(stream));

  double t0 = now_ms();
  for (int i = 0; i < iters; ++i) LT_CHECK(launch());
  HIP_CHECK(hipStreamSynchronize(stream));
  double t1 = now_ms();

  double per_ms = (t1 - t0) / iters;
  double gflops = 2.0 * double(m) * double(n) * double(k) / (per_ms / 1000.0) / 1e9;

  hipStreamDestroy(stream);
  hipFree(ws);
  hipblasLtMatmulPreferenceDestroy(pref);
  hipblasLtMatrixLayoutDestroy(Ad);
  hipblasLtMatrixLayoutDestroy(Bd);
  hipblasLtMatrixLayoutDestroy(Cd);
  hipblasLtMatrixLayoutDestroy(Dd);
  hipblasLtMatmulDescDestroy(op);
  hipblasLtDestroy(handle);
  hipFree(dA);
  hipFree(dB);
  hipFree(dC);
  hipFree(dD);
  return gflops;
}

int main(int argc, char** argv) {
  hipDeviceProp_t p{};
  HIP_CHECK(hipGetDeviceProperties(&p, 0));
  printf("device: %s (%s) cu=%d\n", p.name, p.gcnArchName, p.multiProcessorCount);

  int version = 0;
  hipblasLtHandle_t h = nullptr;
  hipblasLtCreate(&h);
  hipblasLtGetVersion(h, &version);
  hipblasLtDestroy(h);
  printf("hipBLASLt version=%d\n\n", version);

  struct Shape { int m, n, k; const char* label; };
  std::vector<Shape> shapes;
  if (argc == 4) {
    shapes.push_back({std::atoi(argv[1]), std::atoi(argv[2]), std::atoi(argv[3]), "argv"});
  } else {
    shapes.push_back({4096, 4096, 4096, "square"});
  }

  // Safety guard: anything larger than 4096^3 has been seen to wedge the Windows
  // display driver on gfx1100 with hipBLASLt 1.5.0 (see the header comment).
  const bool unsafe = getenv("BLASLT_BENCH_UNSAFE") != nullptr;
  for (const auto& s : shapes) {
    const double work = double(s.m) * double(s.n) * double(s.k);
    if (work > 4096.0 * 4096.0 * 4096.0 && !unsafe) {
      printf("REFUSED: %dx%dx%d is larger than 4096^3.\n", s.m, s.n, s.k);
      printf("These shapes wedged this GPU's driver on ROCm 10.2 / hipBLASLt 1.5.0.\n");
      printf("If you really mean it, re-run with BLASLT_BENCH_UNSAFE=1 and be ready to reboot.\n");
      return 2;
    }
  }

  printf("%-16s %10s %10s %10s %10s\n", "shape", "bf16 TF", "int8 TF", "bf16 ms", "int8 ms");
  for (const auto& s : shapes) {
    int iters = 10;
    double f_bf16 = bench(s.m, s.n, s.k, false, iters);
    double f_i8 = bench(s.m, s.n, s.k, true, iters);
    double t_bf16 = 2.0 * s.m * s.n * s.k / (f_bf16 * 1e9) * 1000.0;
    double t_i8 = 2.0 * s.m * s.n * s.k / (f_i8 * 1e9) * 1000.0;
    printf("%-16s %10.1f %10.1f %10.2f %10.2f\n", s.label, f_bf16, f_i8, t_bf16, t_i8);
  }
  return 0;
}


// Only linked on gfx1030. Explicit WMMA requests must fail before touching
// device memory, including diagnostics linked against the same Rust library.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#include <cstdint>

#define REJECT_GEMM(name) \
    extern "C" int hip_convrot_gemm_i8_##name(const void*, const void*, void*, int, int, int) { \
        return int(hipErrorNotSupported); \
    }
REJECT_GEMM(wmma)
REJECT_GEMM(reg)
REJECT_GEMM(lds)
REJECT_GEMM(pipeline)
REJECT_GEMM(pipeline_enqueue)

using Words = int __attribute__((ext_vector_type(4)));
extern "C" int hip_image_gemm_bf16(const Words*, const Words*, const float*, const float*,
                                   __hip_bfloat16*, int, int, int) {
    return int(hipErrorNotSupported);
}

#define VIDEO_INPUTS const int8_t*, const float*, const uint8_t*, const __half*, \
                     const float*, const __hip_bfloat16*, __hip_bfloat16*, int, int, int, int, int
extern "C" int tela_video_wmma(VIDEO_INPUTS) { return int(hipErrorNotSupported); }
extern "C" int tela_video_pipeline(VIDEO_INPUTS) { return int(hipErrorNotSupported); }
extern "C" int tela_video_wide(VIDEO_INPUTS, int) { return int(hipErrorNotSupported); }
extern "C" int tela_video_pack_panels(const uint2*, uint2*, int, int) { return int(hipErrorNotSupported); }
extern "C" int tela_video_pack_scales(unsigned short*, int, int) {
    return int(hipErrorNotSupported);
}

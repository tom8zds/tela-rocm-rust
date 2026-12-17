// Wave32 RDNA3 WMMA issue-rate probe, built standalone with hipcc.
// No weight reads or quantization: these are not production GEMM rates.
#include <hip/hip_runtime.h>
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <vector>

using BF = short __attribute__((ext_vector_type(16)));
using I8 = int __attribute__((ext_vector_type(4)));
using AccF = float __attribute__((ext_vector_type(8)));
using AccI = int __attribute__((ext_vector_type(8)));
constexpr int Blocks=512, Threads=256, Waves=Blocks*Threads/32;
constexpr int Iterations=2048, Unroll=4;
constexpr int OpsPerWmma=2*16*16*16;
static_assert(Iterations%Unroll==0);

// Duplicate the operands across half-waves and publish one independent
// result per wave. Each lane multiplies ones, so each accumulator contains
// exactly 16 * iterations. Integer products and sums remain in range.
template<bool Integer>
__global__ void measure(float* out,int iterations) {
#if defined(__gfx1100__)
    const int lane=threadIdx.x%32;
    const int wave=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    float value=0.f;
    if constexpr (Integer) {
        const I8 ones=I8(0x01010101);
        AccI acc={};
        for(int i=0;i<iterations;i+=Unroll) {
#pragma unroll
            for(int j=0;j<Unroll;++j) acc=__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true,ones,true,ones,acc,false);
        }
        value=float(acc[0]);
    } else {
        const BF ones=BF(short(0x3f80));
        AccF acc={};
        for(int i=0;i<iterations;i+=Unroll) {
#pragma unroll
            for(int j=0;j<Unroll;++j) acc=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(ones,ones,acc);
        }
        value=acc[0];
    }
    if(lane==0) out[wave]=value;
#endif
}

static void check(hipError_t status){
    if(status!=hipSuccess){std::fprintf(stderr,"HIP: %s\n",hipGetErrorString(status));std::exit(1);}
}
int main(){
    hipDeviceProp_t p{};
    check(hipGetDeviceProperties(&p,0));
    std::printf("device: %s (%s) wave=%d reported_clock_MHz=%.1f\n",p.name,p.gcnArchName,p.warpSize,p.clockRate/1000.);
    if(p.warpSize!=32) return 1;
    float* out=nullptr;
    check(hipMalloc(&out,Waves*sizeof(float)));
    hipEvent_t start,stop;
    check(hipEventCreate(&start));check(hipEventCreate(&stop));
    std::array<std::vector<double>,2> rates;
    std::vector<float> result(Waves);
    for(int rep=0;rep<25;++rep){
        for(int j=0;j<2;++j){
            const int mode=(rep+j)%2;
            check(hipMemset(out,0,Waves*sizeof(float)));
            check(hipEventRecord(start,nullptr));
            if(mode) measure<true><<<Blocks,Threads>>>(out,Iterations);
            else measure<false><<<Blocks,Threads>>>(out,Iterations);
            check(hipGetLastError());
            check(hipEventRecord(stop,nullptr));
            check(hipEventSynchronize(stop));
            float ms=0;
            check(hipEventElapsedTime(&ms,start,stop));
            if(!(ms>0.f))return 1;
            check(hipMemcpy(result.data(),out,Waves*sizeof(float),hipMemcpyDeviceToHost));
            for(float value:result) if(value!=16*Iterations){
                std::fprintf(stderr,"mode=%d bad accumulator: %g\n",mode,value);return 1;
            }
            if(rep>=5) rates[mode].push_back(double(Waves)*Iterations*OpsPerWmma/(ms*1e9));
        }
    }
    for(int i=0;i<2;++i){
        auto& values=rates[i];std::sort(values.begin(),values.end());
        std::printf("%s median=%.3f min=%.3f max=%.3f runs=20 verified_waves=%d\n",
                    i?"INT8 TOPS":"BF16 TFLOPS",(values[9]+values[10])/2,values.front(),values.back(),Waves);
    }
    check(hipEventDestroy(start));check(hipEventDestroy(stop));check(hipFree(out));
    return 0;
}

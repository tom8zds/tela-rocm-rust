// H3 joint latent layout for one text-conditioned denoiser evaluation.
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>

namespace {
using BF = __hip_bfloat16;
constexpr int hidden = 5376;
__device__ inline float bf(float v) { return __bfloat162float(__float2bfloat16(v)); }

// clip rows are [t, h/2, w/2, 24*2*2], stream rows are [2, ticks, 32].
__device__ inline int offset(int row, int col, int rows, int width, int channels) {
    if (channels == 32) return col * rows + row;
    const int x = row % (width/2), ty = row / (width/2);
    return (col/4)*rows*4 + (ty*2 + (col/2)%2)*width + x*2 + col%2;
}
__global__ void pack_rows(const float* x, float* out, int rows, int width, int channels, float carry) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=rows*channels) return;
    // A zero width marks already-patched reference rows, not channel-first latents.
    float v = bf(x[width == 0 ? i : offset(i/channels,i%channels,rows,width,channels)]);
    out[i] = channels==32 ? bf(v*bf(carry)) : v;
}
__global__ void to_hidden(const float* src, BF* dst, int count) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<count) dst[i]=__float2bfloat16(src[i]);
}
__global__ void head_input(const BF* x, const BF* norm, const float* affine, float* y) {
    int row=blockIdx.x;
    x+=row*hidden; y+=row*hidden;
    float sq=0.f;
    for(int i=threadIdx.x;i<hidden;i+=32) {
        float v=__bfloat162float(x[i]); sq=fmaf(v,v,sq);
    }
    for(int step=16;step;step/=2) sq+=__shfl_xor_sync(0xffffffffffffffffull,sq,step,32);
    float inv=rsqrtf(sq/hidden+1.e-5f);
    for(int i=threadIdx.x;i<hidden;i+=32){
        float v=bf(__bfloat162float(x[i])*inv*__bfloat162float(norm[i]));
        y[i]=v*(1.f+affine[hidden+i])+affine[i];
    }
}
__global__ void unpack_rows(const float* values,const float* x,float* clean,int rows,int width,int channels,
                            float sigma_v,float sigma_a,float audio_scale) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=rows*channels) return;
    int j=offset(i/channels,i%channels,rows,width,channels);
    float velocity=-bf(values[i]);
    if(channels==32 && audio_scale!=1.f){
        float real=bf(bf(x[j])*bf(sigma_a/fmaxf(sigma_v,1.e-6f)));
        velocity=(1.f-audio_scale)*real+bf(1.f+(audio_scale-1.f)*sigma_a)*velocity;
    }
    clean[j]=x[j]-sigma_v*velocity;
}
}

extern "C" int hip_refiner_linear(const float*,const BF*,const float*,float*,int,int,int);
extern "C" int tela_video_embed(const float* latent,const BF* w,const float* bias,BF* hidden_out,
                                float* packed,float* projected,int rows,int width,int channels,float carry,int tile){
    if (tile <= 0) return int(hipErrorInvalidValue);
    pack_rows<<<(rows*channels+255)/256,256>>>(latent,packed,rows,width,channels,carry);
    int rc=hipGetLastError();
    if(rc) return rc;
    // Pack with the full channel-first geometry. Only the independent
    // projection rows share the smaller FP32 temporary across launches.
    for (int start=0;start<rows;start+=tile) {
        const int count=rows-start<tile?rows-start:tile;
        rc=hip_refiner_linear(packed+start*channels,w,bias,projected,count,hidden,channels);
        if(rc) return rc;
        to_hidden<<<(count*hidden+255)/256,256>>>(projected,hidden_out+start*hidden,count*hidden);
        if((rc=hipGetLastError())) return rc;
    }
    return 0;
}
extern "C" int tela_video_head(const BF* h,const BF* norm,const float* affine,const BF* w,const float* bias,
                               const float* latent,float* clean,float* temp,float* rows_out,
                               int rows,int width,int channels,float sigma_v,float sigma_a,float audio_scale,int tile){
    if (tile <= 0) return int(hipErrorInvalidValue);
    for (int start=0;start<rows;start+=tile) {
        const int count=rows-start<tile?rows-start:tile;
        head_input<<<count,32>>>(h+start*hidden,norm,affine,temp);
        int rc=hipGetLastError();
        if(rc) return rc;
        rc=hip_refiner_linear(temp,w,bias,rows_out+start*channels,count,channels,hidden);
        if(rc) return rc;
    }
    unpack_rows<<<(rows*channels+255)/256,256>>>(rows_out,latent,clean,rows,width,channels,sigma_v,sigma_a,audio_scale);
    return int(hipGetLastError());
}

namespace {
__global__ void euler_update(float* x,const float* pos,const float* neg,int count,
                             float a,float b,float cfg,float gain,unsigned* invalid){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count)return;
    float clean=neg?neg[i]+cfg*(pos[i]-neg[i]):pos[i];
    const float result = (a*x[i]+b*clean)*gain;
    x[i] = result;
    // One sticky flag per request. Never hide nonfinite branch predictions
    // behind a finite fused update or an unobserved preview.
    if (invalid && (!isfinite(pos[i]) || (neg && !isfinite(neg[i])) || !isfinite(result)))
        atomicOr(invalid, 1u);
}
}
extern "C" int tela_video_euler(float* x,const float* pos,const float* neg,int count,
                                float a,float b,float cfg,float gain,unsigned* invalid){
    euler_update<<<(count+255)/256,256>>>(x,pos,neg,count,a,b,cfg,gain,invalid);
    return int(hipGetLastError());
}

namespace {
// Pass the interpolated curves as launch arguments, avoiding a blocking
// upload on every block. Slots 0/1 are video/text, slot 2 uses audio time.
// Optional slot 3 reuses the video weights with a separate clean-reference time.
struct Curves { float video[8], audio[8], reference[8]; };
// Compact image checkpoints contain FP16 linear weights and BF16 biases.
// Decode FP16 through a table from the same safetensors reader as the
// baseline, also matching its handling of subnormals. No new quantization.
template<bool image>
__global__ void video_modulation(Curves curves, const void* weight, const void* bias, const float* half_lut,
                                float* sh1, float* sc1, float* gate1,
                                float* sh2, float* sc2, float* gate2) {
    const int channel = blockIdx.x * blockDim.x + threadIdx.x;
    if (channel >= hidden) return;
    const int slot = image && blockIdx.z == 2 ? 3 : blockIdx.z, part = blockIdx.y;
    const int src = ((slot == 3 ? 0 : slot) * 6 + part) * hidden + channel;
    double value = 0.;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float c = slot == 3 ? curves.reference[i] : slot == 2 ? curves.audio[i] : curves.video[i];
        const int at = src * 8 + i;
        float w;
        if constexpr (image) w = half_lut[static_cast<const unsigned short*>(weight)[at]];
        else w = static_cast<const float*>(weight)[at];
        value += double(c) * double(w);
    }
    float b;
    if constexpr (image) b = __bfloat162float(static_cast<const BF*>(bias)[src]);
    else b = static_cast<const float*>(bias)[src];
    const float result = float(value + double(b));
    const int dst = slot * hidden + channel;
    switch (part) {
        case 0: sh1[dst] = result; break;
        case 1: sc1[dst] = result; break;
        case 2: gate1[dst] = result; break;
        case 3: sh2[dst] = result; break;
        case 4: sc2[dst] = result; break;
        case 5: gate2[dst] = result; break;
    }
}
}
extern "C" int tela_video_modulation(const float* video, const float* audio, const float* reference,
                                      const float* weight,
                                      const float* bias, float* sh1, float* sc1, float* gate1,
                                      float* sh2, float* sc2, float* gate2) {
    Curves curves;
    for (int i = 0; i < 8; ++i) {
        curves.video[i] = video[i];
        curves.audio[i] = audio[i];
        curves.reference[i] = reference ? reference[i] : 0.f;
    }
    video_modulation<false><<<dim3((hidden + 255) / 256, 6, reference ? 4 : 3), 256>>>(
        curves, weight, bias, nullptr, sh1, sc1, gate1, sh2, sc2, gate2);
    return int(hipGetLastError());
}

extern "C" int tela_image_modulation(const float* target, const float* reference,
                                     const void* weight, const void* bias, const float* half_lut,
                                     float* sh1, float* sc1, float* gate1,
                                     float* sh2, float* sc2, float* gate2) {
    Curves curves{};
    for (int i = 0; i < 8; ++i) {
        curves.video[i] = target[i];
        curves.reference[i] = reference ? reference[i] : 0.f;
    }
    video_modulation<true><<<dim3((hidden + 255) / 256, 6, reference ? 3 : 2), 256>>>(
        curves, weight, bias, half_lut, sh1, sc1, gate1, sh2, sc2, gate2);
    return int(hipGetLastError());
}

namespace {
// As for hip_edit_curve, use the exact eight FP64 products and FP32 output.
// Passing the interpolated curve by value keeps it off the transfer queue.
struct HeadCurve { float v[8]; };
__global__ void final_modulation(HeadCurve curve, const float* weight, const float* bias, float* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2 * hidden) return;
    double value = 0.;
#pragma unroll
    for (int j = 0; j < 8; ++j) value += double(curve.v[j]) * double(weight[i * 8 + j]);
    out[i] = float(value + double(bias[i]));
}

__global__ void middle_frame(const float* video, float* preview, int frames, int area) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < area) preview[blockIdx.y * area + i] = video[(blockIdx.y * frames + frames / 2) * area + i];
}
}
extern "C" int tela_video_final_modulation(const float* curve, const float* weight,
                                           const float* bias, float* out) {
    HeadCurve c;
    for (int j = 0; j < 8; ++j) c.v[j] = curve[j];
    final_modulation<<<(2 * hidden + 255) / 256, 256>>>(c, weight, bias, out);
    return int(hipGetLastError());
}
extern "C" int tela_video_middle_frame(const float* video, float* preview, int frames, int area) {
    if (frames < 1 || area < 1 || int64_t(frames) * area > 65535 * 4) return int(hipErrorInvalidValue);
    middle_frame<<<dim3((area + 255) / 256, 24), 256>>>(video, preview, frames, area);
    return int(hipGetLastError());
}

// H3 whole-step cache. Compare the last two full denoised predictions
// after the same CFG expression as Euler. Each element has one writer.
// A second fixed tree replaces device-wide FP64 atomic adds on RDNA.
namespace {
__device__ __forceinline__ void tea_sum(double d, double r, double* out) {
    __shared__ double diff[256], ref[256];
    int i = threadIdx.x;
    diff[i] = d; ref[i] = r;
    __syncthreads();
    for (int width=128; width; width/=2) {
        if (i<width) { diff[i]+=diff[i+width]; ref[i]+=ref[i+width]; }
        __syncthreads();
    }
    if (i==0) { out[0]=diff[0]; out[1]=ref[0]; }
}
template<bool Compare>
__global__ void tea_snapshot(const float* pos, const float* neg, float* prev, float* older,
                             double* partial, int count, float cfg) {
    double diff=0., ref=0.;
    for (size_t i=size_t(blockIdx.x)*256+threadIdx.x; i<size_t(count); i+=gridDim.x*256) {
        const float clean=neg ? neg[i]+cfg*(pos[i]-neg[i]) : pos[i];
        if constexpr (Compare) {
            const double p=prev[i];
            if (older) older[i]=prev[i];
            diff+=fabs(double(clean)-p);
            ref+=fabs(p);
        }
        prev[i]=clean;
    }
    if constexpr (Compare) tea_sum(diff,ref,partial+2*blockIdx.x);
}
__global__ void tea_finish(const double* partial,double* out,int blocks) {
    int i=threadIdx.x;
    tea_sum(i<blocks ? partial[2*i] : 0., i<blocks ? partial[2*i+1] : 0., out);
}
}
extern "C" int tela_video_tea_snapshot(const float* pos,const float* neg,float* prev,float* older,double* stats,
                                        int count,float cfg,int stream_index,int compare) {
    if (!pos || !prev || !stats || prev==pos || prev==neg || count<=0 || !__builtin_isfinite(cfg) || cfg<1.f ||
        (neg!=nullptr)!=(cfg>1.f) || stream_index<0 || stream_index>1 || (compare!=0 && compare!=1))
        return int(hipErrorInvalidValue);
    const int blocks=count>65536 ? 256 : (count-1)/256+1;
    if (!compare) {
        tea_snapshot<false><<<blocks,256>>>(pos,neg,prev,older,nullptr,count,cfg);
    } else {
        tea_snapshot<true><<<blocks,256>>>(pos,neg,prev,older,stats+4,count,cfg);
        const int rc=hipGetLastError();
        if (rc) return rc;
        tea_finish<<<1,256>>>(stats+4,stats+2*stream_index,blocks);
    }
    return int(hipGetLastError());
}

// Tela models/common/sampler.cu uses separate RN multiplies and additions.
// LCM has no previous-latent term. The terminal step copies the prediction
// without consuming noise, then applies the final audio rescaling.
namespace {
__global__ void pika_lcm(float* x, const float* clean, const float* noise,
                         int count, float weight, float sigma, float gain, unsigned* invalid) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count) return;
    float v=clean[i];
    if (noise) {
        // HIP's __fmul_rn + __fadd_rn can still contract on gfx1100.
#pragma clang fp contract(off)
        const float prediction=weight*v;
        const float perturbation=sigma*noise[i];
        v=prediction+perturbation;
    }
    v=__fmul_rn(v,gain);
    x[i]=v;
    if(!isfinite(v)) atomicOr(invalid,1u);
}
}
extern "C" int tela_video_pika_lcm(float* x,const float* clean,const float* noise,
                                    int count,float sigma,float gain,unsigned* invalid) {
    if(!x || !clean || !invalid || count<1 || count>65535*96 || x==clean || x==noise ||
       !(sigma>=0.f && sigma<1.f) || (sigma>0.f)!=(noise!=nullptr) || !(gain==1.f || gain==0.25f))
        return int(hipErrorInvalidValue);
    pika_lcm<<<(count+255)/256,256>>>(x,clean,noise,count,1.f-sigma,sigma,gain,invalid);
    return int(hipGetLastError());
}

// Match Tela plan/cache.cu::forecast_x0_gpu. Both histories contain the
// CFG-combined full predictions. Forecasts must never advance either one.
namespace {
__global__ void forecast(const float* prev,const float* older,float* out,int count,double w1,double w2){
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<count) out[i]=float(w1*double(prev[i])+w2*double(older[i]));
}
}
extern "C" int tela_video_forecast(const float* prev,const float* older,float* out,int count,float alpha){
    if (!prev || !older || !out || out==prev || out==older || count<=0 || !(alpha>=-1.f && alpha<=2.f))
        return int(hipErrorInvalidValue);
    forecast<<<(count-1)/256+1,256>>>(prev,older,out,count,1.+double(alpha),-double(alpha));
    return int(hipGetLastError());
}

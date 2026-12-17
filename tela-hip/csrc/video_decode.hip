// Video VAE. FP16 residual stream, INT8 ConvRot projections, BF16 attention.
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
namespace {
constexpr int D=2048;
__device__ inline float bf(float x) {return __bfloat162float(__float2bfloat16(x));}
__device__ inline float hp(float x) {return __half2float(__float2half_rn(x));}
__device__ inline float sum32(float x){
    for(int d=16;d;d/=2) x+=__shfl_xor_sync(0xffffffffffffffffull,x,d,32);
    return x;
}
// z contains seven contiguous spatiotemporal grids in channel-first order.
__global__ void embed(const float* z,const float* p, __half* x,int cells){
    const int r=blockIdx.x,tid=threadIdx.x;
    const float* mean=p;const float* stddev=p+24;const float* w=p+48;
    const float* bias=w+24*24;const float* emb=bias+24;
    const float* b=emb+D*24;const float* reg=b+D;
    __shared__ float h[24];
    if(r<cells && tid<24){
        float v=bias[tid];
        for(int j=0;j<24;++j) v=fmaf(fmaf(z[j*cells+r],stddev[j],mean[j]),w[tid*24+j],v);
        h[tid]=hp(v);
    }
    __syncthreads();
    for(int j=tid;j<D;j+=256){
        float out=0.f;
        if(r<cells){
            out=b[j];
            for(int c=0;c<24;++c) out=fmaf(h[c],emb[j*24+c],out);
        } else if(r<cells+4) out=reg[(r-cells)*D+j];
        x[r*D+j]=__float2half_rn(out);
    }
}
__global__ void normalize(const __half* x,const float* weight,const float* bias,void* out,int rows){
    int r=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32;
    if(r>=rows)return;
    float mean=0.f;
    if(bias){
        for(int j=lane;j<D;j+=32) mean+=__half2float(x[r*D+j]);
        mean=sum32(mean)/D;
    }
    float ss=0.f;
    for(int j=lane;j<D;j+=32){float d=__half2float(x[r*D+j])-mean;ss=fmaf(d,d,ss);}
    float inv=rsqrtf(sum32(ss)/D+1.e-5f);
    for(int j=lane;j<D;j+=32){
        float v=(__half2float(x[r*D+j])-mean)*inv*weight[j];
        if(bias) static_cast<__half*>(out)[r*D+j]=__float2half_rn(v+bias[j]);
        else static_cast<float*>(out)[r*D+j]=v;
    }
}
__global__ void finish(const int* a,const float* sx,const float* sw,const float* bias,
                       __half* y,const float* residual,int count,int cols,int mode){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count)return;
    int j=i%cols;
    float v=float(a[i])*sx[i/cols]*sw[j]+bf(bias[j]);
    if(mode==0)y[i]=__float2half_rn(bf(v));
    else if(mode==1)y[i]=__float2half_rn(fmaf(bf(v),residual[j],__half2float(y[i])));
    else {
        if(j>=cols/2)return;
        float up=float(a[i+cols/2])*sx[i/cols]*sw[j+cols/2]+bf(bias[j+cols/2]);
        y[(i/cols)*(cols/2)+j]=__float2half_rn(bf(v/(1.f+__expf(-v))*up));
    }
}
__global__ void widen(const __half* x,float* out,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)out[i]=__half2float(x[i]);
}
// Keep 17 frames from the first 5 tokens and 5 from the next 2. Each
// temporal group has three leading padding frames in its decoded patches.
__global__ void pixels(const float* proj,const float* bias,float* out,int h,int w){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=22*h*w*3)return;
    int c=i%3,x=i/3%w,y=i/(3*w)%h,t=i/(3*w*h);
    int f=t+3+(t>=17?3:0);
    int row=(f/4*(h/16)+y/16)*(w/16)+x/16;
    int col=((c*4+f%4)*16+y%16)*16+x%16;
    out[i]=hp(proj[row*3072+col]+bias[col]);
}
}
extern "C" int tela_vd_embed(const float* z,const float* p,__half* x,int cells){
    embed<<<cells+5,256>>>(z,p,x,cells);return int(hipGetLastError());
}
extern "C" int tela_vd_norm(const __half* x,const float* weight,const float* bias,void* out,int rows){
    normalize<<<(rows+3)/4,128>>>(x,weight,bias,out,rows);return int(hipGetLastError());
}
extern "C" int tela_vd_finish(const int* a,const float* sx,const float* sw,const float* bias,__half* y,
                              const float* scale,int m,int n,int mode){
    finish<<<(m*n+255)/256,256>>>(a,sx,sw,bias,y,scale,m*n,n,mode);return int(hipGetLastError());
}
extern "C" int tela_vd_widen(const __half* x,float* out,int n){
    widen<<<(n+255)/256,256>>>(x,out,n);return int(hipGetLastError());
}
extern "C" int tela_vd_pixels(const float* proj,const float* bias,float* out,int h,int w){
    pixels<<<(22*h*w*3+255)/256,256>>>(proj,bias,out,h,w);return int(hipGetLastError());
}

namespace {
// Video VAE INT8 ConvRot. One wave computes 32x64. For SwiGLU it owns
// 32 adjacent gate columns and the corresponding 32 up columns, so that
// all INT32 sums and both FP32 inputs to the activation stay in registers.
using Bytes16 = int __attribute__((ext_vector_type(4)));
using Dot8 = int __attribute__((ext_vector_type(8)));
struct VaePanel { Bytes16 a[128][3], b[128][3]; };
template<int Mode>
__global__ __launch_bounds__(256) void vd_linear(const Bytes16* __restrict__ x,
        const Bytes16* __restrict__ weight, const float* __restrict__ sx,
        const float* __restrict__ sw, const float* __restrict__ bias,
        __half* __restrict__ y, const float* __restrict__ residual,
        int rows, int n, int stride) {
#if defined(__gfx1100__)
    __shared__ VaePanel panels[2];
    const int tid=threadIdx.x, wave=tid/32, lane=tid%16, parity=(tid/16)%2;
    const int r0=blockIdx.y*128, c0=blockIdx.x*128;
    const int row=tid/2, f=tid%2, fr=(wave/2)*32, fc=(wave%2)*64;
    const int col=Mode==2 ? c0/2+(row/64)*32+row%32+((row/32)%2)*(n/2) : c0+row;
    const int a=min(r0+row,rows-1)*stride+f, b=col*stride+f;
    Dot8 acc[2][4]={};
    panels[0].a[row][f]=x[a];
    panels[0].b[row][f]=weight[b];
    __work_group_barrier(__CLK_LOCAL_MEM_FENCE);
    for(int p=0;p<stride;p+=2) {
        const int bank=(p/2)&1, next=min(p+2,stride-2);
        const Bytes16 next_a=x[a+next], next_b=weight[b+next];
#pragma unroll
        for(int h=0;h<2;++h) {
            const Bytes16 a0=panels[bank].a[fr+lane][h], a1=panels[bank].a[fr+16+lane][h];
#pragma unroll
            for(int j=0;j<4;++j) {
                const Bytes16 w=panels[bank].b[fc+lane+16*j][h];
                acc[0][j]=__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true,a0,true,w,acc[0][j],false);
                acc[1][j]=__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true,a1,true,w,acc[1][j],false);
            }
        }
        if(p+2<stride) {
            panels[bank^1].a[row][f]=next_a;
            panels[bank^1].b[row][f]=next_b;
            __work_group_barrier(__CLK_LOCAL_MEM_FENCE);
        }
    }
#pragma unroll
    for(int i=0;i<2;++i) {
#pragma unroll
        for(int u=0;u<8;++u) {
            const int r=r0+fr+16*i+2*u+parity;
            if(r>=rows) continue;
            const float scale=sx[r];
#pragma unroll
            for(int j=0;j<(Mode==2?2:4);++j) {
                const int c=(Mode==2 ? (c0+fc)/2 : c0+fc)+lane+16*j;
                const float v=float(acc[i][j][u])*scale*sw[c]+bf(bias[c]);
                if constexpr (Mode==2) {
                    const float up=float(acc[i][j+2][u])*scale*sw[c+n/2]+bf(bias[c+n/2]);
                    y[r*(n/2)+c]=__float2half_rn(bf(v/(1.f+__expf(-v))*up));
                } else if constexpr (Mode==1) {
                    y[r*n+c]=__float2half_rn(fmaf(bf(v),residual[c],__half2float(y[r*n+c])));
                } else {
                    y[r*n+c]=__float2half_rn(bf(v));
                }
            }
        }
    }
#endif
}
}
extern "C" int tela_vd_linear(const Bytes16* x,const Bytes16* w,const float* sx,const float* sw,
        const float* bias,__half* y,const float* residual,int m,int n,int k,int mode) {
    if(m<1 || m>4*(7*16*16+5) || !((mode==0 && n==6144 && k==2048) ||
        (mode==1 && residual && n==2048 && (k==2048 || k==8192)) ||
        (mode==2 && n==16384 && k==2048))) return int(hipErrorInvalidValue);
    const dim3 grid(n/128,(m+127)/128);
    if(mode==0) vd_linear<0><<<grid,256>>>(x,w,sx,sw,bias,y,residual,m,n,k/16);
    else if(mode==1) vd_linear<1><<<grid,256>>>(x,w,sx,sw,bias,y,residual,m,n,k/16);
    else vd_linear<2><<<grid,256>>>(x,w,sx,sw,bias,y,residual,m,n,k/16);
    return int(hipGetLastError());
}

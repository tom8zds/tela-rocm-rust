// H3 BigVGAN stereo decode. Sequences are [stream, time, channel]. Filter
// layout stays exactly as stored: OIK for convolution, IOK for transpose.
#include <hip/hip_runtime.h>
namespace {
__global__ void denorm(const float* z,const float* mean,const float* stddev,float* y,int ticks){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<64*ticks){int c=i%32; y[i]=fmaf(z[c*2*ticks+i/32],stddev[c],mean[c]);}
}
template<bool Transpose>
__global__ void conv(const float* x,const float* w,const float* bias,const float* residual,float* out,
                     int rows,int in,int channels,int taps,int dilation,int stride){
    __shared__ float a[16][16],b[16][17];
    int i=threadIdx.x,j=threadIdx.y,t=blockIdx.y*16+j,c=blockIdx.x*16+i,s=blockIdx.z;
    int length=rows*stride;
    float value=0.f;
    int pad=Transpose?(taps-stride)/2:dilation*(taps-1)/2;
    for(int tap=0;tap<taps;++tap){
        int r=Transpose?t+pad-tap:t+dilation*tap-pad;
        bool valid=t<length && r>=0 && r<length && r%stride==0;
        r/=stride;
        for(int base=0;base<in;base+=16){
            int k=base+i,oc=blockIdx.x*16+j;
            a[j][i]=valid && k<in ? x[(s*rows+r)*in+k] : 0.f;
            b[j][i]=oc<channels && k<in ? w[(Transpose?k*channels+oc:oc*in+k)*taps+tap] : 0.f;
            __syncthreads();
#pragma unroll
            for(int d=0;d<16;++d)value=fmaf(a[j][d],b[i][d],value);
            __syncthreads();
        }
    }
    if(c<channels && t<length){
        int pos=(s*length+t)*channels+c;
        value+=bias?bias[c]:0.f;
        if(residual)value+=residual[pos];
        if(channels==1)out[t*2+s]=isfinite(value)?fminf(1.f,fmaxf(-1.f,value)):value;
        else out[pos]=value;
    }
}
__global__ void interpolate(const float* x,const float* params,float* up,int rows,int channels){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=4*rows*channels)return;
    int c=i%channels,u=i/channels%(rows*2),s=i/(rows*channels*2);
    float v=0.f;
    for(int tap=1-u%2;tap<12;tap+=2){
        int t=min(rows-1,max(0,(u+5-tap)/2));
        v=fmaf(x[(s*rows+t)*channels+c],params[tap],v);
    }
    v*=2.f;
    float d=sinf(v*expf(params[24+c]));
    up[i]=v+d*d/(expf(params[24+channels+c])+1.e-9f);
}
__global__ void decimate(const float* up,const float* filter,float* out,int rows,int channels){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=2*rows*channels)return;
    int c=i%channels,t=i/channels%rows,s=i/(rows*channels);
    float v=0.f;
    for(int tap=0;tap<12;++tap){
        int u=min(rows*2-1,max(0,2*t-5+tap));
        v=fmaf(up[(s*rows*2+u)*channels+c],filter[12+tap],v);
    }
    out[i]=v;
}
__global__ void average(const float* a,const float* b,const float* c,float* dst,int count){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<count)dst[i]=(a[i]+b[i]+c[i])/3.f;
}
}
extern "C" int tela_audio_denorm(const float* z,const float* mean,const float* stddev,float* y,int ticks){
    denorm<<<(64*ticks+255)/256,256>>>(z,mean,stddev,y,ticks);return int(hipGetLastError());
}
extern "C" int tela_audio_conv(const float* x,const float* w,const float* bias,const float* residual,float* out,
                               int rows,int in,int channels,int taps,int dilation,int stride){
    dim3 grid((channels+15)/16,(rows*stride+15)/16,2),block(16,16);
    if(stride>1)conv<true><<<grid,block>>>(x,w,bias,residual,out,rows,in,channels,taps,dilation,stride);
    else conv<false><<<grid,block>>>(x,w,bias,residual,out,rows,in,channels,taps,dilation,stride);
    return int(hipGetLastError());
}
extern "C" int tela_audio_snake(const float* x,const float* params,float* up,float* out,int rows,int channels){
    interpolate<<<(4*rows*channels+255)/256,256>>>(x,params,up,rows,channels);
    int rc=hipGetLastError();if(rc)return rc;
    decimate<<<(2*rows*channels+255)/256,256>>>(up,params,out,rows,channels);return int(hipGetLastError());
}
extern "C" int tela_audio_avg(const float* a,const float* b,const float* c,float* dst,int n){
    average<<<(n+255)/256,256>>>(a,b,c,dst,n);return int(hipGetLastError());
}

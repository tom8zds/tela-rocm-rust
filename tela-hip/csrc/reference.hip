// Single-frame H3 reference encoding. Inputs are RGB8. Qwen consumes BF16
// activations, the causal image encoder uses FP16 and accumulates in FP32.
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>

namespace {
__device__ __forceinline__ float bf(float x) { return __bfloat162float(__float2bfloat16(x)); }
__device__ __forceinline__ float wave_sum(float x) {
#pragma unroll
  for(int d=16;d;d/=2) x+=__shfl_xor_sync(0xffffffffffffffffull,x,d);
  return x;
}
__device__ __forceinline__ float reduce(float value, float* tmp) {
  const int lane=threadIdx.x%32, wave=threadIdx.x/32;
  value=wave_sum(value);
  if(lane==0) tmp[wave]=value;
  __syncthreads();
  value=wave_sum(lane<8?tmp[lane]:0.f);
  __syncthreads();
  return value;
}

// Pack four adjacent 16x16 patches together in Qwen spatial merger order.
// Stills repeat one frame. Video blocks pack two sampled frames in C,T,H,W order.
__device__ __forceinline__ int2 patch_xy(int row, int gw) {
  int group = row / 4;
  return make_int2(group % (gw/2)*2 + row%2, group / (gw/2)*2 + row/2%2);
}
__global__ void vision_input(const unsigned char* rgb, const unsigned char* second, float* out, int width) {
  int row=blockIdx.x;
  int2 p=patch_xy(row,width/16);
  for(int i=threadIdx.x;i<1536;i+=256) {
    int x=p.x*16+i%16, y=p.y*16+(i/16)%16;
    const auto* frame = (i/256)%2 ? second : rgb;
    out[row*1536+i]=bf((frame[(y*width+x)*3+i/512]/255.f-.5f)*2.f);
  }
}
__global__ void position_add(float* h, const __hip_bfloat16* pos, int gw, int gh) {
  int row=blockIdx.x;
  int2 p=patch_xy(row,gw);
  float u=p.x*47.f/(gw-1), v=p.y*47.f/(gh-1);
  int x=(int)u, y=(int)v;
  float dx=u-x, dy=v-y;
  int x1=min(47,x+1),y1=min(47,y+1);
  for(int i=threadIdx.x;i<1152;i+=256){
    float r=0.f;
#pragma unroll
    for(int j=0;j<4;++j) {
      int idx=((j&2?y1:y)*48+(j&1?x1:x))*1152+i;
      r=bf(r+bf(__bfloat162float(pos[idx])*bf((j&1?dx:1.f-dx)*(j&2?dy:1.f-dy))));
    }
    h[row*1152+i]=bf(h[row*1152+i]+r);
  }
}
__global__ void vision_norm(const float* h,const float* w,const float* b,float* out,int cols) {
  __shared__ float scratch[8];
  h+=blockIdx.x*cols;out+=blockIdx.x*cols;
  float sum=0.f;
  for(int i=threadIdx.x;i<cols;i+=256)sum+=h[i];
  float mean=reduce(sum,scratch)/cols;
  float ss=0.f;
  for(int i=threadIdx.x;i<cols;i+=256){float dv=h[i]-mean;ss+=dv*dv;}
  float inv=rsqrtf(reduce(ss,scratch)/cols+1.e-6f);
  for(int i=threadIdx.x;i<cols;i+=256)out[i]=bf((h[i]-mean)*inv*w[i]+b[i]);
}
__global__ void gelu(float* x,int n,int exact) {
  int i=blockIdx.x*256+threadIdx.x;
  if(i>=n)return;
  float v=x[i];
  float t=exact?erff(v*.70710678118f):tanhf(.7978845608f*v*(1.f+.044715f*v*v));
  x[i]=bf(.5f*v*(1.f+t));
}
__global__ void vision_rope(float* qkv,int gw) {
  int row=blockIdx.x;
  int2 p=patch_xy(row,gw);
  for(int i=threadIdx.x;i<32*36;i+=256){
    int pair=i%36;
    float angle=(pair<18?p.y:p.x)*powf(10000.f,-(pair%18)/18.f);
    float co=cosf(angle),si=sinf(angle);
    float* x=qkv+row*3456+(i/36)*72+pair;
    float a=x[0], b=x[36];
    x[0]=bf(a*co-b*si); x[36]=bf(a*si+b*co);
  }
}
__global__ void vision_attention(const float* qkv,float* out,int rows) {
  const int job=blockIdx.x*4+threadIdx.x/32, lane=threadIdx.x%32;
  const int row=job/16, head=job%16;
  float query[3]={},acc[3]={};
#pragma unroll
  for(int j=0;j<3;++j){int d=j*32+lane;if(d<72)query[j]=qkv[row*3456+head*72+d];}
  float mx=-INFINITY,mass=0.f;
  for(int t=0;t<rows;++t){
    const float* key=qkv+t*3456+1152+head*72;
    float dot=0.f;
#pragma unroll
    for(int j=0;j<3;++j){int d=j*32+lane;if(d<72)dot=fmaf(query[j],key[d],dot);}
    float score=wave_sum(dot)*.1178511302f;
    float next=fmaxf(mx,score),old=__expf(mx-next),prob=__expf(score-next);
    mass=mass*old+prob;mx=next;
#pragma unroll
    for(int j=0;j<3;++j){int d=j*32+lane;if(d<72)acc[j]=acc[j]*old+prob*key[1152+d];}
  }
#pragma unroll
  for(int j=0;j<3;++j){int d=j*32+lane;if(d<72)out[job*72+d]=bf(acc[j]/mass);}
}
} // namespace

extern "C" int hip_ref_vision_input(const unsigned char* rgb,const unsigned char* second,float* out,int w,int h){
  vision_input<<<w*h/256,256>>>(rgb,second,out,w);return hipGetLastError();
}
extern "C" int hip_ref_position(float* h,const __hip_bfloat16* p,int gw,int gh){
  position_add<<<gw*gh,256>>>(h,p,gw,gh);return hipGetLastError();
}
extern "C" int hip_ref_norm(const float* x,const float* w,const float* b,float* y,int m,int k){
  vision_norm<<<m,256>>>(x,w,b,y,k);return hipGetLastError();
}
extern "C" int hip_ref_gelu(float* x,int n,int exact){
  gelu<<<(n+255)/256,256>>>(x,n,exact);return hipGetLastError();
}
extern "C" int hip_ref_vision_attention(float* qkv,float* out,int gw,int gh){
  vision_rope<<<gw*gh,256>>>(qkv,gw);
  auto err=hipGetLastError(); if(err!=hipSuccess)return err;
  vision_attention<<<gw*gh*4,128>>>(qkv,out,gw*gh);return hipGetLastError();
}

namespace {
using F16=__half;
__global__ void encoder_input(const unsigned char* rgb,F16* y,int full_w,int top,int left,int w,int h){
  int i=blockIdx.x*256+threadIdx.x;
  if(i>=w*h*3)return;
  int c=i%3, pixel=i/3;
  float mean=c==0?.485f:c==1?.456f:.406f;
  float stddev=c==0?.229f:c==1?.224f:.225f;
  float raw=rgb[((top+pixel/w)*full_w+left+pixel%w)*3+c]/255.f;
  y[i]=__float2half((raw-mean)/stddev);
}
// NHWC GroupNorm, one group per CTA. Two-pass variance avoids cancellation.
__global__ void group_silu(const F16* x,const float* weight,const float* bias,F16* out,int pixels,int cols){
  __shared__ float tmp[8];
  x += blockIdx.y * pixels * cols;
  out += blockIdx.y * pixels * cols;
  int width=cols/32, start=blockIdx.x*width;
  int count=pixels*width;
  float sum=0.f;
  for(int i=threadIdx.x;i<count;i+=256)sum+=__half2float(x[(i/width)*cols+start+i%width]);
  float mean=reduce(sum,tmp)/count;
  float ss=0.f;
  for(int i=threadIdx.x;i<count;i+=256){
    float delta=__half2float(x[(i/width)*cols+start+i%width])-mean;
    ss=fmaf(delta,delta,ss);
  }
  float inv=rsqrtf(reduce(ss,tmp)/count+1.e-6f);
  for(int i=threadIdx.x;i<count;i+=256){
    int c=start+i%width, idx=(i/width)*cols+c;
    float t=(__half2float(x[idx])-mean)*inv*weight[c]+bias[c];
    out[idx]=__float2half(t/(1.f+__expf(-t)));
  }
}
// With T=1, causal front padding zeros every temporal tap except the last.
// Reorder [out,in,time,y,x] into [out,y,x,in] for contiguous image loads.
__global__ void ref_filter(const F16* w,F16* packed,int cin,int cout,int size,int time){
  int i=blockIdx.x*256+threadIdx.x;
  int area=size*size;
  if(i>=cin*cout*area)return;
  int o=i/(cin*area), c=i%cin, xy=(i/cin)%area;
  packed[i]=w[((o*cin+c)*time+time-1)*area+xy];
}
__device__ __forceinline__ int reflect(int a,int n){return a<0?-a:a<n?a:2*n-2-a;}
__global__ void unfold(const F16* src,F16* packed,int h,int w,int cin,int size,int stride,int start,int count){
  int i=blockIdx.x*256+threadIdx.x;
  int k=size*size*cin;
  if(i>=count*k)return;
  int p=start+i/k, off=i%k, xy=off/cin;
  int pad=stride==1?size/2:0;
  int y=reflect(p/(w/stride)*stride+xy/size-pad,h);
  int x=reflect(p%(w/stride)*stride+xy%size-pad,w);
  packed[i]=src[(y*w+x)*cin+off%cin];
}
__global__ void conv_finish(const float* acc,const float* b,const F16* skip,F16* y,int n,int cols){
  int i=blockIdx.x*256+threadIdx.x;
  if(i<n)y[i]=__float2half(acc[i]+b[i%cols]+(skip?__half2float(skip[i]):0.f));
}
// Blend the two original neighbouring tiles before cropping, as in the H3
// encoder. The decoder has its own independent blending order.
__global__ void write_moments(const F16* tile,const F16* above,const F16* left,F16* canvas,
                            int th,int tw,int full_w,int top,int x0,int oy,int ox,int keep_h,int keep_w){
  int i=blockIdx.x*256+threadIdx.x;
  if(i>=keep_h*keep_w*48)return;
  int r=i/(keep_w*48), c=(i/48)%keep_w, ch=i%48;
  int s=(r*tw+c)*48+ch;
  float a=__half2float(tile[s]);
  if(r<oy){float t=(float)r/oy;a=(1.f-t)*__half2float(above[s+(th-oy)*tw*48])+t*a;}
  if(c<ox){float t=(float)c/ox;a=(1.f-t)*__half2float(left[s+(tw-ox)*48])+t*a;}
  canvas[((top+r)*full_w+x0+c)*48+ch]=__float2half(a);
}
// Philox4x32-10. A fixed posterior seed makes the original features reusable
// across requests. The user's independent seed is applied after cache lookup.
__device__ __forceinline__ float posterior_noise(unsigned int i){
  unsigned int a=i,b=0,c=0,d=0,k0=42,k1=0;
#pragma unroll
  for(int j=0;j<10;++j){
    unsigned long long p=0xD2511F53ull*a,q=0xCD9E8D57ull*c;
    a=(unsigned int)(q>>32)^b^k0; b=(unsigned int)q;
    c=(unsigned int)(p>>32)^d^k1; d=(unsigned int)p;
    k0+=0x9E3779B9u;k1+=0xBB67AE85u;
  }
  float u=(a+.5f)*0x1p-32f, v=(b+.5f)*0x1p-32f;
  return sqrtf(-2.f*logf(u))*cosf(6.28318530718f*v);
}
__global__ void posterior(const F16* moments,const float* params,float* z,int pixels){
  int i=blockIdx.x*256+threadIdx.x;
  if(i>=24*pixels)return;
  int c=i/pixels, j=(i%pixels)*48+c;
  float mean=__half2float(moments[j]);
  float logvar=fminf(20.f,fmaxf(-30.f,__half2float(moments[j+24])));
  float raw=mean+expf(.5f*logvar)*posterior_noise(i);
  z[i]=(raw-params[c])/params[24+c];
}
}
extern "C" int hip_ref_vae_input(const unsigned char* rgb,F16* x,int full_w,int top,int left,int w,int h){
  encoder_input<<<(h*w*3+255)/256,256>>>(rgb,x,full_w,top,left,w,h);return hipGetLastError();
}
extern "C" int hip_ref_group(const F16* x,const float* w,const float* b,F16* y,int pixels,int cols){
  group_silu<<<32,256>>>(x,w,b,y,pixels,cols);return hipGetLastError();
}
extern "C" int hip_ref_filter(const F16* w,F16* packed,int cin,int cout,int size,int time){
  ref_filter<<<(cin*cout*size*size+255)/256,256>>>(w,packed,cin,cout,size,time);return hipGetLastError();
}
extern "C" int hip_ref_unfold(const F16* src,F16* packed,int h,int w,int cin,int size,int stride,int start,int count){
  unfold<<<(count*cin*size*size+255)/256,256>>>(src,packed,h,w,cin,size,stride,start,count);return hipGetLastError();
}
extern "C" int hip_ref_conv_finish(const float* acc,const float* b,const F16* skip,F16* y,int n,int cols){
  conv_finish<<<(n+255)/256,256>>>(acc,b,skip,y,n,cols);return hipGetLastError();
}
extern "C" int hip_ref_stitch(const F16* tile,const F16* above,const F16* left,F16* canvas,int th,int tw,
                              int full_w,int top,int x0,int oy,int ox,int keep_h,int keep_w){
  write_moments<<<(keep_h*keep_w*48+255)/256,256>>>(tile,above,left,canvas,th,tw,full_w,top,x0,oy,ox,keep_h,keep_w);
  return hipGetLastError();
}
extern "C" int hip_ref_posterior(const F16* moments,const float* params,float* z,int pixels){
  posterior<<<(24*pixels+255)/256,256>>>(moments,params,z,pixels);return hipGetLastError();
}
extern "C" int tela_ve_group(const F16* x,const float* w,const float* b,F16* y,int pixels,int cols,int depth){
  group_silu<<<dim3(32,depth),256>>>(x,w,b,y,pixels,cols);return hipGetLastError();
}

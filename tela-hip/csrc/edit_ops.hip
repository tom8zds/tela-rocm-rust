// Reference-conditioned image inference. All sequence tensors here are planar
// [rows, heads * 128] or [rows, width] f32, rounded to BF16 at layer boundaries.
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>

namespace {
__device__ __forceinline__ float bf(float x) { return __bfloat162float(__float2bfloat16(x)); }
__device__ __forceinline__ float sum_wave(float x) {
  for (int delta = 16; delta; delta >>= 1) x += __shfl_xor_sync(0xffffffffffffffffull, x, delta);
  return x;
}

// A wave owns a query head. 64:8 GQA is causal, 56:56 refiner is dense.
__global__ void edit_attention(const float* q, const float* k, const float* v, float* out,
                               int rows, int heads, int kv_heads, int causal) {
  const int lane = threadIdx.x & 31;
  const int job = blockIdx.x * 4 + threadIdx.x / 32;
  if (job >= rows * heads) return;
  const int head = (job % heads) / (heads / kv_heads);
  const int count = causal ? job / heads + 1 : rows;
  const int base = job * 128 + lane * 4;
  float query[4], acc[4] = {};
#pragma unroll
  for (int j=0;j<4;++j) query[j]=q[base+j];
  float maximum=-INFINITY, denom=0.f;
  for (int r=0;r<count;++r) {
    const int off = (r * kv_heads + head) * 128 + lane*4;
    float dot=0.f;
#pragma unroll
    for (int j=0;j<4;++j) dot=fmaf(query[j], k[off+j],dot);
    const float score=sum_wave(dot)*0.08838834764831845f;
    const float next=fmaxf(maximum,score);
    const float old=__expf(maximum-next), p=__expf(score-next);
    denom=denom*old+p;
#pragma unroll
    for (int j=0;j<4;++j) acc[j]=acc[j]*old+p*v[off+j];
    maximum=next;
  }
#pragma unroll
  for (int j=0;j<4;++j) out[base+j]=bf(acc[j]/denom);
}

// RMSNorm, with optional Qwen3-VL 3-axis position rotation. A single wave
// reduces each row. For Q/K the width is 128, with a split at 64 channels.
__global__ void edit_norm(const float* src,const float* w,float* dst,int rows,int cols,float eps,
                          const int* positions,int heads) {
  const int i=blockIdx.x*4+threadIdx.x/32;
  if (i>=rows) return;
  const int lane=threadIdx.x&31;
  src+=(size_t)i*cols; dst+=(size_t)i*cols;
  float sq=0;
  for (int j=lane;j<cols;j+=32) sq=fmaf(src[j],src[j],sq);
  const float inv=rsqrtf(sum_wave(sq)/cols+eps);
  if (!positions) {
    for (int j=lane;j<cols;j+=32) dst[j]=bf(src[j]*inv*w[j]);
  } else {
    for (int j=lane;j<64;j+=32) {
      const int axis=j<60?j%3:0;
      const float angle=positions[(i/heads)*3+axis]/powf(5000000.f,j/64.f);
      const float co=bf(cosf(angle)),si=bf(sinf(angle));
      const float a=bf(src[j]*inv*w[j]),b=bf(src[j+64]*inv*w[j+64]);
      dst[j]=a*co-b*si; dst[j+64]=a*si+b*co;
    }
  }
}

// Mode 0: round. Mode 1: residual. Mode 2: SiLU gate. Mode 3: int8 epilogue.
__global__ void edit_point(const void* a, const float* b, const float* c, float* dst,
                          int n, int cols, int mode) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i>=n) return;
  if(mode==3) { dst[i]=bf((float)((const int*)a)[i]*b[i/cols]*c[i%cols]);return; }
  const float x=((const float*)a)[i];
  dst[i]=bf(mode==0?x:mode==1?x+b[i]:x/(1.f+__expf(-x))*b[i]);
}

// Each thread owns one output value. Both operands are fp32. The 16x16 tile
// keeps accesses contiguous and masks every partial input and output tile.
template<class Out>
__global__ void edit_linear(const float* x,const float* w,const float* bias,Out* dst,int m,int n,int k) {
  __shared__ float a[16][16], b[16][17];
  const int tx=threadIdx.x,ty=threadIdx.y;
  const int row=blockIdx.y*16+ty,col=blockIdx.x*16+tx;
  float sum=0.f;
  for(int t=0;t<k;t+=16) {
    a[ty][tx]=(row<m && t+tx<k)?x[(size_t)row*k+t+tx]:0.f;
    const int o=blockIdx.x*16+ty;
    b[ty][tx]=(o<n && t+tx<k)?w[(size_t)o*k+t+tx]:0.f;
    __syncthreads();
#pragma unroll
    for(int j=0;j<16;++j)sum=fmaf(a[ty][j],b[tx][j],sum);
    __syncthreads();
  }
  if(row<m && col<n) {
    if constexpr (sizeof(Out) == 2) dst[(size_t)row*n+col]=__float2bfloat16(sum+bias[col]);
    else dst[(size_t)row*n+col]=bf(sum+bias[col]);
  }
}
}

extern "C" int hip_edit_attention(const float* q,const float* k,const float* v,float* out,
                                  int rows,int heads,int kv_heads,int causal){
  edit_attention<<<(rows*heads+3)/4,128>>>(q,k,v,out,rows,heads,kv_heads,causal);
  return (int)hipGetLastError();
}
extern "C" int hip_edit_norm(const float* x,const float* w,float* out,int rows,int cols,float eps,
                              const int* positions,int heads){
  edit_norm<<<(rows+3)/4,128>>>(x,w,out,rows,cols,eps,positions,heads);
  return (int)hipGetLastError();
}
extern "C" int hip_edit_point(const void* a,const float* b,const float* c,float* out,int n,int cols,int mode){
  edit_point<<<(n+255)/256,256>>>(a,b,c,out,n,cols,mode);
  return (int)hipGetLastError();
}
extern "C" int hip_edit_linear(const float* x,const float* w,const float* bias,float* dst,int m,int n,int k){
  edit_linear<<<dim3((n+15)/16,(m+15)/16),dim3(16,16)>>>(x,w,bias,dst,m,n,k);
  return (int)hipGetLastError();
}

// Full-precision H3 refiner weights are BF16. Accumulate in float without
// converting the checkpoint to an int8 or fp16 weight format.
__global__ void refiner_linear(const float* x, const __hip_bfloat16* w, const float* bias,
                               float* dst, int m, int n, int k) {
  __shared__ float a[16][16], b[16][17];
  const int tx=threadIdx.x,ty=threadIdx.y;
  const int row=blockIdx.y*16+ty,col=blockIdx.x*16+tx;
  float sum=0.f;
  for(int t=0;t<k;t+=16) {
    a[ty][tx]=(row<m && t+tx<k)?x[(size_t)row*k+t+tx]:0.f;
    const int o=blockIdx.x*16+ty;
    b[ty][tx]=(o<n && t+tx<k)?__bfloat162float(w[(size_t)o*k+t+tx]):0.f;
    __syncthreads();
#pragma unroll
    for(int j=0;j<16;++j)sum=fmaf(a[ty][j],b[tx][j],sum);
    __syncthreads();
  }
  if(row<m && col<n)dst[(size_t)row*n+col]=bf(sum+(bias?bias[col]:0.f));
}
extern "C" int hip_refiner_linear(const float* x, const __hip_bfloat16* w, const float* bias,
                                    float* dst, int m, int n, int k) {
  refiner_linear<<<dim3((n+15)/16,(m+15)/16),dim3(16,16)>>>(x,w,bias,dst,m,n,k);
  return (int)hipGetLastError();
}

__global__ void split_columns(const float* x,float* dst,int rows,int width,int parts,int index) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i<rows*width) dst[i]=x[(i/width*parts+index)*width+i%width];
}
extern "C" int hip_edit_split(const float* x,float* dst,int rows,int width,int parts,int index){
  split_columns<<<(rows*width+255)/256,256>>>(x,dst,rows,width,parts,index);
  return (int)hipGetLastError();
}

__global__ void modulate_curve(const float* curve,const float* w,const float* b,float* out,int n) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i>=n)return;
  double value=0.;
#pragma unroll
  for(int j=0;j<8;++j) value+=(double)curve[j]*(double)w[i*8+j];
  out[i]=(float)(value+(double)b[i]);
}
extern "C" int hip_edit_curve(const float* curve,const float* w,const float* b,float* out,int n){
  modulate_curve<<<(n+255)/256,256>>>(curve,w,b,out,n);
  return (int)hipGetLastError();
}

__device__ __forceinline__ float read_hidden(float x) { return x; }
__device__ __forceinline__ float read_hidden(__hip_bfloat16 x) { return __bfloat162float(x); }
template<class In>
__global__ void final_norm(const In* x,const float* norm,const float* affine,float* y,int cols,float eps){
  const int row=blockIdx.x;
  x+=(size_t)row*cols;y+=(size_t)row*cols;
  float sq=0.f;
  for(int j=threadIdx.x;j<cols;j+=32)sq=fmaf(read_hidden(x[j]),read_hidden(x[j]),sq);
  const float inv=rsqrtf(sum_wave(sq)/cols+eps);
  for(int j=threadIdx.x;j<cols;j+=32)y[j]=bf((read_hidden(x[j])*inv*norm[j])*(1.f+affine[cols+j])+affine[j]);
}
extern "C" int hip_edit_final_norm(const float* x,const float* norm,const float* affine,float* y,int rows,int cols,float eps){
  final_norm<<<rows,32>>>(x,norm,affine,y,cols,eps);
  return (int)hipGetLastError();
}

__global__ void blend_head(const float* data,const float* factors,float* out,int width){
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i>=width)return;
  float value=data[i];
#pragma unroll
  for(int j=1;j<6;++j) value=fmaf(factors[j],data[j*width+i],value);
  out[i]=value;
}
extern "C" int hip_edit_head(const float* data,const float* factors,float* out,int width){
  blend_head<<<(width+255)/256,256>>>(data,factors,out,width);
  return (int)hipGetLastError();
}

// The entry and exit projections share the original FP32 accumulation and
// rounding points. Only their interface to the 50-block sweep changes.
extern "C" int hip_image_embed(const float* x, const float* w, const float* b,
                                __hip_bfloat16* hidden, int rows) {
  if (rows <= 0 || rows > 65535) return int(hipErrorInvalidValue);
  edit_linear<<<dim3(5376/16, (rows+15)/16), dim3(16,16)>>>(x,w,b,hidden,rows,5376,96);
  return int(hipGetLastError());
}
extern "C" int hip_image_head_norm(const __hip_bfloat16* x, const float* norm,
                                    const float* affine, float* dst, int rows, float eps) {
  if (rows <= 0 || rows > 65535) return int(hipErrorInvalidValue);
  final_norm<<<rows,32>>>(x,norm,affine,dst,5376,eps);
  return int(hipGetLastError());
}

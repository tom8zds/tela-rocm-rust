// H3 audio encoder. Activations [stream, time, channel], checkpoint filters
// [out, in, tap]. All products and accumulators stay in FP32.
#include <hip/hip_runtime.h>

namespace {
// A 32 x 32 output tile. Unlike the decoder, stride advances the input
// position, including the asymmetric end padding for the two stride-5 layers.
__global__ void conv(const float* x, const float* w, const float* bias,
                     const float* residual, float* y, int rows, int in, int out,
                     int taps, int stride, int dilation, int pad) {
    __shared__ float a[32][16], b[32][17];
    const int i = threadIdx.x, j = threadIdx.y, s = blockIdx.z;
    const int t0 = blockIdx.y * 32, c0 = blockIdx.x * 32, length = rows / stride;
    float acc[2][2] = {};
    for (int tap = 0; tap < taps; ++tap) {
        for (int base = 0; base < in; base += 16) {
            const int k = base + i;
#pragma unroll
            for (int p = j; p < 32; p += 16) {
                const int r = (t0 + p) * stride + tap * dilation - pad;
                a[p][i] = k < in && r >= 0 && r < rows ? x[(s * rows + r) * in + k] : 0.f;
                b[p][i] = k < in && c0 + p < out ? w[((c0 + p) * in + k) * taps + tap] : 0.f;
            }
            __syncthreads();
#pragma unroll
            for (int d = 0; d < 16; ++d) {
#pragma unroll
                for (int m = 0; m < 2; ++m)
#pragma unroll
                    for (int n = 0; n < 2; ++n)
                        acc[m][n] = fmaf(a[j + 16 * m][d], b[i + 16 * n][d], acc[m][n]);
            }
            __syncthreads();
        }
    }
#pragma unroll
    for (int m = 0; m < 2; ++m) {
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            const int t = t0 + j + 16 * m, c = c0 + i + 16 * n;
            if (t < length && c < out) {
                const int pos = (s * length + t) * out + c;
                const float v = acc[m][n] + bias[c];
                y[pos] = residual ? v + residual[pos] : v;
            }
        }
    }
}

__global__ void snake(const float* x, const float* alpha, float* y, int count, int width) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < count) {
        const float v = x[i], a = alpha[i % width], sn = sinf(a * v);
        y[i] = fmaf(sn * sn, 1.f / (a + 1.e-9f), v);
    }
}

template<bool Max = false>
__device__ float reduce(float x, float* scratch) {
    const int d = threadIdx.x;
    scratch[d] = x;
    __syncthreads();
    for (int step = 128; step; step /= 2) {
        if (d < step) {
            const float a = scratch[d], b = scratch[d + step];
            scratch[d] = Max ? fmaxf(a, b) : a + b;
        }
        __syncthreads();
    }
    const float result = scratch[0];
    __syncthreads();
    return result;
}

__global__ void norm(const float* x, const float* gamma, const float* beta, float* y, int width) {
    __shared__ float scratch[256];
    const int base = blockIdx.x * width, d = threadIdx.x;
    float sum = 0.f;
    for (int c = d; c < width; c += 256) sum += x[base + c];
    const float mean = reduce(sum, scratch) / width;
    float ss = 0.f;
    for (int c = d; c < width; c += 256) {
        const float v = x[base + c] - mean;
        ss = fmaf(v, v, ss);
    }
    const float scale = rsqrtf(reduce(ss, scratch) / width + 1.e-5f);
    for (int c = d; c < width; c += 256)
        y[base + c] = fmaf((x[base + c] - mean) * scale, gamma[c], beta[c]);
}

// audio_vae_kernels.cu:33-67. One causal prefix per block, with separate
// softmax for each head. Pool across heads and adjacent groups of 8 values.
__global__ void attention(const float* qkv, float* pooled, int steps) {
    extern __shared__ float scores[];
    __shared__ float query[256], scratch[256];
    const int d = threadIdx.x, t = blockIdx.x, start = blockIdx.y * steps;
    float total = 0.f;
    for (int h = 0; h < 8; ++h) {
        const float* head = qkv + start * 6144 + h * 256;
        query[d] = head[t * 6144 + d];
        __syncthreads();
        float peak = -INFINITY;
        for (int j = d; j <= t; j += 256) {
            const float* key = head + j * 6144 + 2048;
            float dot = 0.f;
            for (int k = 0; k < 256; ++k) dot = fmaf(query[k], key[k], dot);
            scores[j] = dot * 0.0625f;
            peak = fmaxf(peak, scores[j]);
        }
        peak = reduce<true>(peak, scratch);
        float denom = 0.f;
        for (int j = d; j <= t; j += 256) {
            scores[j] = expf(scores[j] - peak);
            denom += scores[j];
        }
        denom = reduce(denom, scratch);
        float v = 0.f;
        for (int j = 0; j <= t; ++j)
            v = fmaf(scores[j], head[j * 6144 + 4096 + d], v);
        total += v / denom;
        __syncthreads();
    }
    for (int offset = 4; offset; offset /= 2) total += __shfl_down(total, offset, 8);
    if (d % 8 == 0) pooled[(start + t) * 32 + d / 8] = total / 64.f;
}

__global__ void gate(float* g, const float* up, int count) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < count) {
        const float v = g[i];
        g[i] = 0.5f * v * (1.f + tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v))) * up[i];
    }
}
} // namespace

extern "C" int tela_aenc_conv(const float* x, const float* w, const float* bias,
                             const float* residual, float* y, int rows, int in, int out,
                             int taps, int stride, int dilation, int pad) {
    dim3 grid((out + 31) / 32, (rows / stride + 31) / 32, 2);
    conv<<<grid, dim3(16, 16)>>>(x, w, bias, residual, y, rows, in, out, taps, stride, dilation, pad);
    return int(hipGetLastError());
}
extern "C" int tela_aenc_snake(const float* x, const float* alpha, float* y, int count, int width) {
    snake<<<(count + 255) / 256, 256>>>(x, alpha, y, count, width);
    return int(hipGetLastError());
}
extern "C" int tela_aenc_norm(const float* x, const float* gamma, const float* beta, float* y,
                             int rows, int width) {
    norm<<<rows, 256>>>(x, gamma, beta, y, width);
    return int(hipGetLastError());
}
extern "C" int tela_aenc_attention(const float* qkv, float* pooled, int steps) {
    attention<<<dim3(steps, 2), 256, steps * sizeof(float)>>>(qkv, pooled, steps);
    return int(hipGetLastError());
}
extern "C" int tela_aenc_gate(float* g, const float* up, int count) {
    gate<<<(count + 255) / 256, 256>>>(g, up, count);
    return int(hipGetLastError());
}

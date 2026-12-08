// src/poly/kernels_hc.cu - Qwen4's hyper-connection kernels; see include/strata/poly/kernels_hc.hpp.
#include "strata/poly/kernels_hc.hpp"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace strata::poly {
namespace {

constexpr int HC = kHc4Streams;
constexpr int D = kHc4Embd;
constexpr int LR = kHc4Rank;
constexpr int V4 = D / 4;          // float4 a stream
constexpr int NT = 256;            // threads of the norm blocks: two float4 each

cudaStream_t cs(void* s) { return (cudaStream_t) s; }

void ck(const char* what) {
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float silu(float x) { return x / (1.0f + expf(-x)); }

// sum over the block's NT threads (NT / 32 warps)
__device__ __forceinline__ float block_sum(float v, float* sm) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    __syncthreads();
    if (l == 0) sm[w] = v;
    __syncthreads();
    float t = 0.f;
#pragma unroll
    for (int i = 0; i < NT / 32; ++i) t += sm[i];
    return t;
}

__global__ void init_kernel(const float4* __restrict__ emb, float4* __restrict__ R, int rows) {
    const long i = (long) blockIdx.x * blockDim.x + threadIdx.x;   // (row, s, v)
    if (i >= (long) rows * HC * V4) return;
    const long row = i / (HC * V4);
    R[i] = emb[row * V4 + i % V4];
}

// one block a (row, stream): x -> x * rsqrt(mean(x^2) + eps) * gamma
__global__ void norm_kernel(const float4* __restrict__ R, const float4* __restrict__ gamma, float4* __restrict__ xn,
                            float eps) {
    __shared__ float sm[NT / 32];
    const long base = (long) blockIdx.x * V4;
    const int s = blockIdx.x % HC;
    const float4 a = R[base + threadIdx.x], b = R[base + threadIdx.x + NT];
    float ss = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
    ss = block_sum(ss, sm);
    const float sc = 1.0f / sqrtf(ss / (float) D + eps);
    const float4 ga = gamma[s * V4 + threadIdx.x], gb = gamma[s * V4 + threadIdx.x + NT];
    xn[base + threadIdx.x] = make_float4(a.x * sc * ga.x, a.y * sc * ga.y, a.z * sc * ga.z, a.w * sc * ga.w);
    xn[base + threadIdx.x + NT] = make_float4(b.x * sc * gb.x, b.y * sc * gb.y, b.z * sc * gb.z, b.w * sc * gb.w);
}

__global__ void silu_kernel(const float* __restrict__ t, int t_stride, float* __restrict__ lo, float* __restrict__ inj,
                            int rows) {
    const int cols = inj ? LR + HC : LR;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * cols) return;
    const int row = i / cols, c = i % cols;
    const float v = t[(size_t) row * t_stride + c] * 0.25f;
    if (c < LR) lo[(size_t) row * LR + c] = silu(v);
    else inj[(size_t) row * HC + (c - LR)] = v;
}

__global__ void mix_kernel(const float4* __restrict__ xn, const float4* __restrict__ gate, float4* __restrict__ m,
                           int rows) {
    const long i = (long) blockIdx.x * blockDim.x + threadIdx.x;   // (row, v)
    if (i >= (long) rows * V4) return;
    const long row = i / V4;
    const int v = (int) (i % V4);
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int s = 0; s < HC; ++s) {
        const float4 x = xn[(row * HC + s) * V4 + v], g = gate[(row * HC + s) * V4 + v];
        acc.x += x.x * sigm(g.x);
        acc.y += x.y * sigm(g.y);
        acc.z += x.z * sigm(g.z);
        acc.w += x.w * sigm(g.w);
    }
    m[i] = make_float4(acc.x * 0.25f, acc.y * 0.25f, acc.z * 0.25f, acc.w * 0.25f);
}

__device__ __forceinline__ float4 sum_o(const float4* o, const float4* o2, long at) {
    float4 a = o[at];
    if (o2) {
        const float4 b = o2[at];
        a.x += b.x;
        a.y += b.y;
        a.z += b.z;
        a.w += b.w;
    }
    return a;
}

__device__ __forceinline__ float4 fma_w(float4 r, float4 o, float w) {
    return make_float4(r.x + o.x * w, r.y + o.y * w, r.z + o.z * w, r.w + o.w * w);
}

__global__ void post_kernel(float4* __restrict__ R, const float4* __restrict__ o, const float4* __restrict__ o2,
                            const float* __restrict__ inj, int rows) {
    const long i = (long) blockIdx.x * blockDim.x + threadIdx.x;   // (row, s, v)
    if (i >= (long) rows * HC * V4) return;
    const long rs = i / V4;                  // row * HC + s
    const long row = rs / HC;
    const float w = 2.0f * sigm(inj[rs]);
    R[i] = fma_w(R[i], sum_o(o, o2, row * V4 + i % V4), w);
}

__global__ void post_norm_kernel(float4* __restrict__ R, const float4* __restrict__ o, const float4* __restrict__ o2,
                                 const float* __restrict__ inj, const float4* __restrict__ gamma,
                                 float4* __restrict__ xn, float eps) {
    __shared__ float sm[NT / 32];
    const long base = (long) blockIdx.x * V4;
    const long row = blockIdx.x / HC;
    const int s = blockIdx.x % HC;
    const float w = 2.0f * sigm(inj[blockIdx.x]);
    const float4 a = fma_w(R[base + threadIdx.x], sum_o(o, o2, row * V4 + threadIdx.x), w);
    const float4 b = fma_w(R[base + threadIdx.x + NT], sum_o(o, o2, row * V4 + threadIdx.x + NT), w);
    R[base + threadIdx.x] = a;
    R[base + threadIdx.x + NT] = b;
    float ss = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
    ss = block_sum(ss, sm);
    const float sc = 1.0f / sqrtf(ss / (float) D + eps);
    const float4 ga = gamma[s * V4 + threadIdx.x], gb = gamma[s * V4 + threadIdx.x + NT];
    xn[base + threadIdx.x] = make_float4(a.x * sc * ga.x, a.y * sc * ga.y, a.z * sc * ga.z, a.w * sc * ga.w);
    xn[base + threadIdx.x + NT] = make_float4(b.x * sc * gb.x, b.y * sc * gb.y, b.z * sc * gb.z, b.w * sc * gb.w);
}

__global__ void mean_kernel(const float4* __restrict__ R, float4* __restrict__ y, int rows) {
    const long i = (long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long) rows * V4) return;
    const long row = i / V4;
    const int v = (int) (i % V4);
    float4 a = R[row * HC * V4 + v];
    for (int s = 1; s < HC; ++s) {
        const float4 b = R[(row * HC + s) * V4 + v];
        a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w;
    }
    y[i] = make_float4(a.x * 0.25f, a.y * 0.25f, a.z * 0.25f, a.w * 0.25f);
}

int blocks(long n, int t) { return (int) ((n + t - 1) / t); }

} // namespace

void hc4_init(const float* emb, float* R, int rows, void* st) {
    if (rows <= 0) return;
    init_kernel<<<blocks((long) rows * HC * V4, 256), 256, 0, cs(st)>>>((const float4*) emb, (float4*) R, rows);
    ck("hc4_init");
}

void hc4_norm(const float* R, const float* gamma, float* xn, int rows, float eps, void* st) {
    if (rows <= 0) return;
    norm_kernel<<<rows * HC, NT, 0, cs(st)>>>((const float4*) R, (const float4*) gamma, (float4*) xn, eps);
    ck("hc4_norm");
}

void hc4_silu(const float* t, int t_stride, float* lo, float* inj, int rows, void* st) {
    if (rows <= 0) return;
    silu_kernel<<<blocks((long) rows * (inj ? LR + HC : LR), 256), 256, 0, cs(st)>>>(t, t_stride, lo, inj, rows);
    ck("hc4_silu");
}

void hc4_mix(const float* xn, const float* gate, float* m, int rows, void* st) {
    if (rows <= 0) return;
    mix_kernel<<<blocks((long) rows * V4, 256), 256, 0, cs(st)>>>((const float4*) xn, (const float4*) gate,
                                                                   (float4*) m, rows);
    ck("hc4_mix");
}

void hc4_post(float* R, const float* o, const float* o2, const float* inj, int rows, void* st) {
    if (rows <= 0) return;
    post_kernel<<<blocks((long) rows * HC * V4, 256), 256, 0, cs(st)>>>((float4*) R, (const float4*) o,
                                                                         (const float4*) o2, inj, rows);
    ck("hc4_post");
}

void hc4_post_norm(float* R, const float* o, const float* o2, const float* inj, const float* gamma, float* xn,
                   int rows, float eps, void* st) {
    if (rows <= 0) return;
    post_norm_kernel<<<rows * HC, NT, 0, cs(st)>>>((float4*) R, (const float4*) o, (const float4*) o2, inj,
                                                   (const float4*) gamma, (float4*) xn, eps);
    ck("hc4_post_norm");
}

void hc4_stream_mean(const float* R, float* y, int rows, void* st) {
    if (rows <= 0) return;
    mean_kernel<<<blocks((long) rows * V4, 256), 256, 0, cs(st)>>>((const float4*) R, (float4*) y, rows);
    ck("hc4_stream_mean");
}

} // namespace strata::poly

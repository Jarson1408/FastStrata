// src/poly/kernels_ple.cu - Qwen4's layer-1 PLE block; see include/strata/poly/kernels_ple.hpp for the math.
#include "strata/poly/kernels_ple.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::poly {
namespace {

constexpr int D = kPleEmbd;
constexpr int HC = kPleStreams;
constexpr int W = kPleWidth;
constexpr int V4 = D / 4;     // float4 a stream
constexpr int NT = 256;
constexpr int RING = kPleRing;
constexpr int FUSE_MAX = kPleRing - kPleHist;   // a call of at most this many rows stores its history inside the conv kernel

cudaStream_t cs(void* s) { return (cudaStream_t) s; }

void ck(const char* what) {
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float silu(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float bf_lo(uint32_t u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float bf_hi(uint32_t u) { return __uint_as_float(u & 0xffff0000u); }

// ---------------------------------------------------------------- BF16 products

// y[t][o] for rows <= 8: one warp a weight row, the 8 loads of 16 bytes issued first, x from the cache
template <int ROWS>
__global__ void __launch_bounds__(256) gemv_bf16_kernel(const uint16_t* __restrict__ w, const float* __restrict__ x,
                                                        float* __restrict__ y, int n_out) {
    const int o = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (o >= n_out) return;
    const uint4* wr = (const uint4*) (w + (size_t) o * D);
    uint4 q[D / 256];
#pragma unroll
    for (int it = 0; it < D / 256; ++it) q[it] = __ldg(wr + it * 32 + lane);
    float acc[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) acc[r] = 0.f;
#pragma unroll
    for (int it = 0; it < D / 256; ++it) {
        const int k0 = (it * 32 + lane) * 8;
        const float wf[8] = {bf_lo(q[it].x), bf_hi(q[it].x), bf_lo(q[it].y), bf_hi(q[it].y),
                             bf_lo(q[it].z), bf_hi(q[it].z), bf_lo(q[it].w), bf_hi(q[it].w)};
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const float4 a = __ldg((const float4*) (x + (size_t) r * D + k0));
            const float4 b = __ldg((const float4*) (x + (size_t) r * D + k0 + 4));
            acc[r] += wf[0] * a.x + wf[1] * a.y + wf[2] * a.z + wf[3] * a.w + wf[4] * b.x + wf[5] * b.y + wf[6] * b.z +
                      wf[7] * b.w;
        }
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        float v = acc[r];
        for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
        if (lane == 0) y[(size_t) r * n_out + o] = v;
    }
}

constexpr int BM = 64, BN = 64, BK = 32, PAD = 65;

// 64 tokens x 64 outputs a block, K = 2048 in steps of 32, a 4x4 register tile a thread
__global__ void __launch_bounds__(256) gemm_bf16_kernel(const uint16_t* __restrict__ w, const float* __restrict__ x,
                                                        float* __restrict__ y, int rows, int n_out) {
    __shared__ float As[BK][PAD];
    __shared__ float Bs[BK][PAD];
    const int tid = threadIdx.x;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    const int tx = tid & 15, ty = tid >> 4;
    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.f;
    for (int k0 = 0; k0 < D; k0 += BK) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int idx = tid + j * 256, r = idx >> 3, kq = (idx & 7) * 4;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (m0 + r < rows) v = __ldg((const float4*) (x + (size_t) (m0 + r) * D + k0 + kq));
            As[kq + 0][r] = v.x; As[kq + 1][r] = v.y; As[kq + 2][r] = v.z; As[kq + 3][r] = v.w;
        }
        {
            const int n = tid >> 2, kk = (tid & 3) * 8;
            const uint4 q = __ldg((const uint4*) (w + (size_t) (n0 + n) * D + k0 + kk));
            Bs[kk + 0][n] = bf_lo(q.x); Bs[kk + 1][n] = bf_hi(q.x);
            Bs[kk + 2][n] = bf_lo(q.y); Bs[kk + 3][n] = bf_hi(q.y);
            Bs[kk + 4][n] = bf_lo(q.z); Bs[kk + 5][n] = bf_hi(q.z);
            Bs[kk + 6][n] = bf_lo(q.w); Bs[kk + 7][n] = bf_hi(q.w);
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            float a[4], b[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) a[i] = As[kk][ty + 16 * i];
#pragma unroll
            for (int j = 0; j < 4; ++j) b[j] = Bs[kk][tx + 16 * j];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] += a[i] * b[j];
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int m = m0 + ty + 16 * i;
        if (m >= rows) continue;
#pragma unroll
        for (int j = 0; j < 4; ++j) y[(size_t) m * n_out + n0 + tx + 16 * j] = acc[i][j];
    }
}

// ---------------------------------------------------------------- key/query norms, gate, normalized

// sum of four values over the block
__device__ __forceinline__ void block_sum4(float& a, float& b, float& c, float& d, float* sm) {
    for (int o = 16; o > 0; o >>= 1) {
        a += __shfl_xor_sync(0xffffffffu, a, o);
        b += __shfl_xor_sync(0xffffffffu, b, o);
        c += __shfl_xor_sync(0xffffffffu, c, o);
        d += __shfl_xor_sync(0xffffffffu, d, o);
    }
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    __syncthreads();
    if (l == 0) { sm[w * 4] = a; sm[w * 4 + 1] = b; sm[w * 4 + 2] = c; sm[w * 4 + 3] = d; }
    __syncthreads();
    a = b = c = d = 0.f;
#pragma unroll
    for (int i = 0; i < NT / 32; ++i) { a += sm[i * 4]; b += sm[i * 4 + 1]; c += sm[i * 4 + 2]; d += sm[i * 4 + 3]; }
}

// one block a (row, stream); thread t owns float4 t and t + 256 of the stream's 512
__global__ void __launch_bounds__(NT) gate_norm_kernel(const float4* __restrict__ R, const float4* __restrict__ value,
                                                       float4* __restrict__ key, const float4* __restrict__ gk,
                                                       const float4* __restrict__ gq, const float4* __restrict__ gc,
                                                       float* __restrict__ gate, float eps) {
    __shared__ float sm[NT / 32 * 4];
    const int row = blockIdx.x / HC, s = blockIdx.x % HC;
    const size_t base = (size_t) blockIdx.x * V4;   // (row, stream) float4 index in R and key
    float4 k[2], r[2], v[2];
    float skk = 0.f, srr = 0.f, sd = 0.f, svv = 0.f;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int i = threadIdx.x + h * NT;
        k[h] = key[base + i];
        r[h] = R[base + i];
        v[h] = value[(size_t) row * V4 + i];
        const float4 a = gk[s * V4 + i], b = gq[s * V4 + i];
        skk += k[h].x * k[h].x + k[h].y * k[h].y + k[h].z * k[h].z + k[h].w * k[h].w;
        srr += r[h].x * r[h].x + r[h].y * r[h].y + r[h].z * r[h].z + r[h].w * r[h].w;
        svv += v[h].x * v[h].x + v[h].y * v[h].y + v[h].z * v[h].z + v[h].w * v[h].w;
        sd += (k[h].x * a.x) * (r[h].x * b.x) + (k[h].y * a.y) * (r[h].y * b.y) + (k[h].z * a.z) * (r[h].z * b.z) +
              (k[h].w * a.w) * (r[h].w * b.w);
    }
    block_sum4(skk, srr, sd, svv, sm);
    const float rk = 1.0f / sqrtf(skk / (float) D + eps);
    const float rq = 1.0f / sqrtf(srr / (float) D + eps);
    const float sc = rk * rq * sd / sqrtf((float) D);
    const float mag = sqrtf(fmaxf(fabsf(sc), 1e-6f));
    const float sg = sc > 0.f ? 1.f : (sc < 0.f ? -1.f : 0.f);
    const float g = sigm(sg * mag);
    const float rg = 1.0f / sqrtf(g * g * svv / (float) D + eps);   // rms of gated = g * rms(value) (g > 0)
    if (threadIdx.x == 0) gate[blockIdx.x] = g;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int i = threadIdx.x + h * NT;
        const float4 c = gc[s * V4 + i];
        const float t = g * rg;
        key[base + i] = make_float4(v[h].x * t * c.x, v[h].y * t * c.y, v[h].z * t * c.z, v[h].w * t * c.w);
    }
}

// ---------------------------------------------------------------- conv, silu, residual, history

__device__ __forceinline__ float h2f(uint32_t bits) { return __half2float(__ushort_as_half((unsigned short) bits)); }

// grid (8, rows), 256 threads: thread owns 4 consecutive channels c0..c0+3 (inside one stream)
__global__ void __launch_bounds__(NT) conv_kernel(float* __restrict__ R, const float* __restrict__ value,
                                                  const float* __restrict__ gate, const float* __restrict__ nrm,
                                                  float* __restrict__ ring, const uint16_t* __restrict__ cw,
                                                  long long pos0, const long long* __restrict__ pos_dev, int store) {
    if (pos_dev) pos0 = *pos_dev;
    const int row = blockIdx.y;
    const int c0 = (blockIdx.x * NT + threadIdx.x) * 4;
    const int s = c0 / D, d = c0 % D;
    const long long p = pos0 + row;
    // weights of the four channels: [c][k] contiguous, 16 halves
    const uint4 w0 = __ldg((const uint4*) (cw + (size_t) c0 * kPleKernel));
    const uint4 w1 = __ldg((const uint4*) (cw + (size_t) c0 * kPleKernel + 8));
    const uint32_t wu[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};   // two halves each: index (2u, 2u+1)
    float conv[4] = {0.f, 0.f, 0.f, 0.f};
    float4 own = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int k = 0; k < kPleKernel; ++k) {
        const long long q = p - (long long) (kPleKernel - 1 - k) * kPleDilation;
        float4 x = make_float4(0.f, 0.f, 0.f, 0.f);
        if (q >= 0) {
            const float* src = q >= pos0 ? nrm + (size_t) (q - pos0) * W : ring + (size_t) (q % RING) * W;
            x = *(const float4*) (src + c0);
        }
        if (k == kPleKernel - 1) own = x;
        const float xv[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int hi = j * kPleKernel + k;   // half index of channel j, tap k
            const uint32_t u = wu[hi >> 1];
            conv[j] += h2f((hi & 1) ? (u >> 16) : (u & 0xffffu)) * xv[j];
        }
    }
    const float g = gate[(size_t) row * HC + s];
    const float4 v = *(const float4*) (value + (size_t) row * D + d);
    float4 r = *(float4*) (R + (size_t) row * W + c0);
    r.x += v.x * g + silu(conv[0]);
    r.y += v.y * g + silu(conv[1]);
    r.z += v.z * g + silu(conv[2]);
    r.w += v.w * g + silu(conv[3]);
    *(float4*) (R + (size_t) row * W + c0) = r;
    if (store) *(float4*) (ring + (size_t) (p % RING) * W + c0) = own;
}

// the last min(rows, RING) normalized rows into their slots (calls too long for the fused store)
__global__ void __launch_bounds__(NT) store_kernel(const float* __restrict__ nrm, float* __restrict__ ring, long long pos0,
                                                   const long long* __restrict__ pos_dev, int rows) {
    if (pos_dev) pos0 = *pos_dev;
    const int m = rows < RING ? rows : RING;
    const int row = rows - m + blockIdx.x;
    const long long p = pos0 + row;
    for (int i = threadIdx.x; i < W / 4; i += NT)
        ((float4*) (ring + (size_t) (p % RING) * W))[i] = ((const float4*) (nrm + (size_t) row * W))[i];
}

__global__ void zero_kernel(float4* p, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] = make_float4(0.f, 0.f, 0.f, 0.f);
}

} // namespace

void ple_proj_bf16(const uint16_t* Wt, const float* x, float* y, int rows, int n_out, void* stream) {
    if (rows <= 0) return;
    if (n_out % 64) throw std::runtime_error("ple_proj_bf16: n_out must be a multiple of 64");
    cudaStream_t s = cs(stream);
    if (rows <= 8) {
        const int blocks = n_out / 8;
        switch (rows) {
            case 1: gemv_bf16_kernel<1><<<blocks, 256, 0, s>>>(Wt, x, y, n_out); break;
            case 2: gemv_bf16_kernel<2><<<blocks, 256, 0, s>>>(Wt, x, y, n_out); break;
            case 3: gemv_bf16_kernel<3><<<blocks, 256, 0, s>>>(Wt, x, y, n_out); break;
            case 4: gemv_bf16_kernel<4><<<blocks, 256, 0, s>>>(Wt, x, y, n_out); break;
            case 5: gemv_bf16_kernel<5><<<blocks, 256, 0, s>>>(Wt, x, y, n_out); break;
            case 6: gemv_bf16_kernel<6><<<blocks, 256, 0, s>>>(Wt, x, y, n_out); break;
            case 7: gemv_bf16_kernel<7><<<blocks, 256, 0, s>>>(Wt, x, y, n_out); break;
            default: gemv_bf16_kernel<8><<<blocks, 256, 0, s>>>(Wt, x, y, n_out); break;
        }
    } else {
        gemm_bf16_kernel<<<dim3(n_out / BN, (rows + BM - 1) / BM), 256, 0, s>>>(Wt, x, y, rows, n_out);
    }
    ck("ple_proj_bf16");
}

void ple_gate_norm(const float* R, const float* value, float* key_io, const float* norm_key, const float* norm_query,
                   const float* norm_conv, float* gate, int rows, float eps, void* stream) {
    if (rows <= 0) return;
    gate_norm_kernel<<<rows * HC, NT, 0, cs(stream)>>>((const float4*) R, (const float4*) value, (float4*) key_io,
                                                       (const float4*) norm_key, (const float4*) norm_query,
                                                       (const float4*) norm_conv, gate, eps);
    ck("ple_gate_norm");
}

void ple_conv_update(float* R, const float* value, const float* gate, const float* nrm, float* ring,
                     const uint16_t* conv1d, int64_t pos0, const int64_t* pos_dev, int rows, void* stream) {
    if (rows <= 0) return;
    const bool fused = rows <= FUSE_MAX;
    conv_kernel<<<dim3(W / 4 / NT, rows), NT, 0, cs(stream)>>>(R, value, gate, nrm, ring, conv1d, (long long) pos0,
                                                               (const long long*) pos_dev, fused ? 1 : 0);
    ck("ple_conv_update");
    if (!fused) {
        store_kernel<<<rows < RING ? rows : RING, NT, 0, cs(stream)>>>(nrm, ring, (long long) pos0,
                                                                       (const long long*) pos_dev, rows);
        ck("ple_history_store");
    }
}

void ple_block(const PleWeights& w, const PleScratch& sc, const float* emb, float* R, float* ring, int64_t pos0,
               const int64_t* pos_dev, int rows, float eps, void* stream) {
    ple_proj_bf16(w.key, emb, sc.key, rows, W, stream);
    ple_proj_bf16(w.value, emb, sc.value, rows, D, stream);
    ple_gate_norm(R, sc.value, sc.key, w.norm_key, w.norm_query, w.norm_conv, sc.gate, rows, eps, stream);
    ple_conv_update(R, sc.value, sc.gate, sc.key, ring, w.conv1d, pos0, pos_dev, rows, stream);
}

size_t ple_history_bytes() { return (size_t) kPleRing * W * sizeof(float); }
size_t ple_snapshot_bytes() { return (size_t) kPleHist * W * sizeof(float); }

void ple_history_clear(float* ring, void* stream) {
    const size_t n = (size_t) kPleRing * W / 4;
    zero_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, cs(stream)>>>((float4*) ring, n);
    ck("ple_history_clear");
}

void ple_history_save(const float* ring, int64_t pos, void* host_dst, void* stream) {
    cudaStream_t s = cs(stream);
    float* dst = (float*) host_dst;
    for (int i = 0; i < kPleHist; ++i) {
        const int64_t q = pos - kPleHist + i;
        float* d = dst + (size_t) i * W;
        if (q < 0) { std::memset(d, 0, (size_t) W * sizeof(float)); continue; }
        cudaMemcpyAsync(d, ring + (size_t) (q % kPleRing) * W, (size_t) W * sizeof(float), cudaMemcpyDeviceToHost, s);
    }
    cudaStreamSynchronize(s);
    ck("ple_history_save");
}

void ple_history_load(float* ring, int64_t pos, const void* host_src, void* stream) {
    cudaStream_t s = cs(stream);
    const float* src = (const float*) host_src;
    for (int i = 0; i < kPleHist; ++i) {
        const int64_t q = pos - kPleHist + i;
        if (q < 0) continue;   // never read: positions < 0 are zero by rule
        cudaMemcpyAsync(ring + (size_t) (q % kPleRing) * W, src + (size_t) i * W, (size_t) W * sizeof(float),
                        cudaMemcpyHostToDevice, s);
    }
    cudaStreamSynchronize(s);
    ck("ple_history_load");
}

} // namespace strata::poly

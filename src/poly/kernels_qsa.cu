// src/poly/kernels_qsa.cu - Qwen4's QSA indexer and sparse attention; see include/strata/poly/kernels_qsa.hpp.
//
// Reference: llama.cpp mainline (ggml-org), src/models/qwen4exp.cpp and src/llama-memory-hybrid-idx.cpp.
//  - build_qsa_sel (qwen4exp.cpp L821-956): k_raw = index_k_proj * m, cached per cell (L839-843, cache type = the K
//    cache type, fp16 by default: the raw key is ROUNDED to fp16, neither normed nor roped).  A block = 4 cells in
//    sequence order (indexer_kpool_by_order); only complete blocks are pooled.  pooled = (s0 + s1 + s2 + s3) * 1/4
//    over the fp16 raw rows read back as float (L853-861), RMS norm with index_k_norm (L862), rope with the layer's
//    rope params (IMRoPE, n_rot 64 of 128, base 1e7) at the M-RoPE position (p, p, p, p) of the block's FIRST member
//    (set_input_kpool L877-886), stored in the row of the LAST member as the cache type (fp16) (L867-871).
//  - query: q = index_q_proj * m, [128, 4, n], per-head RMS norm with index_q_norm, rope at the token's position
//    (L873-878).  Score of a block = sum_h relu(q_h . pooled) * (1 / sqrt(128)) (L880-883, ggml_lightning_indexer,
//    ggml-cpu ops.cpp: dots in float, heads summed in order, + the visibility mask 0 / -inf).
//  - visibility (fill_mask, hybrid-idx.cpp L938-958): the token of rank r sees the first (r + 1) / 4 blocks; its tail
//    is (r + 1) % 4 cells ranks r, r-1, ... (L968-993).  top_k over min(n_pool, 512) blocks (L885): when a token sees
//    512 blocks or fewer every one of them is live, and with its tail that is every cell 0..r: exactly dense.  Dead
//    picks (-inf scores) are dropped (L930-950).  ggml_top_k's order among equal scores is unspecified; here ties go
//    to the lower block, as idx_select() does for GLM.
//  - attention (build_attn_qsa L959-1013, build_layer_attn L1015+): the selection is a 0 / -inf mask over the cells,
//    kq_scale = 1/sqrt(256) (f_attention_scale unset), softmax over the unmasked cells, all 16 heads share the
//    selection, GQA head h -> KV head h / 8.  The sigmoid gate and attn_output are after (not here).
// Where the spec (2026-12-04-qwen4-engine-spec.md 1.4) said "ties lowest index, rope at the position of the first
// member, score unscaled" it agrees; its "kpool-1 raw keys" tail is not enough for speculative rollback: here a ring.
#include "strata/poly/kernels_qsa.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace strata::poly {
namespace {

#define NEG_INF __int_as_float(0xff800000)
constexpr int WARP = 32;
constexpr int D = kQsaIdxDim;
constexpr int NH = kQsaIdxHeads;
constexpr int TILE = 128;           // cells a tile of the attention kernel
constexpr int SELECT_THREADS = 512;
constexpr int WORK_ROW = 16 + 8 * kQsaHeadDim;   // m[8], l[8], o[8][256] of a (token, KV head, split)

cudaStream_t cs(void* s) { return (cudaStream_t) s; }

void ck(const char* what) {
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int o = WARP / 2; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o, WARP);
    return x;
}

// ---- KV row readers: copied from kernels.cu (anonymous namespace there: HalfRows, Q8Rows, Q4Rows only; the nibble order of Q4Rows::four() is spelled out there),
// only four() and one() ----

struct HalfRows {
    const half* p;
    size_t width;
    __device__ __forceinline__ void four(long long row, size_t col, float* x) const {
        const unsigned long long bits = *reinterpret_cast<const unsigned long long*>(p + size_t(row) * width + col);
#pragma unroll
        for (int j = 0; j < 4; ++j) x[j] = __half2float(__ushort_as_half((unsigned short) (bits >> 16 * j)));
    }
};

struct Q8Rows {
    const uint8_t* p;
    size_t width;
    __device__ __forceinline__ const uint8_t* base(long long row) const { return p + size_t(row) * (width + width / 16); }
    __device__ __forceinline__ void four(long long row, size_t col, float* x) const {
        const uint8_t* r = base(row);
        const unsigned bits = *reinterpret_cast<const unsigned*>(r + col);
        const float d = __half2float(reinterpret_cast<const half*>(r + width)[col / 32]);
#pragma unroll
        for (int j = 0; j < 4; ++j) x[j] = d * float((signed char) (bits >> 8 * j));
    }
};

struct Q4Rows {
    const uint8_t* p;
    size_t width;
    __device__ __forceinline__ const uint8_t* base(long long row) const {
        return p + size_t(row) * (width / 2 + width / 16);
    }
    __device__ __forceinline__ float scale(const uint8_t* r, size_t col) const {
        return __half2float(reinterpret_cast<const half*>(r + width / 2)[col / 32]);
    }
    __device__ __forceinline__ void four(long long row, size_t col, float* x) const {
        const uint8_t* r = base(row);
        const unsigned w = *reinterpret_cast<const unsigned*>(r + col / 8 * 4) >> (col % 8 ? 8 : 0);
        const float d = scale(r, col);
        x[0] = d * float(int(w & 15) - 8);
        x[1] = d * float(int(w >> 16 & 15) - 8);
        x[2] = d * float(int(w >> 4 & 15) - 8);
        x[3] = d * float(int(w >> 20 & 15) - 8);
    }
};

// --kv-stream: a reader of the rows a cell has in the ring (the newest cells) or, below `lo`, in the staging caches at the
// place its block got (QsaStream).  Reads the same bytes, in the same layout, as the whole cache would give.
template <class R>
struct StreamRows {
    R ring, stg;
    const int32_t* slot;
    long long lo;
    int rr;
    __device__ __forceinline__ void four(long long cell, size_t col, float* x) const {
        if (cell >= lo) ring.four(cell % rr, col, x);
        else stg.four(long long(slot[cell >> 2]) * kQsaPool + (cell & 3), col, x);
    }
};

// ---- the indexer cache ----

__device__ __forceinline__ float round_half(float x) { return __half2float(__float2half(x)); }

// One block of 128 threads, thread d one of the 128 values: x -> rms_norm(x) * w, then rope of the first n_rot
// values (neox pairs j and j + n_rot / 2) at position p.  Same arithmetic as head_norm_rope_kernel of kernels.cu.
__device__ __forceinline__ float norm_rope128(float x, const float* __restrict__ w, float eps, float freq_base,
                                              long long p, int n_rot, float* y, float* part) {
    const int d = threadIdx.x;
    float ss = warp_sum(x * x);
    if ((d & 31) == 0) part[d >> 5] = ss;
    __syncthreads();
    ss = part[0] + part[1] + part[2] + part[3];
    const float sc = 1.0f / sqrtf(ss / float(D) + eps);
    y[d] = x * sc * w[d];
    __syncthreads();
    if (d >= n_rot) return y[d];
    const int half_rot = n_rot / 2;
    const int j = d < half_rot ? d : d - half_rot;
    // the angle: p * base^(-2j/n_rot) in double and reduced to [-pi, pi] there (a float product is off by ~1e-3 rad at
    // position 8000, llama.cpp's float rope has that error too; sincos of a double is a slow path at large angles)
    const double th = double(p) * pow(double(freq_base), -2.0 * j / double(n_rot));
    const double turns = rint(th * 0.15915494309189535);
    float sn, cn;
    sincosf(float(fma(-turns, 6.283185307179586, th)), &sn, &cn);
    const float x0 = y[j], x1 = y[j + half_rot], c = cn, s = sn;
    return d < half_rot ? x0 * c - x1 * s : x0 * s + x1 * c;
}

// One block a pooled key: block b = b_lo + blockIdx.x.  Members at positions q < pos come from the ring.
__global__ void __launch_bounds__(D)
    qsa_pool_kernel(const float* __restrict__ kraw, const float* __restrict__ ring, int ring_rows, void* pool,
                    bool f32, const float* __restrict__ k_norm, float eps, float freq_base, int n_rot,
                    long long pos, long long b_lo) {
    __shared__ float y[D], part[4];
    const long long b = b_lo + blockIdx.x;
    const int d = threadIdx.x;
    float m[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const long long q = b * 4 + i;
        const float v = q >= pos ? kraw[size_t(q - pos) * D + d] : ring[size_t(q % ring_rows) * D + d];
        m[i] = f32 ? v : round_half(v);   // the rounding applies to a raw key before it is cached
    }
    float x = ((m[0] + m[1]) + m[2]) + m[3];
    x = x * 0.25f;
    const float o = norm_rope128(x, k_norm, eps, freq_base, b * 4, n_rot, y, part);
    if (f32) reinterpret_cast<float*>(pool)[size_t(b) * D + d] = o;
    else reinterpret_cast<half*>(pool)[size_t(b) * D + d] = __float2half(o);
}

__global__ void qsa_ring_kernel(const float* __restrict__ kraw, float* __restrict__ ring, int ring_rows, bool f32,
                                long long pos, int n, int n_w) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_w * D) return;
    const long long p = pos + n - n_w + i / D;
    const float v = kraw[size_t(p - pos) * D + i % D];
    ring[size_t(p % ring_rows) * D + i % D] = f32 ? v : round_half(v);
}

__global__ void __launch_bounds__(D)
    qsa_query_kernel(const float* __restrict__ qraw, const float* __restrict__ q_norm, float* __restrict__ qidx,
                     float eps, float freq_base, int n_rot, long long pos) {
    __shared__ float y[D], part[4];
    const int t = blockIdx.x / NH;   // one block a (token, head)
    const size_t at = size_t(blockIdx.x) * D + threadIdx.x;
    qidx[at] = norm_rope128(qraw[at], q_norm, eps, freq_base, pos + t, n_rot, y, part);
}

// ---- scoring and selection ----

// v[0..7] summed over the 32 lanes in 9 shuffles (a plain butterfly of 8 values takes 40): the sum of value k is
// returned in every lane whose bits (4, 3, 2) spell k.
__device__ __forceinline__ float reduce8(const float* v, int l) {
    const bool h4 = l & 16, h3 = l & 8, h2 = l & 4;
    float a[4], b[2];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float send = h4 ? v[k] : v[k + 4], keep = h4 ? v[k + 4] : v[k];
        a[k] = keep + __shfl_xor_sync(0xffffffffu, send, 16);
    }
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const float send = h3 ? a[k] : a[k + 2], keep = h3 ? a[k + 2] : a[k];
        b[k] = keep + __shfl_xor_sync(0xffffffffu, send, 8);
    }
    const float send = h2 ? b[0] : b[1], keep = h2 ? b[1] : b[0];
    float c = keep + __shfl_xor_sync(0xffffffffu, send, 4);
    c += __shfl_xor_sync(0xffffffffu, c, 2);
    c += __shfl_xor_sync(0xffffffffu, c, 1);
    return c;
}

// A block = 8 warps = 8 consecutive tokens (warp w: row blockIdx.y * 8 + w) and 128 pooled blocks (blockIdx.x).  The
// pooled keys go through shared memory TB at a time, so a key is read from the card once for 8 tokens; a warp takes
// its token's keys two at a time (lane l holds values 4l..4l+3 of the token's four head queries).  Tokens that see
// 512 blocks or fewer are skipped.
template <bool F32>
__global__ void __launch_bounds__(256)
    qsa_score_kernel(const float* __restrict__ qidx, const void* pool, float* __restrict__ score, int score_stride,
                     long long pos, int t0, int rows, float wscale) {
    constexpr int BB = F32 ? 4 * D : 2 * D, TB = 32;   // bytes a pooled key, keys a tile
    __shared__ __align__(16) uint8_t tile[TB * BB];
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    const int row = blockIdx.y * 8 + w, t = t0 + row;
    const int nv = row < rows ? int((pos + t + 1) / kQsaPool) : 0;
    const bool act = nv > kQsaTopBlocks;
    const int nv_max = int((pos + t0 + min(int(blockIdx.y) * 8 + 7, rows - 1) + 1) / kQsaPool);
    float qh[NH][4];
    if (act) {
#pragma unroll
        for (int h = 0; h < NH; ++h) {
            const float4 v = *reinterpret_cast<const float4*>(qidx + (size_t(t) * NH + h) * D + l * 4);
            qh[h][0] = v.x, qh[h][1] = v.y, qh[h][2] = v.z, qh[h][3] = v.w;
        }
    }
    float* out = score + size_t(row) * score_stride;
    const int b0 = blockIdx.x * 128, b1 = min(b0 + 128, nv_max);
    for (int tb = b0; tb < b1; tb += TB) {
        const int nb = min(TB, b1 - tb);
        for (int i = threadIdx.x; i < nb * BB / 16; i += 256)
            reinterpret_cast<uint4*>(tile)[i] = reinterpret_cast<const uint4*>(pool)[size_t(tb) * BB / 16 + i];
        __syncthreads();
        if (act) {
            for (int j = 0; j < nb && tb + j < nv; j += 2) {
                float dot[8];
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const bool ok = j + c < nb && tb + j + c < nv;
                    float k[4] = {0.f, 0.f, 0.f, 0.f};
                    if (ok) {
                        if (F32) {
                            const float4 v = reinterpret_cast<const float4*>(tile + size_t(j + c) * BB)[l];
                            k[0] = v.x, k[1] = v.y, k[2] = v.z, k[3] = v.w;
                        } else {
                            const unsigned long long bits = reinterpret_cast<const unsigned long long*>(tile + size_t(j + c) * BB)[l];
#pragma unroll
                            for (int e = 0; e < 4; ++e) k[e] = __half2float(__ushort_as_half((unsigned short) (bits >> 16 * e)));
                        }
                    }
#pragma unroll
                    for (int h = 0; h < NH; ++h) dot[c * 4 + h] = qh[h][0] * k[0] + qh[h][1] * k[1] + qh[h][2] * k[2] + qh[h][3] * k[3];
                }
                // value k = block j + (k >> 2), head k & 3; lanes' bits (4, 3, 2) = k
                float s = fmaxf(reduce8(dot, l), 0.0f) * wscale;
                s += __shfl_xor_sync(0xffffffffu, s, 4);
                s += __shfl_xor_sync(0xffffffffu, s, 8);   // the four heads of block j + (l >> 4)
                if ((l & 15) == 0) {
                    const int b = tb + j + (l >> 4);
                    if (j + (l >> 4) < nb && b < nv) out[b] = s;
                }
            }
        }
        __syncthreads();
    }
}

// A score as an integer: a higher score is a larger one (kernels.cu idx_key).
__device__ __forceinline__ uint32_t sel_key(float s) {
    const uint32_t b = __float_as_uint(s + 0.0f);
    return b & 0x80000000u ? ~b : b | 0x80000000u;
}

// x summed over the threads before this one, and over all of them in *all (kernels.cu block_before).
__device__ __forceinline__ int block_before(int x, int* part, int* all) {
    const int lane = threadIdx.x % WARP, wid = threadIdx.x / WARP, warps = blockDim.x / WARP;
    int in = x;
#pragma unroll
    for (int o = 1; o < WARP; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffff, in, o, WARP);
        if (lane >= o) in += y;
    }
    if (lane == WARP - 1) part[wid] = in;
    __syncthreads();
    if (wid == 0) {
        int v = lane < warps ? part[lane] : 0;
#pragma unroll
        for (int o = 1; o < WARP; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffff, v, o, WARP);
            if (lane >= o) v += y;
        }
        if (lane < warps) part[lane] = v;
    }
    __syncthreads();
    const int before = (wid ? part[wid - 1] : 0) + in - x;
    *all = part[warps - 1];
    __syncthreads();
    return before;
}

// The 512 highest-scoring of a token's nv blocks, the lower block first among equals, as ascending block ids.  The
// cut (the 512th highest key) comes a byte at a time as in idx_select_kernel of kernels.cu; the counts are made with
// one shared atomic a warp and distinct bin (scores cluster in a few bins: __match_any_sync).  One block a token.
__global__ void __launch_bounds__(SELECT_THREADS)
    qsa_select_kernel(const float* __restrict__ score, int score_stride, int32_t* __restrict__ sel, long long pos,
                      int t0) {
    __shared__ int chosen[kQsaTopBlocks];
    __shared__ int hist[SELECT_THREADS / WARP][257], part[SELECT_THREADS / WARP], pick[2];
    const int t = t0 + blockIdx.x;
    const int nv = int((pos + t + 1) / kQsaPool);
    if (nv <= kQsaTopBlocks) return;   // uniform for the block
    const float* s = score + size_t(blockIdx.x) * score_stride;
    const int lane = threadIdx.x % WARP, wid = threadIdx.x / WARP;
    uint32_t cut = 0, mask = 0;
    int want = kQsaTopBlocks;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int d = lane; d < 257; d += WARP) hist[wid][d] = 0;
        __syncwarp();
        for (int base = wid * WARP; base < nv; base += SELECT_THREADS) {
            const int i = base + lane;
            uint32_t k = 0;
            bool hit = false;
            if (i < nv) {
                k = sel_key(s[i]);
                hit = (k & mask) == cut;
            }
            const int bin = hit ? int((k >> shift) & 255) : 256;
            const unsigned peers = __match_any_sync(0xffffffffu, bin);
            if (lane == __ffs(peers) - 1) atomicAdd(&hist[wid][bin], __popc(peers));
        }
        __syncthreads();
        if (threadIdx.x < 256) {
            int c = 0;
            for (int k = 0; k < SELECT_THREADS / WARP; ++k) c += hist[k][threadIdx.x];
            hist[0][threadIdx.x] = c;   // a thread reads and writes its own column only
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int d = 255, above = 0;
            for (; d > 0 && above + hist[0][d] < want; --d) above += hist[0][d];
            pick[0] = d;
            pick[1] = above;
        }
        __syncthreads();
        cut |= uint32_t(pick[0]) << shift;
        mask |= 255u << shift;
        want -= pick[1];
        __syncthreads();
    }
    const int per = (nv + int(blockDim.x) - 1) / int(blockDim.x);
    const int lo = threadIdx.x * per, hi = min(lo + per, nv);
    int g = 0, e = 0;
    for (int i = lo; i < hi; ++i) {
        const uint32_t k = sel_key(s[i]);
        g += k > cut;
        e += k == cut;
    }
    int g_all, e_all;
    const int g0 = block_before(g, part, &g_all);
    int e0 = block_before(e, part, &e_all);
    const int need = kQsaTopBlocks - g_all;
    int out = g0 + min(e0, need);
    for (int i = lo; i < hi; ++i) {
        const uint32_t k = sel_key(s[i]);
        if (k > cut || (k == cut && e0++ < need)) chosen[out++] = i;
    }
    __syncthreads();
    for (int c = threadIdx.x; c < kQsaTopBlocks; c += blockDim.x) sel[size_t(t) * kQsaTopBlocks + c] = chosen[c];
}

// ---- sparse attention ----

__device__ __forceinline__ int cell_of(int j, bool dense, const int32_t* srow, int nv) {
    if (dense) return j;
    return j < kQsaTopBlocks * kQsaPool ? srow[j >> 2] * 4 + (j & 3) : nv * 4 + (j - kQsaTopBlocks * kQsaPool);
}

// Grid (nsplit, 2 KV heads, tokens), 256 threads.  A block takes the 8 query heads of its KV head (scaled, in shared
// memory) and a share of the token's attended cells (listed by cell_of), flash-style in tiles of TILE cells.
// Scores: warp w takes cells w, w+8 (two at a time), lane l the values 4l..4l+3 and 128+4l.. of a key, the 8 heads
// summed over the lanes by reduce8(); softmax: warp h is head h; values: 4 groups of 64 threads, a thread 4 dims for
// 8 heads.  nsplit == 1 writes the output, else m, l and the unnormalised o to `work`.
template <class RK, class RV>
__global__ void __launch_bounds__(256)
    qsa_attn_kernel(const float* __restrict__ q, RK kc, RV vc, const int32_t* __restrict__ sel,
                    float* __restrict__ out, float* __restrict__ work, float scale, long long pos, int nsplit) {
    __shared__ __align__(16) float big[4 * 4 * kQsaHeadDim];   // the 8 scaled queries first (2048), later the sum's shares
    __shared__ float sc[8][TILE];
    __shared__ float s_alpha[8], s_m[8], s_l[8];
    const int split = blockIdx.x, kvh = blockIdx.y, t = blockIdx.z;
    const int tid = threadIdx.x, w = tid >> 5, l = tid & 31;
    const long long r = pos + t;
    const int nv = int((r + 1) / kQsaPool);
    const bool dense = nv <= kQsaTopBlocks;
    const int nk = dense ? int(r + 1) : kQsaTopBlocks * kQsaPool + int((r + 1) % kQsaPool);
    const int per = (nk + nsplit - 1) / nsplit;
    const int j0 = split * per, j1 = min(nk, j0 + per);
    float* wk = work ? work + (size_t(t * 2 + kvh) * nsplit + split) * WORK_ROW : nullptr;
    if (j0 >= j1) {   // an empty share: no weight in the join
        if (tid < 8) wk[tid] = NEG_INF, wk[8 + tid] = 0.0f;
        for (int i = tid; i < 8 * kQsaHeadDim; i += 256) wk[16 + i] = 0.0f;
        return;
    }
    const int32_t* srow = dense ? nullptr : sel + size_t(t) * kQsaTopBlocks;
    for (int i = tid; i < 8 * kQsaHeadDim; i += 256) big[i] = q[(size_t(t) * kQsaHeads + kvh * 8) * kQsaHeadDim + i] * scale;
    __syncthreads();
    const float4* big4 = reinterpret_cast<const float4*>(big);
    float m_h = NEG_INF, l_h = 0.0f;   // warp w's head w
    float acc[8][4] = {};
    const int grp = tid >> 6, dd = (tid & 63) * 4;
    const int head_of_lane = (l >> 4) * 4 + ((l >> 3) & 1) * 2 + ((l >> 2) & 1);
    for (int tb = j0; tb < j1; tb += TILE) {
        const int tilen = min(TILE, j1 - tb);
        for (int i = w; i < tilen; i += 16) {
            const bool two = i + 8 < tilen;
            const long long cell0 = cell_of(tb + i, dense, srow, nv), cell1 = two ? cell_of(tb + i + 8, dense, srow, nv) : cell0;
            float ka[2][4], kb[2][4];
            kc.four(cell0, size_t(kvh) * kQsaHeadDim + l * 4, ka[0]);
            kc.four(cell1, size_t(kvh) * kQsaHeadDim + l * 4, ka[1]);
            kc.four(cell0, size_t(kvh) * kQsaHeadDim + 128 + l * 4, kb[0]);
            kc.four(cell1, size_t(kvh) * kQsaHeadDim + 128 + l * 4, kb[1]);
            float dot[2][8];
#pragma unroll
            for (int h = 0; h < 8; ++h) {
                const float4 qa = big4[h * 64 + l], qb = big4[h * 64 + 32 + l];
#pragma unroll
                for (int c = 0; c < 2; ++c)
                    dot[c][h] = qa.x * ka[c][0] + qa.y * ka[c][1] + qa.z * ka[c][2] + qa.w * ka[c][3] +
                                qb.x * kb[c][0] + qb.y * kb[c][1] + qb.z * kb[c][2] + qb.w * kb[c][3];
            }
            const float s0 = reduce8(dot[0], l), s1 = reduce8(dot[1], l);
            if ((l & 3) == 0) {
                sc[head_of_lane][i] = s0;
                if (two) sc[head_of_lane][i + 8] = s1;
            }
        }
        __syncthreads();
        {   // softmax update of head w
            float mx = NEG_INF;
            for (int i = l; i < tilen; i += WARP) mx = fmaxf(mx, sc[w][i]);
#pragma unroll
            for (int o = WARP / 2; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o, WARP));
            const float mn = fmaxf(m_h, mx);
            const float alpha = m_h == NEG_INF ? 0.0f : expf(m_h - mn);
            float sum = 0.0f;
            for (int i = l; i < tilen; i += WARP) {
                const float p = expf(sc[w][i] - mn);
                sc[w][i] = p;
                sum += p;
            }
            sum = warp_sum(sum);
            l_h = l_h * alpha + sum;
            m_h = mn;
            if (l == 0) s_alpha[w] = alpha;
        }
        __syncthreads();
#pragma unroll
        for (int h = 0; h < 8; ++h) {
            const float a = s_alpha[h];
#pragma unroll
            for (int k = 0; k < 4; ++k) acc[h][k] *= a;
        }
        for (int i = grp; i < tilen; i += 8) {
            const bool two = i + 4 < tilen;
            const long long cell0 = cell_of(tb + i, dense, srow, nv), cell1 = two ? cell_of(tb + i + 4, dense, srow, nv) : cell0;
            float v0[4], v1[4];
            vc.four(cell0, size_t(kvh) * kQsaHeadDim + dd, v0);
            vc.four(cell1, size_t(kvh) * kQsaHeadDim + dd, v1);
#pragma unroll
            for (int h = 0; h < 8; ++h) {
                const float p0 = sc[h][i], p1 = two ? sc[h][i + 4] : 0.0f;
#pragma unroll
                for (int k = 0; k < 4; ++k) acc[h][k] += p0 * v0[k] + p1 * v1[k];
            }
        }
        __syncthreads();
    }
    if (l == 0) s_m[w] = m_h, s_l[w] = l_h;
    for (int half_h = 0; half_h < 2; ++half_h) {   // the 4 groups' shares of 4 heads at a time
#pragma unroll
        for (int h = 0; h < 4; ++h)
#pragma unroll
            for (int k = 0; k < 4; ++k) big[(grp * 4 + h) * kQsaHeadDim + dd + k] = acc[half_h * 4 + h][k];
        __syncthreads();
        for (int h = 0; h < 4; ++h) {
            const int hh = half_h * 4 + h;
            const float o = big[(0 * 4 + h) * kQsaHeadDim + tid] + big[(1 * 4 + h) * kQsaHeadDim + tid] +
                            big[(2 * 4 + h) * kQsaHeadDim + tid] + big[(3 * 4 + h) * kQsaHeadDim + tid];
            if (nsplit == 1) out[(size_t(t) * kQsaHeads + kvh * 8 + hh) * kQsaHeadDim + tid] = o / s_l[hh];
            else wk[16 + hh * kQsaHeadDim + tid] = o;
        }
        __syncthreads();
    }
    if (nsplit > 1 && tid < 8) wk[tid] = s_m[tid], wk[8 + tid] = s_l[tid];
}

// Grid (16 heads, tokens), 256 threads: the splits' results joined (log-sum-exp weights).
__global__ void __launch_bounds__(256)
    qsa_join_kernel(const float* __restrict__ work, float* __restrict__ out, int nsplit) {
    const int hq = blockIdx.x, t = blockIdx.y, kvh = hq / 8, h = hq % 8, d = threadIdx.x;
    float M = NEG_INF;
    for (int s = 0; s < nsplit; ++s) M = fmaxf(M, work[(size_t(t * 2 + kvh) * nsplit + s) * WORK_ROW + h]);
    float L = 0.0f, o = 0.0f;
    for (int s = 0; s < nsplit; ++s) {
        const float* wk = work + (size_t(t * 2 + kvh) * nsplit + s) * WORK_ROW;
        if (wk[h] == NEG_INF) continue;
        const float wt = expf(wk[h] - M);
        L += wt * wk[8 + h];
        o += wt * wk[16 + h * kQsaHeadDim + d];
    }
    out[(size_t(t) * kQsaHeads + hq) * kQsaHeadDim + d] = o / L;
}

// ---- --kv-stream: the blocks a call reads from the host ----

// Grid (tokens), 256 threads.  Every block with a cell below lo that the token attends is marked in the table (-2), and
// the thread that marks it first puts it in the list.
__global__ void __launch_bounds__(256)
    qsa_stream_plan_kernel(const int32_t* __restrict__ sel, long long pos, long long lo, int32_t* table,
                           int32_t* __restrict__ list, int32_t* count, int cap) {
    const int t = blockIdx.x;
    const long long r = pos + t;
    const int nv = int((r + 1) / kQsaPool);
    const bool dense = nv <= kQsaTopBlocks;
    const int nb = dense ? int(r / kQsaPool) + 1 : kQsaTopBlocks;   // a dense token: the blocks of cells 0..r
    for (int i = threadIdx.x; i < nb; i += blockDim.x) {
        const int b = dense ? i : sel[size_t(t) * kQsaTopBlocks + i];
        if (long long(b) * kQsaPool >= lo) continue;
        if (atomicExch(&table[b], -2) == -1) {
            const int at = atomicAdd(count, 1);
            if (at < cap) list[at] = b;
        }
    }
}

// Grid (blocks of the list), 128 threads: block list[i]'s rows of keys and values to staging place i.
__global__ void __launch_bounds__(128)
    qsa_stream_gather_kernel(const int4* __restrict__ hk, const int4* __restrict__ hv, int kn, int vn,
                             const int32_t* __restrict__ list, const int32_t* count, int cap, int32_t* table,
                             int4* __restrict__ sk, int4* __restrict__ sv) {
    const int m = min(*count, cap);
    for (int i = blockIdx.x; i < m; i += gridDim.x) {
        const size_t b = size_t(list[i]);
        for (int k = threadIdx.x; k < kn; k += blockDim.x) sk[size_t(i) * kn + k] = hk[b * kn + k];
        for (int k = threadIdx.x; k < vn; k += blockDim.x) sv[size_t(i) * vn + k] = hv[b * vn + k];
        if (threadIdx.x == 0) table[b] = i;
    }
}

int attend_splits(int n) { return std::max(1, std::min(16, 32 / std::max(n, 1))); }

template <class RK, class RV>
void run_attend(const float* q, RK kc, RV vc, const int32_t* sel, float* out, float* work, float scale, long long pos,
                int n, int split_n, void* stream) {
    const int ns = attend_splits(split_n);
    qsa_attn_kernel<RK, RV><<<dim3(ns, kQsaKvHeads, n), 256, 0, cs(stream)>>>(q, kc, vc, sel, out, ns > 1 ? work : nullptr,
                                                                              scale, pos, ns);
    ck("qsa_attn_kernel");
    if (ns > 1) {
        qsa_join_kernel<<<dim3(kQsaHeads, n), 256, 0, cs(stream)>>>(work, out, ns);
        ck("qsa_join_kernel");
    }
}

}  // namespace

void qsa_idx_store(const float* kraw, float* ring, int ring_rows, void* pool, bool f32, const float* k_norm,
                   float eps, float freq_base, int n_rot, int64_t pos, int n, void* stream) {
    if (n <= 0) return;
    if (ring_rows < 4) throw std::invalid_argument("qsa_idx_store: ring_rows >= 4");
    if (n_rot < 2 || n_rot > D || n_rot % 2) throw std::invalid_argument("qsa_idx_store: n_rot even, <= 128");
    const long long b_lo = pos / kQsaPool, b_hi = (pos + n) / kQsaPool - 1;   // blocks whose last cell is in the call
    if (b_hi >= b_lo) {
        qsa_pool_kernel<<<int(b_hi - b_lo + 1), D, 0, cs(stream)>>>(kraw, ring, ring_rows, pool, f32, k_norm, eps, freq_base,
                                                                    n_rot, pos, b_lo);
        ck("qsa_pool_kernel");
    }
    const int n_w = std::min(n, ring_rows);
    qsa_ring_kernel<<<(n_w * D + 255) / 256, 256, 0, cs(stream)>>>(kraw, ring, ring_rows, f32, pos, n, n_w);
    ck("qsa_ring_kernel");
}

void qsa_idx_query(const float* qraw, const float* q_norm, float* qidx, float eps, float freq_base, int n_rot,
                   int64_t pos, int n, void* stream) {
    if (n <= 0) return;
    if (n_rot < 2 || n_rot > D || n_rot % 2) throw std::invalid_argument("qsa_idx_query: n_rot even, <= 128");
    qsa_query_kernel<<<n * NH, D, 0, cs(stream)>>>(qraw, q_norm, qidx, eps, freq_base,
                                                   n_rot, pos);
    ck("qsa_query_kernel");
}

void qsa_select(const float* qidx, const void* pool, bool f32, float* score, int score_stride, size_t score_floats,
                int32_t* sel, int64_t pos, int n, void* stream) {
    if (!qsa_needs_select(pos, n)) return;
    if ((pos + n) / kQsaPool > score_stride) throw std::invalid_argument("qsa_select: score_stride < blocks");
    const int rows_max = int(score_floats / size_t(score_stride));
    if (rows_max < 1) throw std::invalid_argument("qsa_select: no room for a row of scores");
    const float wscale = 1.0f / std::sqrt(float(D));
    int t0 = int(std::max<int64_t>(0, kQsaDenseCells - pos));   // the first token that sees more than 512 blocks
    while (t0 < n) {
        const int rows = std::min(rows_max, n - t0);
        const int nv_last = int((pos + t0 + rows) / kQsaPool);
        const dim3 grid((nv_last + 127) / 128, (rows + 7) / 8);
        if (f32) qsa_score_kernel<true><<<grid, 256, 0, cs(stream)>>>(qidx, pool, score, score_stride, pos, t0, rows, wscale);
        else qsa_score_kernel<false><<<grid, 256, 0, cs(stream)>>>(qidx, pool, score, score_stride, pos, t0, rows, wscale);
        ck("qsa_score_kernel");
        qsa_select_kernel<<<rows, SELECT_THREADS, 0, cs(stream)>>>(score, score_stride, sel, pos, t0);
        ck("qsa_select_kernel");
        t0 += rows;
    }
}

void qsa_stream_plan(const int32_t* sel, int64_t pos, int n, int64_t lo, int32_t* table, int table_blocks, int32_t* list,
                     int32_t* count, int cap, void* stream) {
    if (n <= 0) return;
    if ((pos + n) / kQsaPool + 1 > table_blocks) throw std::invalid_argument("qsa_stream_plan: the table is short");
    if (cudaMemsetAsync(table, 0xff, size_t(table_blocks) * sizeof(int32_t), cs(stream)) != cudaSuccess ||
        cudaMemsetAsync(count, 0, sizeof(int32_t), cs(stream)) != cudaSuccess)
        throw std::runtime_error("qsa_stream_plan: cudaMemsetAsync");
    qsa_stream_plan_kernel<<<n, 256, 0, cs(stream)>>>(sel, pos, lo, table, list, count, cap);
    ck("qsa_stream_plan_kernel");
}

void qsa_stream_gather(const void* hkeys, const void* hvals, size_t krow, size_t vrow, const int32_t* list,
                       const int32_t* count, int cap, int grid, int32_t* table, void* skeys, void* svals, void* stream) {
    if (grid <= 0) return;
    if ((4 * krow) % 16 || (4 * vrow) % 16) throw std::invalid_argument("qsa_stream_gather: rows of 16 bytes");
    qsa_stream_gather_kernel<<<std::min(grid, cap), 128, 0, cs(stream)>>>(
        (const int4*) hkeys, (const int4*) hvals, int(4 * krow / 16), int(4 * vrow / 16), list, count, cap, table,
        (int4*) skeys, (int4*) svals);
    ck("qsa_stream_gather_kernel");
}

size_t qsa_attend_work_floats(int n) {
    const int ns = attend_splits(n);
    return ns > 1 ? size_t(n) * kQsaKvHeads * ns * WORK_ROW : 0;
}

template <class R>
static R make_rows(const void* p, size_t w) {
    if constexpr (std::is_same_v<R, HalfRows>) return R{(const half*) p, w};
    else return R{(const uint8_t*) p, w};
}

// The caches' readers for format RK / RV: the cache's own, or with a ring the ring's and the staging's.
template <class RK, class RV>
static void attend_in(const float* q, const void* kcache, const void* vcache, const int32_t* sel, float* out, float* work,
                      float scale, int64_t pos, int n, int split_n, void* stream, const QsaStream* ring) {
    const size_t W = kQsaKvWidth;
    if (!ring) {
        run_attend(q, make_rows<RK>(kcache, W), make_rows<RV>(vcache, W), sel, out, work, scale, pos, n, split_n, stream);
        return;
    }
    if (ring->lo > 0 && !ring->slot) throw std::invalid_argument("qsa_attend: a ring needs its table");
    run_attend(q, StreamRows<RK>{make_rows<RK>(kcache, W), make_rows<RK>(ring->skeys, W), ring->slot, ring->lo, ring->ring_rows},
               StreamRows<RV>{make_rows<RV>(vcache, W), make_rows<RV>(ring->svals, W), ring->slot, ring->lo, ring->ring_rows},
               sel, out, work, scale, pos, n, split_n, stream);
}

void qsa_attend(const float* q, const void* kcache, const void* vcache, QsaKv kv, const int32_t* sel, float* out,
                float* work, float scale, int64_t pos, int n, void* stream, const QsaStream* ring, int split_n) {
    if (n <= 0) return;
    if (split_n <= 0) split_n = n;
    if (qsa_needs_select(pos, n) && !sel) throw std::invalid_argument("qsa_attend: sel is needed");
    if (attend_splits(split_n) > 1 && !work) throw std::invalid_argument("qsa_attend: work is needed");
    switch (kv) {
        case QsaKv::F16: attend_in<HalfRows, HalfRows>(q, kcache, vcache, sel, out, work, scale, pos, n, split_n, stream, ring); break;
        case QsaKv::Q8: attend_in<Q8Rows, Q8Rows>(q, kcache, vcache, sel, out, work, scale, pos, n, split_n, stream, ring); break;
        case QsaKv::Q4V: attend_in<Q8Rows, Q4Rows>(q, kcache, vcache, sel, out, work, scale, pos, n, split_n, stream, ring); break;
        case QsaKv::Q4: attend_in<Q4Rows, Q4Rows>(q, kcache, vcache, sel, out, work, scale, pos, n, split_n, stream, ring); break;
    }
}

size_t qsa_kv_row_bytes(QsaKv kv, bool keys) {
    const size_t n = kQsaKvWidth;
    switch (kv) {
        case QsaKv::F16: return n * 2;
        case QsaKv::Q8: return n + n / 16;
        case QsaKv::Q4V: return keys ? n + n / 16 : n / 2 + n / 16;
        case QsaKv::Q4: return n / 2 + n / 16;
    }
    return 0;
}

void qsa_attend_streamed(const float* q, const void* kcache, const void* vcache, const void* hkeys, const void* hvals,
                         QsaKv kv, const int32_t* sel, float* out, float* work, float scale, int64_t pos, int n,
                         int64_t window, int ring_rows, const QsaStreamBuffers& b, void* stream) {
    if (n <= 0) return;
    if (b.cap < kQsaStreamTokens * kQsaStreamBlocks) throw std::invalid_argument("qsa_attend_streamed: staging is short");
    QsaStream s;
    s.lo = pos + n - window;
    s.ring_rows = ring_rows;
    s.skeys = b.skeys;
    s.svals = b.svals;
    s.slot = b.table;
    if (s.lo <= 0) {   // inside the window: the ring is a whole cache
        qsa_attend(q, kcache, vcache, kv, sel, out, work, scale, pos, n, stream);
        return;
    }
    const size_t krow = qsa_kv_row_bytes(kv, true), vrow = qsa_kv_row_bytes(kv, false);
    const auto part = [&](int t0, int m) {
        qsa_stream_plan(sel + size_t(t0) * kQsaTopBlocks, pos + t0, m, s.lo, b.table, b.table_blocks, b.list, b.count, b.cap, stream);
        qsa_stream_gather(hkeys, hvals, krow, vrow, b.list, b.count, b.cap, m * kQsaStreamBlocks, b.table, b.skeys, b.svals, stream);
        qsa_attend(q + size_t(t0) * kQsaHeads * kQsaHeadDim, kcache, vcache, kv, sel + size_t(t0) * kQsaTopBlocks,
                   out + size_t(t0) * kQsaHeads * kQsaHeadDim, work, scale, pos + t0, m, stream, &s, n);
    };
    if (n <= kQsaStreamTokens) {
        part(0, n);
        return;
    }
    qsa_stream_plan(sel, pos, n, s.lo, b.table, b.table_blocks, b.list, b.count, b.cap, stream);
    if (cudaMemcpyAsync(b.h_count, b.count, sizeof(int32_t), cudaMemcpyDeviceToHost, cs(stream)) != cudaSuccess ||
        cudaStreamSynchronize(cs(stream)) != cudaSuccess)
        throw std::runtime_error("qsa_attend_streamed: reading the number of blocks");
    if (*b.h_count > b.cap) {
        for (int t0 = 0; t0 < n; t0 += kQsaStreamTokens) part(t0, std::min(kQsaStreamTokens, n - t0));
        return;
    }
    qsa_stream_gather(hkeys, hvals, krow, vrow, b.list, b.count, b.cap, std::min(b.cap, int(*b.h_count)), b.table, b.skeys, b.svals, stream);
    qsa_attend(q, kcache, vcache, kv, sel, out, work, scale, pos, n, stream, &s, n);
}

}  // namespace strata::poly

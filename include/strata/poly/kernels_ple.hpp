// include/strata/poly/kernels_ple.hpp - Qwen4's layer-1 "per-layer embedding" block on the GPU (llama.cpp mainline,
// src/models/qwen4exp.cpp build_ple, L1442-1514 of the copy read on 2026-12-04).  Runs at the start of layer 1, before
// the HC attention read, on the residual R[rows][4][2048] (fp32, stream-major, the layout of kernels_hc.hpp).
//
//   emb [rows][2048]  fp32, from the host (PleTable: 16 gathered IQ4_NL rows of 128, head-slowest)
//   key   = ple_key   * emb                     BF16 [8192][2048] (GGUF [2048, 8192]), rows of 2048 inputs
//   value = ple_value * emb                     BF16 [2048][2048]
//   key   = rmsnorm_stream(key)   * ple_norm_key        per stream of 2048, gamma used as is (no 1+w)
//   query = rmsnorm_stream(R)     * ple_norm_query
//   s[s]  = sum_d key[s][d] * query[s][d] / sqrt(2048)
//   gate[s] = sigmoid(sgn(s) * sqrt(max(|s|, 1e-6)))                      (sgn(0) = 0, gate 0.5)
//   gated[s][d] = value[d] * gate[s]
//   nrm   = rmsnorm_stream(gated) * ple_norm_conv                         <- the conv input and the history
//   conv[c] = sum_{k=0..3} w[k + 4c] * nrm[p - (3-k)*3][c]  (zero for positions < 0), silu, 8192 channels
//   R'    = R + gated + silu(conv)
// eps (hparams f_norm_rms_eps, 1e-6) is inside every rmsnorm: x / sqrt(mean(x^2) + eps).
//
// Call order for one call of `rows` tokens starting at absolute position pos0 (all on one stream):
//   1. ple_proj_bf16(ple_key,   emb, key,   rows, 8192)     (or Engine::lin: it handles BF16)
//   2. ple_proj_bf16(ple_value, emb, value, rows, 2048)
//   3. ple_gate_norm(...)       key is overwritten in place by `nrm`; writes gate[rows][4]
//   4. ple_conv_update(...)     updates R in place and the history ring
// ple_block() does the four.
//
// The conv history is a ring of kPleRing rows of 8192 fp32 addressed by ABSOLUTE position mod kPleRing: a prompt read
// in several calls continues seamlessly; after a rollback of k <= kPleRing - kPleHist positions the next call simply
// starts at the earlier pos0 (the rows it needs, pos0-9 .. pos0-1, are still there; the stale newer rows are
// overwritten); positions < 0 read as zero whatever the ring holds, so a new sequence needs no clearing.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::poly {

constexpr int kPleEmbd = 2048;       // n_embd, and the PLE emb width (16 heads of 128)
constexpr int kPleStreams = 4;
constexpr int kPleWidth = kPleStreams * kPleEmbd;   // 8192
constexpr int kPleKernel = 4;        // ple.conv_kernel
constexpr int kPleDilation = 3;      // ple.ngram_size
constexpr int kPleHist = (kPleKernel - 1) * kPleDilation;   // 9 rows of history
constexpr int kPleRing = 32;         // ring slots: rollback of up to kPleRing - kPleHist = 23 positions

struct PleWeights {
    const uint16_t* key = nullptr;      // BF16 [8192][2048]  (GGUF blk.1.ple_key.weight, ne0 = 2048)
    const uint16_t* value = nullptr;    // BF16 [2048][2048]
    const float* norm_key = nullptr;    // F32 [8192]
    const float* norm_query = nullptr;  // F32 [8192]
    const float* norm_conv = nullptr;   // F32 [8192]
    const uint16_t* conv1d = nullptr;   // F16 [4, 8192]: tap k of channel c at index k + 4*c
};

/// Device scratch for a call of `rows` tokens.  `key` is rows*8192 floats and ends up holding the normalized rows;
/// it may alias any buffer of the engine that is dead after step 3 (HC's xn, for one).
struct PleScratch {
    float* key = nullptr;     // [rows][8192]
    float* value = nullptr;   // [rows][2048]
    float* gate = nullptr;    // [rows][4]
};

/// y[t][o] = sum_i W[o][i] * x[t][i], W BF16 [n_out][2048] (n_out a multiple of 64), x fp32 [rows][2048].
/// rows 1..8: a GEMV that streams W once; more: a 64x64 tiled fp32 kernel.
void ple_proj_bf16(const uint16_t* W, const float* x, float* y, int rows, int n_out, void* stream);

/// Steps key/query norms, gate, value broadcast, normalized = norm(gated): key_io [rows][8192] in (the key product) and
/// out (normalized); gate [rows][4]; R and value are read only.
void ple_gate_norm(const float* R, const float* value, float* key_io, const float* norm_key, const float* norm_query,
                   const float* norm_conv, float* gate, int rows, float eps, void* stream);

/// Conv over the history, silu, R += gated + silu(conv), and the ring update.  nrm = key_io of ple_gate_norm.  pos0 is
/// the absolute position of row 0; when pos_dev is not null the device value *pos_dev is used instead (for a CUDA
/// graph that is replayed with a new position).  `ring` is kPleRing rows of 8192 floats (ple_history_bytes()).
void ple_conv_update(float* R, const float* value, const float* gate, const float* nrm, float* ring,
                     const uint16_t* conv1d, int64_t pos0, const int64_t* pos_dev, int rows, void* stream);

/// The four steps in order.
void ple_block(const PleWeights& w, const PleScratch& s, const float* emb, float* R, float* ring, int64_t pos0,
               const int64_t* pos_dev, int rows, float eps, void* stream);

/// Bytes of the device ring (kPleRing * 8192 * 4 = 1 MiB) and of a snapshot (kPleHist * 8192 * 4 = 288 KiB).
size_t ple_history_bytes();
size_t ple_snapshot_bytes();

/// Zero the ring (not needed between sequences: positions < 0 read as zero).
void ple_history_clear(float* ring, void* stream);

/// Snapshot of the state at position `pos` (the next position to be processed): the rows pos-9 .. pos-1 in position
/// order, ple_snapshot_bytes() into `host_dst` (rows of negative positions are zeros).  Synchronizes `stream`.
/// Together with the last two token ids (host side) this is the PLE state a conversation cache has to keep.
void ple_history_save(const float* ring, int64_t pos, void* host_dst, void* stream);

/// Restore a snapshot made at `pos` into `ring`; the next call may start at pos.  Synchronizes `stream`.
void ple_history_load(float* ring, int64_t pos, const void* host_src, void* stream);

} // namespace strata::poly

// include/strata/poly/kernels_hc.hpp - Qwen4's hyper-connection kernels (llama.cpp mainline, src/models/qwen4exp.cpp
// build_hc_mix / build_hc_combine; not the DeepSeek / GLM hyper-connections of kernels.hpp, whose math differs).
//
// Constants: hc = 4 streams of n_embd = 2048, low rank 256.  The residual R of a call of `rows` tokens is
// R[rows][4][2048] floats, stream-major.  Every call enqueues on `stream` (a cudaStream_t) and returns.
//
// The three matrix products are the engine's (Engine::lin with a Q8_0 Dev), between these kernels:
//   hc4_norm      R  -> xn [rows][8192]
//   lin(down_inject [n_in 8192, n_out 260], xn -> t [rows][260])      (the 256 down rows, then the 4 inject rows)
//   hc4_silu      t  -> lo [rows][256], inj [rows][4]
//   lin(up [n_in 256, n_out 8192], lo -> gate [rows][8192])
//   hc4_mix       xn, gate -> m [rows][2048]                          (the sublayer's input)
//   ... the sublayer writes o [rows][2048] ...
//   hc4_post      R += o * 2*sigmoid(inj[s])                          (or hc4_post_norm: also the next hc4_norm)
// The head is the same with the head's matrices, no inject rows: lin(down [8192 -> 256]) -> hc4_silu with
// inj = nullptr and t_stride 256 -> lin(up) -> hc4_mix gives the [rows][2048] that output.weight reads.
#pragma once

#include <cstdint>

namespace strata::poly {

constexpr int kHc4Streams = 4;
constexpr int kHc4Embd = 2048;
constexpr int kHc4Rank = 256;

/// R[row][s][:] = emb[row][:] for the four streams (the embedding's four identical copies).
void hc4_init(const float* emb, float* R, int rows, void* stream);

/// xn[row][s][d] = R[row][s][d] / sqrt(mean_d(R[row][s]^2) + eps) * gamma[s * 2048 + d]: the RMS is per stream
/// (2048 values), gamma is the GGUF's [8192] (the converter folded it to 1 + w).  eps = hparams f_norm_rms_eps.
void hc4_norm(const float* R, const float* gamma, float* xn, int rows, float eps, void* stream);

/// t: rows of t_stride floats, the product with down_inject (260: the 256 down rows then the 4 inject rows) or with
/// the head's down (256).  Every value is scaled by 1/4 (mainline scales the whole product): lo = silu(t[:256]/4),
/// inj = t[256:260]/4.  inj null (the head): only lo is written.
void hc4_silu(const float* t, int t_stride, float* lo, float* inj, int rows, void* stream);

/// m[row][d] = 1/4 * sum_s xn[row][s][d] * sigmoid(gate[row][s][d]); gate = up * lo (the engine's product).
void hc4_mix(const float* xn, const float* gate, float* m, int rows, void* stream);

/// R[row][s][d] += (o[row][d] + (o2 ? o2[row][d] : 0)) * 2*sigmoid(inj[row][s]).  o2 is the second summand of a
/// sublayer's output (the MoE's shared expert beside the routed ones), so no separate residual add is needed.
void hc4_post(float* R, const float* o, const float* o2, const float* inj, int rows, void* stream);

/// hc4_post and, from the new R, the next sublayer's hc4_norm (xn) in one launch: the FFN's hc_norm follows the
/// attention's post.  Same bits as the two calls.
void hc4_post_norm(float* R, const float* o, const float* o2, const float* inj, const float* gamma, float* xn,
                   int rows, float eps, void* stream);

/// DFlash drafters read the layer inputs as one row: y = mean over the four streams.
void hc4_stream_mean(const float* R, float* y, int rows, void* stream);

} // namespace strata::poly

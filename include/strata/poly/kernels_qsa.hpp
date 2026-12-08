// include/strata/poly/kernels_qsa.hpp - Qwen4's QSA layers (10 of them plus the MTP block): the block indexer and the
// sparse attention it drives.  Reference: llama.cpp mainline src/models/qwen4exp.cpp build_qsa_sel / build_attn_qsa
// and src/llama-memory-hybrid-idx.cpp (kpool_build_state, set_input_kpool); formulas in kernels_qsa.cu.
//
// Constants: indexer 4 heads x 128, blocks of 4 cells, top 512 blocks; attention 16 heads / 2 KV heads x 256.
// A cell is a position (text only: rank == position).  Every call enqueues on `stream` (a cudaStream_t).
//
// Per QSA layer and call of n tokens from position pos (K/V of the call's tokens already stored at rows
// pos..pos+n-1 of the layer's caches, q normed and roped by the engine):
//   kraw  = index_k_proj * m                  [n][128]   (BF16 product, engine)
//   qraw  = index_q_proj * m                  [n][512]   (4 heads x 128, head h at h*128)
//   qsa_idx_store(kraw, ...)                  pools the blocks that complete in this call, then updates the raw ring
//   qsa_idx_query(qraw, ...)                  -> qidx [n][512]  (norm + rope)
//   qsa_select(qidx, pool, ...)               -> sel [n][512]   (skipped by itself while pos + n <= 2051)
//   qsa_attend(q, kcache, vcache, sel, ...)   -> o [n][4096]    (then the engine's sigmoid gate and attn_output)
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::poly {

constexpr int kQsaIdxDim = 128;
constexpr int kQsaIdxHeads = 4;
constexpr int kQsaPool = 4;          // cells a block
constexpr int kQsaTopBlocks = 512;   // indexer top_k 2048 / 4
constexpr int kQsaHeads = 16;
constexpr int kQsaKvHeads = 2;
constexpr int kQsaHeadDim = 256;
constexpr int kQsaKvWidth = kQsaKvHeads * kQsaHeadDim;   // values a K or V cache row (a position)
/// A query that sees this many cells or fewer (<= 512 complete blocks) attends all of them: exactly dense.
constexpr int kQsaDenseCells = 2051;
/// The most cells a token attends: 512 blocks of 4 and a tail of up to 3.
constexpr int kQsaMaxCells = kQsaTopBlocks * kQsaPool + kQsaPool - 1;

/// The KV caches' formats: rows of kQsaKvWidth values, one row a position, in the layouts of store_f16() / store_q8() /
/// store_q4() of kernels.hpp.  F16: fp16.  Q8: Q8_0 keys and values (--kv-q8).  Q4V: Q8_0 keys, Q4_0 values
/// (--kv-q4).  Q4: both Q4_0 (--kv-q4 --kv-q4-keys q4).
enum class QsaKv { F16, Q8, Q4V, Q4 };

/// Indexer cache, per QSA layer (no per-cell rows): pool = one pooled key a complete block, block b = cells 4b..4b+3,
/// 128 fp16 (256 B) or with f32 128 floats (512 B) each: 64 B (128 B) a position.  ring = the raw keys of the
/// latest ring_rows positions, 128 floats each, row of position p at p % ring_rows: ring_rows * 512 B.  ring_rows
/// must be at least 4 + the most tokens of a speculative call that can be rolled back; 16 is enough for guess
/// windows of 8.  Saving a conversation at position P = pool blocks [0, P/4) and the whole ring.
inline size_t qsa_pool_bytes(int64_t cells, bool f32) { return size_t(cells / kQsaPool) * kQsaIdxDim * (f32 ? 4 : 2); }
inline size_t qsa_ring_bytes(int ring_rows) { return size_t(ring_rows) * kQsaIdxDim * 4; }

/// The tokens' raw keys kraw[n][128] (positions pos..pos+n-1): pools every block that completes in this call (its
/// last cell, 4b+3, lies in the call; the members before pos come from the ring) into pool block b, then writes the
/// call's last ring_rows raw keys into the ring.  Pooled key = mean of the 4 raw keys, RMS norm with k_norm[128],
/// rope of the first n_rot of 128 values (pairs i, i + n_rot/2, neox) at the position of the block's first cell.
/// f32 false (llama.cpp's default, an fp16 indexer cache): raw keys are rounded to fp16 first and the pooled key is
/// stored as fp16.  f32 true: nothing is rounded and pool is float (Strata's choice).
void qsa_idx_store(const float* kraw, float* ring, int ring_rows, void* pool, bool f32, const float* k_norm,
                   float eps, float freq_base, int n_rot, int64_t pos, int n, void* stream);

/// qidx[t][h][:] = rope(rms_norm(qraw[t][h][:]) * q_norm), position pos + t.  qraw, qidx [n][4][128].
void qsa_idx_query(const float* qraw, const float* q_norm, float* qidx, float eps, float freq_base, int n_rot,
                   int64_t pos, int n, void* stream);

/// True when a call needs qsa_select: its last token sees more than 512 complete blocks (pos + n > 2051).
inline bool qsa_needs_select(int64_t pos, int n) { return (pos + n) / kQsaPool > kQsaTopBlocks; }

/// For each token t of the call (position r = pos + t, nv = (r + 1) / 4 complete blocks) with nv > 512: the 512
/// blocks with the highest score(b) = sum_h relu(qidx[t][h] . pool[b]) / sqrt(128), b < nv, ties to the lower block,
/// written to sel[t][0..511] as ascending block ids.  Tokens with nv <= 512 are not written and attend everything.
/// score: scratch of score_stride floats a row (score_stride >= (pos + n) / 4), as many rows at a time as fit in
/// score_floats (the call is processed in chunks).  sel: n * 512 int32.
void qsa_select(const float* qidx, const void* pool, bool f32, float* score, int score_stride, size_t score_floats,
                int32_t* sel, int64_t pos, int n, void* stream);

/// Floats of `work` that qsa_attend needs for n tokens (0 when it needs none).
size_t qsa_attend_work_floats(int n);

/// --kv-stream: where qsa_attend finds the rows when only the newest cells are on the card.  A cell c >= lo is row
/// c % ring_rows of the ring (the kcache / vcache given to qsa_attend, ring_rows rows); a cell below lo is row
/// 4 * slot[c / 4] + c % 4 of the staging caches (skeys / svals), which qsa_stream_gather() filled with the rows of the
/// blocks qsa_stream_plan() listed.  Same formats and the same bytes as a whole cache, so the same bits.
struct QsaStream {
    int64_t lo = 0;
    int ring_rows = 0;
    const void* skeys = nullptr;
    const void* svals = nullptr;
    const int32_t* slot = nullptr;   ///< per block (a table of qsa_stream_plan()'s)
};

/// Bytes of a cache row (kQsaKvWidth values) in format kv, of the keys' or the values'.
size_t qsa_kv_row_bytes(QsaKv kv, bool keys);

/// The most blocks one token can need: 512 selected blocks, or (a dense token) every block up to its own.
constexpr int kQsaStreamBlocks = kQsaTopBlocks + 1;

/// Which blocks the call's tokens read from the host: every block with a cell below `lo` that a token of the call
/// (position pos + t, t < n; sel as qsa_select() wrote it, [n][512]) attends, each once however many tokens do.
/// `table` (table_blocks int32, at least (pos + n) / 4 + 1) is set to -1 and then the blocks found are -2; `list`
/// gets up to `cap` of them in no fixed order, `count` (one int32 on the card) how many there were (more than `cap`
/// means the list is short and the call must be split).  A call of n tokens can need n * kQsaStreamBlocks blocks.
void qsa_stream_plan(const int32_t* sel, int64_t pos, int n, int64_t lo, int32_t* table, int table_blocks, int32_t* list,
                     int32_t* count, int cap, void* stream);

/// Copies the listed blocks (min(count, cap) of them) from the host's whole caches (hkeys / hvals: a row a position, rows
/// of krow / vrow bytes) to the staging caches (4 rows a block, in the list's order) and sets table[block] to the
/// block's place.  `grid` = the most blocks there can be (the call's tokens * kQsaStreamBlocks, at most cap).
void qsa_stream_gather(const void* hkeys, const void* hvals, size_t krow, size_t vrow, const int32_t* list,
                       const int32_t* count, int cap, int grid, int32_t* table, void* skeys, void* svals, void* stream);

/// Attention of the call's tokens (token t at position r = pos + t attends cells <= r): over every cell while
/// nv = (r + 1) / 4 <= 512, else over the cells of its 512 blocks sel[t][] and its tail cells 4nv .. r (up to 3).
/// Softmax of scale * q.k (scale = 1/16) over those cells, query head h uses KV head h / 8.  q [n][16][256] (normed
/// and roped), out [n][16][256] before the output gate.  kcache / vcache: rows of 512 values per position in the
/// format kv.  sel may be null when !qsa_needs_select(pos, n).  work: qsa_attend_work_floats(n) floats.
///
/// ring (--kv-stream): the rows are not all in kcache / vcache, see QsaStream.  split_n: the tokens of the whole call
/// when n is a part of it (the number of splits of a token's cells follows it, so a token's bits do not depend on how the
/// call was cut); 0: n.
void qsa_attend(const float* q, const void* kcache, const void* vcache, QsaKv kv, const int32_t* sel, float* out,
                float* work, float scale, int64_t pos, int n, void* stream, const QsaStream* ring = nullptr,
                int split_n = 0);

/// What qsa_attend_streamed() works in, all on the card but h_count: the table and the list (qsa_stream_plan), `cap`
/// blocks of staging (4 rows each in the format's rows), and one pinned int32.  cap must be at least
/// kQsaStreamTokens * kQsaStreamBlocks: that many tokens need no wait.
struct QsaStreamBuffers {
    int32_t* table = nullptr;
    int table_blocks = 0;
    int32_t* list = nullptr;
    int32_t* count = nullptr;
    int cap = 0;
    int32_t* h_count = nullptr;
    void* skeys = nullptr;
    void* svals = nullptr;
};
constexpr int kQsaStreamTokens = 16;

/// qsa_attend() for a call that reaches past a window of `window` cells (pos + n > window) when the caches are a ring
/// (kcache / vcache: ring_rows rows, row of cell c at c % ring_rows, the newest cells down to pos + n - ring_rows) and
/// the whole caches are in pinned RAM (hkeys / hvals, a row a cell): the blocks before the window that the tokens
/// attend are gathered once for the call into staging, and the attention reads them there.  A call of up to
/// kQsaStreamTokens tokens needs no wait; a longer one waits once to learn how many blocks its tokens need and, when
/// staging cannot hold them, goes on in parts of kQsaStreamTokens tokens.  A token's result is bit for bit the one
/// qsa_attend() gives it over a whole cache.
void qsa_attend_streamed(const float* q, const void* kcache, const void* vcache, const void* hkeys, const void* hvals,
                         QsaKv kv, const int32_t* sel, float* out, float* work, float scale, int64_t pos, int n,
                         int64_t window, int ring_rows, const QsaStreamBuffers& b, void* stream);

}  // namespace strata::poly

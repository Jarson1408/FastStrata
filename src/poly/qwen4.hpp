// src/poly/qwen4.hpp - Qwen4-35B-A3B (llama.cpp architecture "qwen4exp").
//
// The trunk of Qwen3.6-35B-A3B: 40 layers, three in four with the gated delta net, the fourth with attention, every
// FFN 256 routed experts (8 used) beside a gated shared one.  Three things are new.
//   * Hyper-connections.  The residual is four streams, not one; a small learned mixer (HC) reads the four and
//     gives the sublayer its one input, and a gate per stream says how much of the sublayer's output each stream
//     takes.  There is no norm in front of a sublayer and no output norm: the mixer is them.
//   * The attention (QSA) chooses its keys with a block indexer: dense up to 2,051 cells, then the 512 best blocks
//     of four cells and the incomplete block at the end.
//   * Per-layer embeddings (PLE) at layer 1: the last three tokens are hashed into rows of an 11.5 GB table, which
//     mixes with the four streams.
// One more block after the model's, with the attention, guesses a token ahead from the residual of all four streams.
//
// The geometry is the file's q4_lite shape, and load_geometry() refuses any other.  The forward pass runs the layers,
// the per-layer embedding and the output; the attention is dense up to 2,051 cells and past that picks its keys with the
// indexer (attend_sparse(), kernels_qsa.hpp); the block that guesses ahead is not run (it is left out at load).
//
// What a sequence has beside the gated delta nets' state and the attention caches' rows, and where it is saved:
//   * the indexer's pool, a pooled key (128 halves) for every block of four positions: 64 B a position a layer, rows of
//     the attention caches (a block's 256 B are four positions' 64 B), grown with the context, saved with
//     save_rows() / load_rows() like the keys and values.  A block that is not whole at a saved position is made again
//     when its last cell is read, from the ring;
//   * the indexer's ring, the raw keys of the last 16 positions of every attention layer (the members of a block that
//     is not whole, and what a window's rollback leaves right: a window is 8 tokens at most), in the state
//     (extra_bytes()), as are the PLE's conv history (the nine rows before the position) and the two token ids before it.
//     The PLE's history and the sequence's token ids are by position, so a window's rollback needs no work for them.
#pragma once

#include "engine.hpp"
#include "ple_table.hpp"
#include "strata/poly/kernels_ple.hpp"
#include "strata/poly/kernels_qsa.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace strata::poly {

/// The PLE module's constants, from the file's metadata, and where its table is.  The table is in the mapped file
/// and not in VRAM: a token's rows are read when it is fed.
struct Qwen4Ple {
    int layer = -1;                ///< the layer it runs at the start of (blk.<layer> has its weights)
    int ngram = 0;                 ///< the table is hashed from n-grams of 2 up to this many tokens
    int heads_per_ngram = 0;
    int n_heads = 0;               ///< (ngram - 1) * heads_per_ngram: rows a token reads
    int conv_kernel = 0;
    int head_dim = 0;              ///< a row's values (embedding_length_per_layer_input)
    int64_t eos_token = 0;         ///< ends an n-gram: the tokens before it are replaced by it
    int64_t image_token = 0;       ///< the token a picture's rows hash as
    std::vector<uint64_t> multipliers;     ///< per position in the n-gram
    std::vector<uint64_t> head_offsets;    ///< per head: its first row in the table
    std::vector<uint64_t> head_vocab;      ///< per head: its rows
    const uint8_t* table = nullptr;        ///< `table_rows` rows of `row_bytes` in the mapped second file, or null when
                                           ///< that file is not whole (--load-only)
    uint32_t table_type = 0;               ///< ggml type of a row (IQ4_NL)
    uint64_t table_rows = 0;
    size_t row_bytes = 0;
    uint64_t table_bytes = 0;              ///< what the tensor takes in its file
};

class Qwen4 final : public Engine {
public:
    size_t card_row_bytes() const override;
    void save_card_rows(int64_t first, int64_t n, uint8_t* dst) override;
    void load_card_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) override;
    /// The cache formats, not yet the attention's other speedups (they are for Qwen3.5 / 3.6's kernels).
    Capabilities capabilities() const override { return {true, true, false, false, true}; }
    const Qwen4Ple& ple() const { return ple_; }

protected:
    void load_geometry() override;
    void load_layer(int il) override;
    void load_output() override;
    void load_drafter() override;
    void begin_pass() override;
    void check_draft_block() override;
    std::string describe_geometry() const override;
    uint64_t cold_bytes() const override { return ple_.table_bytes; }
    size_t recurrent_floats() const override;
    bool snaps_spread() const override { return true; }   // the gated delta net's kernels are Qwen3.5's
    void save_layer(int il, int64_t pos, uint8_t* dst) override;
    void alloc_caches() override;
    void assign_scratch() override;
    int widest() const override;
    int streams() const override { return hc_; }
    void layer_head(Layer& L, int il, int n) override;
    void layer_tail(Layer& L, int il, int n) override;
    void output_rows(int first, int rows, float* h) override;
    void draft_step(int32_t token, int i) override;
    void shift_rows(ptrdiff_t by) override;
    size_t extra_bytes() const override;
    void load_extra(const uint8_t* src, int64_t pos) override;
    void route(int il, const float* logits, int32_t token, int* ids, float* w, float* tmp) const override;
    bool route_card(int il, int n, int32_t* ids, float* w) override;
    void moe_shared(const Layer& L, int il, int n) override;
    void block_attend(int64_t pos, int n) override;
    void block_rows(int64_t pos, int n) override;

private:
    /// One hyper-connection mixer: the gammas of its grouped norm (hc * n_embd, stream after stream), the matrix
    /// that takes the four normed streams (hc * n_embd wide) down to `rank` values and then to the `hc` weights that
    /// scatter the sublayer's output back (one tensor of rank + hc rows, the output mixer's has the rank rows
    /// alone), and the matrix that takes the rank back up to hc * n_embd gates.
    struct Hc {
        Dev norm, down, up;
    };

    /// A layer's weights beside the ones every architecture has (Layer), and its places in the state and caches.
    struct Block {
        bool gdn = false;   ///< the gated delta net; else attention (QSA)
        Hc hc_attn, hc_ffn;
        Dev wo;
        // gated delta net
        Dev wqkv, wz, conv, dt, a, alpha, beta, o_norm;
        float* past = nullptr;   ///< the convolution's: 3 * conv_dim
        float* s = nullptr;      ///< v_heads * s_dim * s_dim
        // attention
        Dev wq, wk, wv, q_norm, k_norm;
        Dev idx_q, idx_k, idx_q_norm, idx_k_norm;   ///< the block indexer's projections (BF16) and norms
        uint16_t* keys = nullptr;   ///< max_context rows of n_kv * head_dim: fp16, or Q8_0 with --kv-q8, or with
                                    ///< --kv-q4 Q4_0 values and Q4_0 or Q8_0 keys (kv_row())
        uint16_t* vals = nullptr;
        void* pool = nullptr;      ///< the indexer's pooled keys: 64 B (fp16) a position, a block's 256 B at its four
                                   ///< positions; grows with the context like keys and vals (kv_alloc)
        uint8_t* hkeys = nullptr;   ///< --kv-stream: the whole keys' and values' caches in pinned RAM (a row a position, as on
        uint8_t* hvals = nullptr;   ///< the card); keys and vals are then a ring of the newest rows (position mod ring_rows_)
        int64_t ring_lo = 0, ring_hi = 0;   ///< --kv-stream: the ring has the rows of the positions [ring_lo, ring_hi)
        float* ring = nullptr;     ///< the indexer's raw keys of the last kRing positions, by position mod kRing
        int slot = -1;             ///< which of extra_bytes()'s rings is this layer's
        Dev sh_gate_inp;   ///< the shared expert's gate
        // per-layer embeddings (the PLE layer only)
        Dev ple_key, ple_value, ple_norm_key, ple_norm_query, ple_norm_conv;
        uint16_t* ple_conv = nullptr;   ///< F16 [4, 8192], as the file has it (ple_block reads halves)
    };

    void hc_load(Hc& h, int il, const char* which);
    size_t kv_row(bool values = false) const;
    void hc_mix(const Hc& h, int n, float* inj);
    void gdn(Block& B, int n);
    void attn(Block& B, int64_t pos, int n);
    void store_rows(const float* src, bool values, Block& B, int64_t pos, int n);
    void ring_sync(Block& B, int64_t pos);
    void ring_fill(Block& B, int64_t from, int64_t to);
    void attend_streamed(Block& B, QsaKv kv, float scale, int64_t pos, int n);
    void attend_dense(Block& B, int64_t pos, int n);
    void attend_sparse(Block& B, int64_t pos, int n);
    void ple_run(Block& B, int n);

    std::vector<Block> blocks_;      ///< one a layer of layers_
    std::vector<uint8_t> recurrent_;   ///< per block of the file (the trunk's, then the draft block): the gated delta net
    std::vector<int> ratio_;           ///< per block: the indexer's cells to a block, 0 for a gated delta net layer
    int n_head_ = 0, n_kv_ = 0, head_dim_ = 0, n_rot_ = 0;
    float theta_scale_ = 0;   ///< a rotary pair turns by position * theta_scale^pair
    int sections_ = 1;        ///< the pairs the rotary embedding's three axes take in turn before they start over
    int s_dim_ = 0, k_heads_ = 0, v_heads_ = 0, d_inner_ = 0, conv_dim_ = 0;
    int hc_ = 0, hc_rank_ = 0;                         ///< streams, and the mixers' rank
    int idx_heads_ = 0, idx_dim_ = 0, idx_top_k_ = 0, kpool_ = 0;   ///< the indexer's heads, key length, blocks kept x
                                                                    ///< kpool_ cells, and cells to a block
    int n_gdn_ = 0, n_attn_ = 0;
    Qwen4Ple ple_;
    Hc head_hc_, mtp_head_hc_;   ///< the model's output mixer, and the draft block's

    /// The sequence's tokens by position, written at layer 1 (the PLE's n-gram hash reads the ones before a call).
    std::vector<int32_t> ple_tok_;
    std::vector<uint32_t> ple_rows_;
    PleHash ple_hash_;
    PleTable ple_table_;
    float* ple_ring_ = nullptr;   ///< the PLE conv's history on the card (kPleRing rows of 8192), by position
    float* h_ple_ = nullptr;      ///< pinned: a call's gathered rows
    void* ev_ple_ = nullptr;      ///< marks the copy out of h_ple_
    bool warned_dense_ = false;
    // --kv-stream: the newest opt_.kv_stream positions (and kStreamSlack more, for a window's rollback) of the attention
    // caches are a ring on the card, the whole caches are in pinned RAM (Block::hkeys), and a call's blocks that lie
    // before its window are gathered from there into staging for the attention to read (qsa_stream_plan / _gather).
    bool stream_ = false;
    int ring_rows_ = 0;
    int stage_cap_ = 0;                          ///< blocks the staging caches hold
    uint8_t *skeys_ = nullptr, *svals_ = nullptr;   ///< staging: 4 rows a block
    int32_t *stab_ = nullptr, *slist_ = nullptr, *scount_ = nullptr;   ///< block -> staging place, the blocks, how many
    int32_t* h_scount_ = nullptr;                ///< pinned: scount_'s copy for the host
    int stab_blocks_ = 0;
    /// STRATA_QWEN4_QSA: "auto" (default) the indexer's selection once a call reaches past 2,051 cells and the dense
    /// kernels below it; "always" the QSA attention kernel at every length; "dense" no indexer at all (the attention
    /// stays dense whatever the length: the model's differs past 2,051 cells).  For measuring.
    enum class Qsa { Dense, Auto, Always } qsa_ = Qsa::Auto;
    float freq_base_ = 0;     ///< the rotary base, which the indexer's rope uses with n_rot_
    int n_rings_ = 0;         ///< attention layers that have a ring (their slots in extra_bytes())
    int chunk_ = 1;   ///< tokens the attention takes at a time

    // device scratch
    float *hx_ = nullptr, *hct_ = nullptr, *hlo_ = nullptr, *hgate_ = nullptr;   ///< a mixer's normed streams, its
                                                                                 ///< low-rank product, silu of it, gates
    float *inj_a_ = nullptr, *inj_f_ = nullptr;   ///< the attention's and the FFN's scatter weights (the FFN's wait for its tail)
    float* ple_emb_ = nullptr;                    ///< a call's PLE rows
    float *proj_ = nullptr, *qkv_ = nullptr, *z_ = nullptr, *alpha_ = nullptr, *beta_ = nullptr, *gated_ = nullptr;
    float *qg_ = nullptr, *q_ = nullptr, *kraw_ = nullptr, *k_ = nullptr, *v_ = nullptr, *att_ = nullptr,
          *score_ = nullptr, *sg_ = nullptr;
    float *idxk_ = nullptr, *idxq_ = nullptr, *qidx_ = nullptr;   ///< the indexer's raw keys, raw queries, queries
    int32_t* sel_ = nullptr;   ///< the blocks each token of a call attends: n * 512
    float* qwork_ = nullptr;   ///< qsa_attend's partial sums
    float* awork_ = nullptr;   ///< a prompt batch's attention (attend_batch)
    uint16_t* deq_ = nullptr;  ///< --kv-q8, --kv-q4: a block of cache rows as fp16 for a prompt batch's products
};

}  // namespace strata::poly

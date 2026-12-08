// src/poly/ple_table.hpp - Qwen4's per-layer embedding (PLE), the host side for strata-poly.
//
// Two parts, both plain host C++17 with no CUDA and no ggml:
//
//   * PleHash  - the n-gram hash. For a token and its predecessors, the 16 row indexes of the PLE table (bigram heads
//                0..7, trigram heads 8..15). Every constant comes from the GGUF metadata through PleConfig.
//                Source of truth: llama.cpp mainline src/models/qwen4exp.cpp, llm_graph_input_qwen4exp_ple::set_input
//                (about L1308-1378 in the revision this was written against):
//
//                    img_tok = ple_image_token_id != 0 ? ple_image_token_id : ple_eos_token_id   // image positions
//                    ctx[0]  = token (or img_tok for an image position)
//                    for s = 1 .. n_gram-1:                                  // predecessor s positions back
//                        t   = cut ? NULL(-1) : prev[s]                      // prev[] oldest first, missing = -1
//                        cut = cut || t < 0 || t == eos
//                        ctx[s] = cut ? eos : t                              // an EOS cuts forward: it and everything older
//                    for n = 2 .. n_gram:                                    // n = 2 bigram heads, n = 3 trigram heads
//                        mixed = (u64)ctx[0]*mult[0]; mixed ^= (u64)ctx[j]*mult[j] for j = 1..n-1   // XOR, u64 wrap
//                        for g in 0..heads_per_ngram-1: h = (n-2)*heads_per_ngram + g
//                            row[h] = (int32)(mixed % head_vocab[h] + head_offset[h])
//
//                The token's OWN eos does not cut its own context (only predecessors are examined). A missing
//                predecessor (before the sequence start) reads as EOS. Token id 0 is a real token.
//
//   * PleTable - the rows. `per_layer_token_embd.weight` is [128, 160003584] IQ4_NL (72 bytes a row) in GGUF shard 2.
//                Mode Ram maps the shard (Windows CreateFileMapping/MapViewOfFile, POSIX mmap); mode Ssd reads 4 KiB
//                pages unbuffered (strata::platform::DirectFile: FILE_FLAG_NO_BUFFERING | OVERLAPPED on Windows,
//                O_DIRECT on Linux), rows deduplicated by page, a bounded number of reads in flight and a small
//                direct-mapped row cache. NEVER keep the shard mapped while reading it direct (Strata measured
//                311 -> 1,575 us a token): the two modes are exclusive inside one PleTable, and the Ssd mode parses the
//                header with plain reads and keeps no mapping.
//
// Output layout: `gather()` writes rows consecutively, 128 values each. A token's 16 rows are consecutive heads, so
// the output of a batch of n tokens is a row-major [n, 2048] matrix with the head dimension SLOWEST (head h's 128 values
// at [h*128, (h+1)*128)), which is what ggml_get_rows + ggml_reshape_2d(head_dim * n_heads, n_tokens) gives in mainline.
// Element type: F32 is what mainline gathers (ggml_get_rows of IQ4_NL gives F32) and so the bit-exact choice; F16 and
// BF16 (round to nearest even from that float) halve the upload where the GPU block reads half precision.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::poly {

inline constexpr uint32_t PLE_MAX_NGRAM = 8;     // LLAMA_MAX_PLE_NGRAM bound is checked in validate()
inline constexpr uint32_t PLE_MAX_HEADS = 64;

/// Everything the hash and the table need, from the GGUF metadata (`qwen4exp.ple.*`).
struct PleConfig {
    uint32_t ngram_size = 3;                 ///< qwen4exp.ple.ngram_size
    uint32_t heads_per_ngram = 8;            ///< qwen4exp.ple.heads_per_ngram
    uint32_t head_dim = 128;                 ///< qwen4exp.embedding_length_per_layer_input
    int32_t eos_token = 248044;              ///< qwen4exp.ple.eos_token_id
    int32_t image_token = 0;                 ///< qwen4exp.ple.image_token_id; 0 = key absent, the EOS id stands in
    std::vector<uint64_t> multipliers;       ///< qwen4exp.ple.layer_multipliers, ngram_size entries
    std::vector<uint64_t> head_offsets;      ///< qwen4exp.ple.head_offsets, n_heads entries
    std::vector<uint64_t> head_vocab_sizes;  ///< qwen4exp.ple.head_vocab_sizes, n_heads entries

    uint32_t n_heads() const { return (ngram_size - 1) * heads_per_ngram; }
    uint32_t emb_width() const { return n_heads() * head_dim; }   ///< 2048 for Qwen4
    /// The token an image position hashes as.
    int32_t image_stand_in() const { return image_token != 0 ? image_token : eos_token; }
    /// Rows the head ranges address: max(offset + vocab).
    uint64_t min_rows() const;

    /// The Qwen4-35B-A3B values of the real header (for tests and tools; the engine reads the GGUF).
    static PleConfig qwen4_defaults();
    /// Read the `*.ple.*` keys from a GGUF's header (shard 1). Arch prefix is found by suffix, so it is not hardcoded.
    static bool from_gguf(const std::string& gguf_path, PleConfig& out, std::string& err);
    /// Sizes consistent, ngram in [2, PLE_MAX_NGRAM], heads <= PLE_MAX_HEADS, vocab sizes non zero and offset + vocab <= INT32_MAX.
    bool validate(std::string& err) const;
};

class PleHash;

/// The last tokens of a sequence, for decoding. A fixed-size ring: pushing is O(1) and `rollback(k)` (a rejected
/// speculative window) is just a decrement, free up to `capacity() - ngram_size` positions back. Copyable (a snapshot
/// is a copy). Counts positions from the sequence start, so "no predecessor" is exact.
class PleRing {
public:
    static constexpr uint32_t kCapacity = 64;
    PleRing() = default;
    uint64_t size() const { return n_; }                ///< tokens pushed (= the next token's position)
    void push(int32_t tok) { buf_[n_ % kCapacity] = tok; ++n_; }
    /// Forget the last k pushed tokens. Valid for k <= min(size(), kCapacity - PLE_MAX_NGRAM).
    bool rollback(uint64_t k);
    void clear() { n_ = 0; }
    /// The token `back` positions before the next one (back = 1: the last pushed); -1 if before the sequence start.
    int32_t before(uint32_t back) const { return back <= n_ ? buf_[(n_ - back) % kCapacity] : -1; }
private:
    int32_t buf_[kCapacity] = {};
    uint64_t n_ = 0;
};

class PleHash {
public:
    PleHash() = default;
    explicit PleHash(const PleConfig& cfg);                 ///< cfg must validate(); throws std::invalid_argument otherwise
    uint32_t n_heads() const { return nh_; }
    const PleConfig& config() const { return cfg_; }

    /// One position. `prev` = the ngram_size-1 predecessors OLDEST FIRST (prev[n_prev-1] is the immediate one), -1 where
    /// missing. `tok` is the token itself (pass image_stand_in() for an image position). `out` gets n_heads() row indexes.
    void rows_one(int32_t tok, const int32_t* prev, uint32_t* out) const;

    /// A prompt batch: positions p0 .. p0+n-1 of the sequence `tokens[0 .. p0+n)` (the full history up to the batch's
    /// last token; positions before p0 are the predecessors). `is_image` (optional, indexed by absolute position, nonzero =
    /// an image position) makes those positions hash as image_stand_in() AND stand as that token when they are
    /// predecessors. Writes `out[i*n_heads() + h]`.
    void rows_batch(const int32_t* tokens, uint64_t p0, size_t n, uint32_t* out, const uint8_t* is_image = nullptr) const;

    /// Decode: the rows of `tok` at position ring.size(), from the ring's history. Does not push.
    void rows_next(const PleRing& ring, int32_t tok, uint32_t* out) const;

private:
    PleConfig cfg_;
    uint32_t nh_ = 0;
};

enum class PleMode { Ram, Ssd };
enum class PleOut { F32, F16, BF16 };

struct PleTableOptions {
    PleMode mode = PleMode::Ssd;
    uint32_t max_inflight = 256;       ///< Ssd: outstanding 4 KiB reads (decode needs <= 32, a prompt chunk wants 256)
    uint64_t cache_rows = 1u << 18;    ///< Ssd: direct-mapped raw-row cache, rows (x 72 B = 18.9 MB); 0 = off
    bool allow_partial = false;        ///< shard not fully downloaded: serve the rows that exist (rows() says how many)
    float scale = 1.0f;                ///< multiplied into every value unless the shard carries per_layer_token_embd.scale
};

struct PleStats {
    uint64_t gathers = 0, rows = 0, cache_hits = 0, pages_read = 0, bytes_read = 0;
};

class PleTable {
public:
    PleTable();
    ~PleTable();
    PleTable(const PleTable&) = delete;
    PleTable& operator=(const PleTable&) = delete;

    /// `shard_path` = the GGUF shard that holds per_layer_token_embd.weight (shard 2). `cfg` supplies head_dim and the row
    /// range the heads need (min_rows()); the tensor's shape, type (IQ4_NL) and size are checked against it.
    bool open(const std::string& shard_path, const PleConfig& cfg, const PleTableOptions& opt, std::string& err);
    void close();
    bool is_open() const;
    PleMode mode() const;
    uint64_t rows() const;             ///< rows served (the tensor's, or fewer with allow_partial)
    uint64_t tensor_rows() const;      ///< rows the tensor has
    uint32_t row_values() const;       ///< 128
    uint32_t row_bytes() const;        ///< 72 (IQ4_NL)
    float scale() const;               ///< the scale applied (the shard's per_layer_token_embd.scale, else the option)

    /// The rows `rows[0..n)` dequantised to `out`: n * row_values() elements of type `t`, row after row. Not thread-safe
    /// (one caller at a time: the Ssd mode's buffers and cache are shared). A row >= rows() is an error.
    bool gather(const uint32_t* rows, size_t n, void* out, PleOut t, std::string& err);
    /// The raw IQ4_NL bytes of the rows (n * row_bytes()), for tests.
    bool gather_raw(const uint32_t* rows, size_t n, uint8_t* out, std::string& err);
    /// A hint that these rows are about to be gathered. Ram: PrefetchVirtualMemory / madvise(WILLNEED); Ssd: the rows are
    /// read into the row cache now (blocking, one batched request).
    void prefetch(const uint32_t* rows, size_t n);

    PleStats stats() const;
    std::string report() const;

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

// ---- IQ4_NL helpers, public so tests and the GPU side's parity checks can use them ----
/// One IQ4_NL row of `n_values` (a multiple of 32): 18 bytes a block = fp16 scale + 16 bytes of nibbles; values 0..15 of
/// a block are the LOW nibbles of bytes 0..15, values 16..31 the HIGH nibbles (ggml's dequantize_row_iq4_nl).
void ple_iq4nl_dequant_row(const uint8_t* row, uint32_t n_values, float scale, float* out);
float ple_half_to_float(uint16_t h);
uint16_t ple_float_to_half(float f);      ///< round to nearest even
uint16_t ple_float_to_bf16(float f);      ///< round to nearest even (NaN stays NaN)

}  // namespace strata::poly

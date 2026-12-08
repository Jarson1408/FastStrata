// src/poly/qwen4.cpp - Qwen4-35B-A3B: the file's shape, every tensor bound, the caches, the layers' forward pass and the
// MoE's routing.  The reference for the math is llama.cpp mainline's qwen4exp graph (src/models/qwen4exp.cpp).  Not
// built yet: the indexer's selection of the attention's keys (the attention here is dense at every length) and the
// block that guesses ahead (MTP: it is left out at load).
#include "qwen4.hpp"

#include "runtime.hpp"
#include "strata/poly/kernels.hpp"
#include "strata/poly/kernels_hc.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace strata::poly {
namespace {

constexpr int kConv = 4;   // what conv4_silu is written for; checked at load
constexpr float kMinWeightSum = 6.103515625e-5f;   // the floor ggml's MoE graph puts under the gate sum
constexpr uint32_t kTypeIq4Nl = 20;                // ggml's IQ4_NL: a PLE row
constexpr uint32_t kTypeF16 = 1;
constexpr size_t kScoreFloats = size_t(16) << 20;  // the attention's scores of the tokens it takes at a time
constexpr int kRing = 16;   // the indexer's ring of raw keys: 4 + the longest window (8) that can be rolled back, and more
constexpr size_t kPoolRow = 64;   // bytes of the indexer's pool a position (a block's 128 halves over its four)
constexpr int kStreamSlack = 64;   // --kv-stream: rows of the ring beyond the window, for a window's rollback (8 tokens at most)
constexpr int kDeqRows = 2048;   // --kv-q8, --kv-q4: the cache rows a prompt batch's products take as fp16 at a time

[[noreturn]] void not_built() { throw std::runtime_error("qwen4: the block that guesses ahead is not built yet"); }

}  // namespace

void Qwen4::begin_pass() {
    blocks_.assign(layers_.size(), Block{});
    n_gdn_ = n_attn_ = 0;
}

void Qwen4::check_draft_block() {
    if (blocks_[(size_t) n_layer_].gdn)
        throw std::runtime_error("the block that guesses ahead is not one this engine runs; --no-draft loads "
                                 "the model without it");
}

// The shape this engine runs is the q4_lite shape of Qwen4-35B-A3B, which is what the kernels are written for
// (hyper-connections of four streams, an indexer of four heads, and so on).  A file of another shape is refused with
// the key that differs.
void Qwen4::load_geometry() {
    load_shape();
    // The block that guesses ahead reads the residual of all four streams (8192 values a token), which hn_ does not
    // hold, and its mixer is not built.  The model runs without it, as with --no-draft.
    if (draft_) {
        std::fprintf(stderr, "strata-poly: Qwen4: the block that guesses ahead (MTP) is not run yet; going on without it "
                             "(as --no-draft)\n");
        draft_ = false;
        block_ = nullptr;
        block_layer_ = false;
        dg_.reset();
    }
    const std::string arch = gg_->get("general.architecture")->s;
    auto find = [&](const char* key) { return meta_in(*gg_, key); };
    auto expect = [&](const char* key, int64_t got, int64_t want) {
        if (got != want)
            throw std::runtime_error("unsupported model: " + arch + "." + key + " is " + std::to_string(got) +
                                     ", this engine runs " + std::to_string(want) + " (the Qwen4-35B-A3B q4_lite shape)");
    };
    auto need = [](bool ok, const std::string& what) {
        if (!ok) throw std::runtime_error("unsupported model: " + what);
    };

    expect("block_count", shape_i("block_count"), 41);
    expect("nextn_predict_layers", shape_i("nextn_predict_layers"), 1);
    expect("embedding_length", n_embd_, 2048);
    expect("expert_count", n_expert_, 256);
    expect("expert_used_count", n_used_, 8);
    expect("expert_feed_forward_length", n_ff_exp_, 512);
    expect("expert_shared_feed_forward_length", n_ff_shexp_, 512);

    n_head_ = shape_i("attention.head_count");
    n_kv_ = shape_i("attention.head_count_kv");
    head_dim_ = shape_i("attention.key_length");
    const MetaValue* rot = find("rope.dimension_count");
    n_rot_ = rot ? (int) rot->u : head_dim_;
    expect("attention.head_count", n_head_, 16);
    expect("attention.head_count_kv", n_kv_, 2);
    expect("attention.key_length", head_dim_, 256);
    expect("attention.value_length", shape_i("attention.value_length"), 256);
    expect("rope.dimension_count", n_rot_, 64);
    need(!opt_.kv_q8 || head_dim_ % 32 == 0, "--kv-q8 needs heads of 32 values or a multiple of 32");
    need(!opt_.kv_q4 || (head_dim_ % 32 == 0 && n_kv_ * head_dim_ % 64 == 0),
         "--kv-q4 needs heads of 32 values or a multiple of 32, and rows of 64 values or a multiple of 64");

    s_dim_ = shape_i("ssm.state_size");
    k_heads_ = shape_i("ssm.group_count");
    v_heads_ = shape_i("ssm.time_step_rank");
    d_inner_ = shape_i("ssm.inner_size");
    conv_dim_ = 2 * k_heads_ * s_dim_ + d_inner_;
    expect("ssm.conv_kernel", shape_i("ssm.conv_kernel"), kConv);
    expect("ssm.state_size", s_dim_, 128);
    expect("ssm.group_count", k_heads_, 16);
    expect("ssm.time_step_rank", v_heads_, 32);
    expect("ssm.inner_size", d_inner_, 4096);

    hc_ = shape_i("hyper_connection.count");
    hc_rank_ = shape_i("hyper_connection.low_rank");
    expect("hyper_connection.count", hc_, 4);
    expect("hyper_connection.low_rank", hc_rank_, 256);

    idx_heads_ = shape_i("attention.indexer.head_count");
    idx_dim_ = shape_i("attention.indexer.key_length");
    idx_top_k_ = shape_i("attention.indexer.top_k");
    expect("attention.indexer.head_count", idx_heads_, 4);
    expect("attention.indexer.key_length", idx_dim_, 128);
    expect("attention.indexer.top_k", idx_top_k_, 2048);

    // the rotary embedding: as Qwen3.5's (three axes, a section of pairs each, the spare fourth empty)
    const MetaValue* sec = find("rope.dimension_sections");
    need(sec && sec->type == MetaType::ARRAY && sec->items.size() >= 3, "no rope.dimension_sections");
    int sections[4] = {}, covered = 0;
    for (size_t i = 0; i < 4 && i < sec->items.size(); ++i) covered += sections[i] = (int) sec->items[i].u;
    need(sections[0] == 11 && sections[1] == 11 && sections[2] == 10 && sections[3] == 0,
         arch + ".rope.dimension_sections is not [11, 11, 10, 0]");
    for (int pair = 0; pair < n_rot_ / 2; ++pair) {
        const int s = pair % covered;
        need(s < 3 * sections[s % 3], "the rotary embedding leaves pairs to an axis text has no position on");
    }
    sections_ = covered;
    freq_base_ = shape_f("rope.freq_base");
    theta_scale_ = std::pow(freq_base_, -2.f / (float) n_rot_);
    if (const char* e = std::getenv("STRATA_QWEN4_QSA")) {
        const std::string m = e;
        if (m == "dense") qsa_ = Qsa::Dense;
        else if (m == "always") qsa_ = Qsa::Always;
        else if (m != "auto" && !m.empty())
            throw std::runtime_error("STRATA_QWEN4_QSA is dense, auto or always");
    }

    // each block's kind: the file says it twice (which are recurrent, and the indexer's cells to a block), and the
    // two must agree
    const int blocks = n_layer_ + 1;
    const MetaValue* rec = find("attention.recurrent_layers");
    const MetaValue* ratios = find("attention.compress_ratios");
    need(rec && rec->type == MetaType::ARRAY && (int) rec->items.size() == blocks,
         arch + ".attention.recurrent_layers does not list the 41 blocks");
    need(ratios && ratios->type == MetaType::ARRAY && (int) ratios->items.size() == blocks,
         arch + ".attention.compress_ratios does not list the 41 blocks");
    recurrent_.assign((size_t) blocks, 0);
    ratio_.assign((size_t) blocks, 0);
    kpool_ = 0;
    for (int il = 0; il < blocks; ++il) {
        recurrent_[(size_t) il] = rec->items[(size_t) il].u != 0;
        ratio_[(size_t) il] = (int) ratios->items[(size_t) il].u;
        need(recurrent_[(size_t) il] == (ratio_[(size_t) il] == 0),
             "block " + std::to_string(il) + " is " + (recurrent_[(size_t) il] ? "recurrent" : "attention") + " but has " +
                 arch + ".attention.compress_ratios " + std::to_string(ratio_[(size_t) il]));
        if (ratio_[(size_t) il] == 0) continue;
        need(kpool_ == 0 || kpool_ == ratio_[(size_t) il], "the attention blocks have different compress ratios");
        kpool_ = ratio_[(size_t) il];
    }
    expect("attention.compress_ratios (attention blocks)", kpool_, 4);
    need(!recurrent_[(size_t) n_layer_], "the block that guesses ahead is a recurrent one");

    // per-layer embeddings: one layer, a table of the 16 heads' rows
    ple_ = Qwen4Ple{};
    const MetaValue* layers = find("ple.layers");
    need(layers && layers->type == MetaType::ARRAY && layers->items.size() == 1,
         arch + ".ple.layers does not list one layer");
    ple_.layer = (int) layers->items[0].u;
    need(ple_.layer >= 0 && ple_.layer < n_layer_ && recurrent_[(size_t) ple_.layer],
         arch + ".ple.layers names a layer that is not a recurrent one of the model's");
    expect("ple.layers[0]", ple_.layer, 1);
    ple_.ngram = shape_i("ple.ngram_size");
    ple_.heads_per_ngram = shape_i("ple.heads_per_ngram");
    ple_.conv_kernel = shape_i("ple.conv_kernel");
    ple_.head_dim = shape_i("embedding_length_per_layer_input");
    ple_.eos_token = (int64_t) shape_i("ple.eos_token_id");
    const MetaValue* image = find("ple.image_token_id");
    ple_.image_token = image ? (int64_t) image->u : ple_.eos_token;
    expect("ple.ngram_size", ple_.ngram, 3);
    expect("ple.heads_per_ngram", ple_.heads_per_ngram, 8);
    expect("ple.conv_kernel", ple_.conv_kernel, 4);
    expect("embedding_length_per_layer_input", ple_.head_dim, 128);
    ple_.n_heads = (ple_.ngram - 1) * ple_.heads_per_ngram;
    auto list = [&](const char* key, size_t n, std::vector<uint64_t>& out) {
        const MetaValue* v = find(key);
        need(v && v->type == MetaType::ARRAY && v->items.size() == n,
             arch + "." + key + " does not list " + std::to_string(n) + " values");
        out.clear();
        for (const MetaValue& x : v->items) out.push_back(x.u);
    };
    list("ple.layer_multipliers", (size_t) ple_.ngram, ple_.multipliers);
    list("ple.head_offsets", (size_t) ple_.n_heads, ple_.head_offsets);
    list("ple.head_vocab_sizes", (size_t) ple_.n_heads, ple_.head_vocab);
    uint64_t rows_needed = 0;
    for (int h = 0; h < ple_.n_heads; ++h) {
        need(ple_.head_vocab[(size_t) h] > 0 && ple_.head_offsets[(size_t) h] + ple_.head_vocab[(size_t) h] <= INT32_MAX,
             arch + ".ple.head_offsets / ple.head_vocab_sizes: head " + std::to_string(h) + " does not fit 32-bit rows");
        rows_needed = std::max(rows_needed, ple_.head_offsets[(size_t) h] + ple_.head_vocab[(size_t) h]);
    }

    // the table: in the file's second part, never uploaded
    const TensorInfo* table = gg_->find("per_layer_token_embd.weight");
    need(table != nullptr, "the GGUF has no tensor per_layer_token_embd.weight (is the second file of the model "
                           "next to the first?)");
    need(table->shape.size() == 2 && (int64_t) table->shape[0] == ple_.head_dim && table->shape[1] >= rows_needed &&
             table->type == kTypeIq4Nl,
         "per_layer_token_embd.weight is " + shape_of(*table) + ", expected [" + std::to_string(ple_.head_dim) + ", at least " +
             std::to_string(rows_needed) + "] IQ4_NL");
    ple_.table_type = table->type;
    ple_.table_rows = table->shape[1];
    ple_.table_bytes = tensor_payload_bytes(*table);
    ple_.row_bytes = (size_t) (ple_.table_bytes / ple_.table_rows);
    try {
        gg_->payload(*table);   // the whole table is in its file
        ple_.table = gg_->data(*table);
    } catch (const std::runtime_error&) {
        if (!opt_.load_only)
            throw std::runtime_error("per_layer_token_embd.weight does not fit its file: the model's second file (" +
                                     gg_->paths().back() + ") is not whole, it should hold " +
                                     std::to_string(ple_.table_bytes) + " bytes of the table");
        std::fprintf(stderr, "strata-poly: the model's second file is not whole; --load-only goes on without the PLE "
                             "table\n");
    }

    // this architecture puts no limit on a SwiGLU's inputs
    clamp_exp_.assign((size_t) n_layer_ + 1, INFINITY);
    clamp_shexp_ = clamp_exp_;
}

std::string Qwen4::describe_geometry() const {
    int gdn = 0, qsa = 0;
    for (int il = 0; il < n_layer_; ++il) (recurrent_[(size_t) il] ? gdn : qsa)++;
    std::string s;
    char b[512];
    auto add = [&](const char* fmt, auto... a) {
        std::snprintf(b, sizeof b, fmt, a...);
        s += b;
    };
    add("qwen4exp geometry:\n");
    add("  layers            %d (%d gated delta net, %d attention) + the draft block %s\n", n_layer_, gdn, qsa,
        draft_ ? "(loaded)" : "(not loaded)");
    add("  width             %d, vocabulary %d, RMS eps %g\n", n_embd_, n_vocab_, (double) rms_eps_);
    add("  attention         %d heads of %d, %d key/value heads, rotary %d of each (sections 11,11,10,0 -> %d pairs), "
        "theta scale %g\n", n_head_, head_dim_, n_kv_, n_rot_, sections_, (double) theta_scale_);
    add("  gated delta net   state %d, %d key groups, %d value heads, inner %d, conv %d (conv_dim %d)\n", s_dim_,
        k_heads_, v_heads_, d_inner_, kConv, conv_dim_);
    add("  hyper-connections %d streams, mixer rank %d\n", hc_, hc_rank_);
    add("  indexer           %d heads of %d, %d blocks of %d cells (top_k %d), dense up to %d cells\n", idx_heads_,
        idx_dim_, idx_top_k_ / kpool_, kpool_, idx_top_k_, idx_top_k_ + kpool_ - 1);
    add("  experts           %d, %d used, ff %d, shared ff %d\n", n_expert_, n_used_, n_ff_exp_, n_ff_shexp_);
    add("  PLE               layer %d, %d-grams, %d heads of %d, conv %d, EOS %lld, image %lld, multipliers %llu/%llu/%llu\n",
        ple_.layer, ple_.ngram, ple_.n_heads, ple_.head_dim, ple_.conv_kernel, (long long) ple_.eos_token,
        (long long) ple_.image_token, (unsigned long long) ple_.multipliers[0], (unsigned long long) ple_.multipliers[1],
        (unsigned long long) ple_.multipliers[2]);
    add("  PLE table         %llu rows x %zu B (%s), %.2f GiB, %s\n", (unsigned long long) ple_.table_rows, ple_.row_bytes,
        "IQ4_NL", (double) ple_.table_bytes / (1 << 30), ple_.table ? "in the mapped second file, not uploaded" : "NOT whole in its file");
    add("  attention caches  %zu B a position over %d layers with the options given (keys %zu + values %zu a layer)\n",
        card_row_bytes(), n_attn_, kv_row(), kv_row(true));
    return s;
}

// One mixer's weights.  The file fuses `down` and `inject` in one tensor, down's rows first, then inject's: llama.cpp
// mainline's build_hc_mix takes the first (rows - hc) of the product as the low-rank part and the last hc as the
// injection.
void Qwen4::hc_load(Hc& h, int il, const char* which) {
    const std::string pre = std::string("hc_") + which;
    const int64_t wide = (int64_t) hc_ * n_embd_;
    auto name = [&](const char* tail) { return pre + tail; };
    h.norm = upload(tensor(il, name("_norm.weight").c_str()), blk(il, name("_norm.weight").c_str()), wide, 1, kF32);
    h.up = upload(tensor(il, name("_up.weight").c_str()), blk(il, name("_up.weight").c_str()), hc_rank_, wide, kAnyMat);
    // one product for both, as mainline's: the first rank rows are the low-rank part, the last hc the injection
    h.down = upload(tensor(il, name("_down_inject.weight").c_str()), blk(il, name("_down_inject.weight").c_str()), wide,
                    hc_rank_ + hc_, kAnyMat);
}

void Qwen4::load_layer(int il) {
    Layer& L = layers_[(size_t) il];
    Block& B = blocks_[(size_t) il];
    auto f32 = [&](const char* n, int64_t a, int64_t b = 1) { return upload(tensor(il, n), blk(il, n), a, b, kF32); };
    auto mat = [&](const char* n, int64_t a, int64_t b) { return upload(tensor(il, n), blk(il, n), a, b, kAnyMat); };

    B.gdn = recurrent_[(size_t) il] != 0;
    L.fixed = false;   // the attention's launches are not capture-safe (the indexer's selection), so none is recorded
    hc_load(B.hc_attn, il, "attn");
    hc_load(B.hc_ffn, il, "ffn");

    if (B.gdn) {
        // the projection that gives the queries, keys and values and the one that gives the output's gate are one
        // tensor in the file: the qkv rows (conv_dim) first, then z's (d_inner); likewise beta's rows, then alpha's
        if (const TensorInfo* t = tensor(il, "attn_qkv_gate.weight")) {
            B.wqkv = upload_part(t, blk(il, "attn_qkv_gate.weight"), 0, conv_dim_, n_embd_, kAnyMat);
            B.wz = upload_part(t, blk(il, "attn_qkv_gate.weight"), conv_dim_, d_inner_, n_embd_, kAnyMat);
        } else {
            B.wqkv = mat("attn_qkv.weight", n_embd_, conv_dim_);
            B.wz = mat("attn_gate.weight", n_embd_, d_inner_);
        }
        B.conv = f32("ssm_conv1d.weight", kConv, conv_dim_);
        B.dt = f32("ssm_dt.bias", v_heads_);
        B.a = f32("ssm_a", v_heads_);
        if (const TensorInfo* t = tensor(il, "ssm_beta_alpha.weight")) {
            B.beta = upload_part(t, blk(il, "ssm_beta_alpha.weight"), 0, v_heads_, n_embd_, kAnyMat);
            B.alpha = upload_part(t, blk(il, "ssm_beta_alpha.weight"), v_heads_, v_heads_, n_embd_, kAnyMat);
        } else {
            B.beta = mat("ssm_beta.weight", n_embd_, v_heads_);
            B.alpha = mat("ssm_alpha.weight", n_embd_, v_heads_);
        }
        B.o_norm = f32("ssm_norm.weight", s_dim_);
        B.wo = mat("ssm_out.weight", d_inner_, n_embd_);
        ++n_gdn_;
    } else {
        // the query projection gives every head its query and then the gate of its output
        B.wq = mat("attn_q.weight", n_embd_, (int64_t) 2 * n_head_ * head_dim_);
        B.wk = mat("attn_k.weight", n_embd_, (int64_t) n_kv_ * head_dim_);
        B.wv = mat("attn_v.weight", n_embd_, (int64_t) n_kv_ * head_dim_);
        B.q_norm = f32("attn_q_norm.weight", head_dim_);
        B.k_norm = f32("attn_k_norm.weight", head_dim_);
        B.wo = mat("attn_output.weight", (int64_t) n_head_ * head_dim_, n_embd_);
        B.idx_q = mat("indexer.q_proj.weight", n_embd_, (int64_t) idx_heads_ * idx_dim_);
        B.idx_k = mat("indexer.k_proj.weight", n_embd_, idx_dim_);
        B.idx_q_norm = f32("indexer.q_norm.weight", idx_dim_);
        B.idx_k_norm = f32("indexer.k_norm.weight", idx_dim_);
        ++n_attn_;
    }
    if (il == ple_.layer) {
        const int64_t wide = (int64_t) hc_ * n_embd_;
        B.ple_key = mat("ple_key.weight", n_embd_, wide);
        B.ple_value = mat("ple_value.weight", n_embd_, n_embd_);
        B.ple_norm_key = f32("ple_norm_key.weight", wide);
        B.ple_norm_query = f32("ple_norm_query.weight", wide);
        B.ple_norm_conv = f32("ple_norm_conv.weight", wide);
        // the conv's taps stay halves, which is what ple_block reads: a copy of the file's F16 (or F32) tensor
        const TensorInfo* t = tensor(il, "ple_conv1d.weight");
        if (!t) throw std::runtime_error("the GGUF has no tensor " + blk(il, "ple_conv1d.weight"));
        const size_t count = (size_t) ple_.conv_kernel * (size_t) wide;
        if (t->elements() != count || (t->type != kTypeF16 && t->type != kTypeF32))
            throw std::runtime_error(t->name + " is " + shape_of(*t) + ", expected [4, 8192] F16 or F32");
        if (dense_) {   // the second pass
            std::vector<uint16_t> h(count);
            const uint8_t* src = (const uint8_t*) home(*t).data(*t);
            if (t->type == kTypeF16) std::memcpy(h.data(), src, count * sizeof(uint16_t));
            else
                for (size_t i = 0; i < count; ++i) {
                    float f;
                    std::memcpy(&f, src + i * sizeof(float), sizeof f);
                    h[i] = ple_float_to_half(f);
                }
            B.ple_conv = (uint16_t*) dmalloc(count * sizeof(uint16_t), "the PLE conv");
            ck(cudaMemcpy(B.ple_conv, h.data(), count * sizeof(uint16_t), cudaMemcpyHostToDevice), "weight upload");
            if (opt_.load_only) log_bound(blk(il, "ple_conv1d.weight"), shape_of(*t), "VRAM, as halves");
        }
        if (B.ple_key.type != kTypeBF16 || B.ple_value.type != kTypeBF16)
            throw std::runtime_error("the PLE's key and value matrices are not BF16 in this file");
    }
    load_moe(il);
    B.sh_gate_inp = f32("ffn_gate_inp_shexp.weight", n_embd_);
}

// There is no output norm: the output mixer (the same as a layer's, without the injection) takes its place.  The
// matrix is Q6_K in the file.
void Qwen4::load_output() {
    const int64_t wide = (int64_t) hc_ * n_embd_;
    if (opt_.load_only && dense_)
        log_bound("per_layer_token_embd.weight", "[" + std::to_string(ple_.head_dim) + ", " + std::to_string(ple_.table_rows) + "] IQ4_NL",
                  "host: the model's second file, mapped and never uploaded; 16 rows read per token");
    head_hc_.norm = upload(gg_->find("output_hc_norm.weight"), "output_hc_norm.weight", wide, 1, kF32);
    head_hc_.down = upload(gg_->find("output_hc_down.weight"), "output_hc_down.weight", wide, hc_rank_, kAnyMat);
    head_hc_.up = upload(gg_->find("output_hc_up.weight"), "output_hc_up.weight", hc_rank_, wide, kAnyMat);
    const TensorInfo* head = gg_->find("output.weight");
    output_ = upload(head ? head : gg_->find("token_embd.weight"), "output.weight", n_embd_, n_vocab_, kAnyMat);
}

// The draft block: beside its layer (load_layer(n_layer_)), the projection that joins the embedding of the token
// with the model's residual (per stream), the norms of the two, and the block's own output mixer.  hnorm is a gamma
// for each of the four streams.  The output matrix is the model's.
void Qwen4::load_drafter() {
    check_draft_block();
    const int64_t wide = (int64_t) hc_ * n_embd_;
    auto part = [&](const char* n, int64_t a, int64_t b, Want w) {
        return upload(tensor(n_layer_, n), blk(n_layer_, n), a, b, w);
    };
    d_proj_ = part("nextn.eh_proj.weight", 2 * n_embd_, n_embd_, kAnyMat);
    d_enorm_ = part("nextn.enorm.weight", n_embd_, 1, kF32);
    d_hnorm_ = part("nextn.hnorm.weight", wide, 1, kF32);
    mtp_head_hc_.norm = part("nextn.hc_head_norm.weight", wide, 1, kF32);
    mtp_head_hc_.down = part("nextn.hc_head_down.weight", wide, hc_rank_, kAnyMat);
    mtp_head_hc_.up = part("nextn.hc_head_up.weight", hc_rank_, wide, kAnyMat);
}

size_t Qwen4::recurrent_floats() const {
    return size_t(n_gdn_) * (size_t(3) * conv_dim_ + size_t(v_heads_) * s_dim_ * s_dim_);
}

// The hyper-connection mixers' input is four streams wide.
int Qwen4::widest() const { return std::max({hc_ * n_embd_, d_inner_, n_head_ * head_dim_}); }

// The attention layers' caches, and each recurrent layer's convolution and delta-rule state in state_.  The indexer's
// caches (selection is not built) and the PLE history in a state that is saved (WP11) are not here yet.
void Qwen4::alloc_caches() {
    const size_t past_n = size_t(3) * conv_dim_, s_n = size_t(v_heads_) * s_dim_ * s_dim_;
    const size_t row = kv_row();
    n_rings_ = 0;
    stream_ = opt_.kv_stream > 0;
    if (stream_) {
        if (opt_.kv_stream < 4096 || opt_.kv_stream % 4)
            throw std::runtime_error("--kv-stream takes a number of positions of 4096 or more, a multiple of 4");
        if (qsa_ == Qsa::Dense)
            throw std::runtime_error("--kv-stream reads the blocks the indexer selects: STRATA_QWEN4_QSA=dense has none");
        ring_rows_ = opt_.kv_stream + kStreamSlack;
        if (ring_rows_ >= opt_.max_context) {
            std::fprintf(stderr, "strata-poly: --kv-stream %d: the context (%d) fits the window, so the caches stay whole "
                                 "in VRAM\n", opt_.kv_stream, opt_.max_context);
            stream_ = false;
        }
    }
    float* st = state_;
    for (int il = 0; il < (int) blocks_.size(); ++il) {
        Block& B = blocks_[(size_t) il];
        if (!runs(il)) continue;
        if (B.gdn) {
            B.past = st;
            st += past_n;
            B.s = st;
            st += s_n;
        } else {
            B.keys = (uint16_t*) kv_alloc(row, 1, stream_ ? ring_rows_ : 0);
            B.vals = (uint16_t*) kv_alloc(kv_row(true), 1, stream_ ? ring_rows_ : 0);
            if (stream_ && !opt_.load_only) {
                B.hkeys = (uint8_t*) hmalloc((size_t) opt_.max_context * row, "the attention caches in pinned memory");
                B.hvals = (uint8_t*) hmalloc((size_t) opt_.max_context * kv_row(true), "the attention caches in pinned memory");
            }
            // the indexer: a block's pooled key (128 halves) for every four positions, grown with the context, and
            // the ring of the raw keys of the last positions (a block that is not whole yet has its members here)
            B.pool = kv_alloc(size_t(kQsaPool) * kPoolRow, kQsaPool);
            B.ring = (float*) dmalloc(qsa_ring_bytes(kRing), "the indexer's ring");
            ck(cudaMemset(B.ring, 0, qsa_ring_bytes(kRing)), "the indexer's ring");
            B.slot = n_rings_++;
        }
    }
    if (stream_ && !opt_.load_only) {
        stage_cap_ = kQsaStreamTokens * kQsaStreamBlocks;
        skeys_ = (uint8_t*) dmalloc((size_t) stage_cap_ * kQsaPool * row, "the streamed blocks' staging caches");
        svals_ = (uint8_t*) dmalloc((size_t) stage_cap_ * kQsaPool * kv_row(true), "the streamed blocks' staging caches");
        stab_blocks_ = opt_.max_context / kQsaPool + 2;
        stab_ = (int32_t*) dmalloc((size_t) stab_blocks_ * sizeof(int32_t), "the streamed blocks' table");
        slist_ = (int32_t*) dmalloc((size_t) stage_cap_ * sizeof(int32_t), "the streamed blocks' list");
        scount_ = (int32_t*) dmalloc(sizeof(int32_t), "the streamed blocks' count");
        h_scount_ = (int32_t*) hmalloc(sizeof(int32_t), "pinned memory");
    }
    chunk_ = (int) std::clamp<size_t>(kScoreFloats / ((size_t) n_head_ * opt_.max_context), 1, (size_t) rows_);

    // The PLE at layer 1: the n-gram hash, the table's rows (in RAM: a mapping of the model's second file), the
    // conv's history on the card, and the pinned buffer a call's rows pass through
    if (opt_.load_only) return;
    PleConfig cfg;
    std::string err;
    if (!PleConfig::from_gguf(gg_->paths().front(), cfg, err))
        throw std::runtime_error("the PLE's constants: " + err);
    ple_hash_ = PleHash(cfg);
    PleTableOptions to;
    to.mode = PleMode::Ram;
    if (!ple_table_.open(gg_->paths().back(), cfg, to, err))
        throw std::runtime_error("the PLE table: " + err);
    ple_ring_ = (float*) dmalloc(ple_history_bytes(), "the PLE history");
    ck(cudaMemset(ple_ring_, 0, ple_history_bytes()), "the PLE history");
    h_ple_ = (float*) hmalloc((size_t) rows_ * kPleEmbd * sizeof(float), "pinned memory");
    cudaEvent_t ev = nullptr;
    ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreate");
    ev_ple_ = ev;
    ple_tok_.assign((size_t) opt_.max_context, 0);
    ple_rows_.assign((size_t) rows_ * (size_t) ple_.n_heads, 0);
}

// Per-token buffers hold rows_ tokens, row after row.
void Qwen4::assign_scratch() {
    const size_t n = (size_t) rows_, heads = n * n_head_ * head_dim_, kv = n * n_kv_ * head_dim_;
    const size_t wide = (size_t) hc_ * n_embd_;
    hx_ = fbuf(n * wide);
    hct_ = fbuf(n * (size_t) (hc_rank_ + hc_));
    hlo_ = fbuf(n * (size_t) hc_rank_);
    hgate_ = fbuf(n * wide);
    inj_a_ = fbuf(n * (size_t) hc_);
    inj_f_ = fbuf(n * (size_t) hc_);
    ple_emb_ = fbuf(n * (size_t) kPleEmbd);

    proj_ = fbuf(n * conv_dim_);
    qkv_ = fbuf(n * conv_dim_);
    z_ = fbuf(n * d_inner_);
    alpha_ = fbuf(n * v_heads_);
    beta_ = fbuf(n * v_heads_);
    gated_ = fbuf(n * d_inner_);

    qg_ = fbuf(2 * heads);
    q_ = fbuf(heads);
    kraw_ = fbuf(kv);
    k_ = fbuf(kv);
    v_ = fbuf(kv);
    att_ = fbuf(heads);
    score_ = fbuf((size_t) chunk_ * n_head_ * opt_.max_context);
    sg_ = fbuf(n);
    idxk_ = fbuf(n * kQsaIdxDim);
    idxq_ = fbuf(n * kQsaIdxHeads * kQsaIdxDim);
    qidx_ = fbuf(n * kQsaIdxHeads * kQsaIdxDim);
    sel_ = (int32_t*) fbuf(n * kQsaTopBlocks);
    size_t work = 0;
    for (int t = 1; t <= 32; ++t) work = std::max(work, qsa_attend_work_floats(t));
    qwork_ = fbuf(work);
    if (rows_ >= kStageRows) awork_ = fbuf(heads + heads / 2 + 1 + 3 * n * n_head_);   // a prompt batch's attention
    if ((opt_.kv_q8 || opt_.kv_q4) && rows_ >= kStageRows)
        deq_ = (uint16_t*) fbuf((size_t) kDeqRows * n_kv_ * head_dim_);
}

// The FFN's scatter weights wait from a layer's head to its tail, row by row with the call's tokens.
void Qwen4::shift_rows(ptrdiff_t by) {
    Engine::shift_rows(by);
    inj_f_ += by * hc_;
}

// What a saved state holds beside the recurrent layers' (extra_bytes()): each attention layer's ring of the indexer's
// raw keys (kRing rows of 128 floats, by position mod kRing), then the PLE's conv history (the nine rows before the
// position) and the two tokens before it, which the n-gram hash reads.  The pooled keys are rows of the attention
// caches (card_row_bytes()), and a block that is not whole at the position is made again from the ring.
size_t Qwen4::extra_bytes() const {
    return size_t(n_rings_) * qsa_ring_bytes(kRing) + ple_snapshot_bytes() + 2 * sizeof(int32_t);
}

void Qwen4::load_extra(const uint8_t* src, int64_t pos) {
    for (const Block& B : blocks_) {
        if (!B.ring) continue;
        ck(cudaMemcpy(B.ring, src + size_t(B.slot) * qsa_ring_bytes(kRing), qsa_ring_bytes(kRing), cudaMemcpyHostToDevice),
           "load state");
    }
    if (!ple_ring_) return;   // --load-only
    src += size_t(n_rings_) * qsa_ring_bytes(kRing);
    ple_history_load(ple_ring_, pos, src, st_);
    int32_t last[2];
    std::memcpy(last, src + ple_snapshot_bytes(), sizeof last);
    for (int k = 0; k < 2; ++k)
        if (pos >= 2 - k && last[k] >= 0) ple_tok_[(size_t) (pos - 2 + k)] = last[k];
}

// A recurrent layer's convolution and delta-rule state lie one behind the other in state_ (alloc_caches()); an
// attention layer's ring, and the PLE's history with the last two tokens, lie behind state_ (extra_bytes()).
void Qwen4::save_layer(int il, int64_t pos, uint8_t* dst) {
    const Block& B = blocks_[(size_t) il];
    uint8_t* extra = dst + state_n_ * sizeof(float);
    if (B.ring)
        ck(cudaMemcpy(extra + size_t(B.slot) * qsa_ring_bytes(kRing), B.ring, qsa_ring_bytes(kRing), cudaMemcpyDeviceToHost),
           "save state");
    if (il == ple_.layer && ple_ring_) {
        extra += size_t(n_rings_) * qsa_ring_bytes(kRing);
        ple_history_save(ple_ring_, pos, extra, st_);
        int32_t last[2] = {-1, -1};
        for (int k = 0; k < 2; ++k)
            if (pos >= 2 - k) last[k] = ple_tok_[(size_t) (pos - 2 + k)];
        std::memcpy(extra + ple_snapshot_bytes(), last, sizeof last);
    }
    if (!B.past) return;
    const size_t n = size_t(3) * conv_dim_ + size_t(v_heads_) * s_dim_ * s_dim_;
    ck(cudaMemcpy(dst + (size_t) (B.past - state_) * sizeof(float), B.past, n * sizeof(float), cudaMemcpyDeviceToHost),
       "save state");
}

// A row of the keys' attention cache, or of the values': fp16, or with --kv-q8 its Q8_0 values and then their fp16
// scales, or with --kv-q4 its Q4_0 codes and their scales, the keys' with --kv-q4-keys q8 as Q8_0.
size_t Qwen4::kv_row(bool values) const {
    const size_t n = (size_t) n_kv_ * head_dim_;
    if (opt_.kv_q4) return values || opt_.kv_q4 == 4 ? n / 2 + n / 16 : n + n / 16;
    return opt_.kv_q8 ? n + n / 16 : n * sizeof(uint16_t);
}

size_t Qwen4::card_row_bytes() const { return (size_t) n_attn_ * (kv_row() + kv_row(true) + kPoolRow); }

void Qwen4::save_card_rows(int64_t first, int64_t n, uint8_t* dst) {
    if (first < 0 || n < 0 || first + n > opt_.max_context)
        throw std::logic_error("save_rows: the rows are outside the context");
    ck(cudaStreamSynchronize(cs(st_)), "save rows");
    for (const Block& B : blocks_) {
        if (!B.keys || n == 0) continue;
        for (const bool values : {false, true}) {
            const size_t row = kv_row(values), bytes = (size_t) n * row;
            if (stream_) std::memcpy(dst, (values ? B.hvals : B.hkeys) + (size_t) first * row, bytes);   // the whole cache
            else
                ck(cudaMemcpy(dst, (const uint8_t*) (values ? B.vals : B.keys) + (size_t) first * row, bytes,
                              cudaMemcpyDeviceToHost),
                   "save rows");
            dst += bytes;
        }
        // the indexer's pooled keys: a position's 64 B are a quarter of its block's
        ck(cudaMemcpy(dst, (const uint8_t*) B.pool + (size_t) first * kPoolRow, (size_t) n * kPoolRow,
                      cudaMemcpyDeviceToHost),
           "save rows");
        dst += (size_t) n * kPoolRow;
    }
}

void Qwen4::load_card_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) {
    if (from < 0 || first < from || n < 0 || first + n > from + count || first + n > opt_.max_context)
        throw std::logic_error("load_rows: the rows are outside what was saved");
    cover(first + n);
    ck(cudaStreamSynchronize(cs(st_)), "load rows");
    for (Block& B : blocks_) {
        if (!B.keys || n == 0) continue;
        for (const bool values : {false, true}) {
            const size_t row = kv_row(values), bytes = (size_t) n * row;
            if (stream_) {   // into the whole cache; the ring is filled from it at the next call (ring_sync())
                std::memcpy((values ? B.hvals : B.hkeys) + (size_t) first * row, src + (size_t) (first - from) * row, bytes);
                B.ring_hi = -1;
            } else {
                ck(cudaMemcpy((uint8_t*) (values ? B.vals : B.keys) + (size_t) first * row,
                              src + (size_t) (first - from) * row, bytes, cudaMemcpyHostToDevice),
                   "load rows");
            }
            src += (size_t) count * row;
        }
        ck(cudaMemcpy((uint8_t*) B.pool + (size_t) first * kPoolRow, src + (size_t) (first - from) * kPoolRow,
                      (size_t) n * kPoolRow, cudaMemcpyHostToDevice),
           "load rows");
        src += (size_t) count * kPoolRow;
    }
}

// What ggml's MoE graph does for this model (llama.cpp's build_moe_ffn with a softmax gate over every expert's
// score, the n_used most likely, weights made to sum to one, no scale): Qwen3.6's routing, to the bit.
void Qwen4::route(int, const float* logits, int32_t, int* ids, float* w, float* probs) const {
    float mx = logits[0];
    for (int e = 1; e < n_expert_; ++e) mx = std::max(mx, logits[e]);
    double all = 0.0;
    for (int e = 0; e < n_expert_; ++e) all += probs[e] = std::exp(logits[e] - mx);
    const float inv = (float) (1.0 / all);
    float sum = 0.f;
    for (int k = 0; k < n_used_; ++k) {
        int best = 0;
        for (int e = 1; e < n_expert_; ++e)
            if (probs[e] > probs[best]) best = e;
        ids[k] = best;
        w[k] = probs[best] * inv;
        sum += w[k];
        probs[best] = -1.f;
    }
    const float denom = std::max(sum, kMinWeightSum);
    for (int k = 0; k < n_used_; ++k) w[k] /= denom;
}

bool Qwen4::route_card(int, int n, int32_t* ids, float* w) {
    route_rows(rl_, n_expert_, n_used_, n, 0, 1.f, nullptr, nullptr, true, 0.f, ids, w, st_);
    return true;
}

// The shared expert, times the sigmoid of its own gate (mainline's build_layer_ffn).  It runs on the GPU while the
// host routes.  The input (xn_) is the mixer's output: the FFN has no norm of its own.
void Qwen4::moe_shared(const Layer& L, int il, int n) {
    lin(L.sh_gate, xn_, g_, n, xq_);
    lin(L.sh_up, xn_, u_, n, xq_);
    swiglu_clamp(g_, u_, h_, n * n_ff_shexp_, clamp_shexp_[(size_t) il], st_);
    lin(L.sh_down, h_, fo_, n);
    lin(blocks_[(size_t) il].sh_gate_inp, xn_, sg_, n);
    mul_sigmoid(fo_, sg_, n_embd_, n, 1, true, st_);
}

// ---- the forward pass ----

// The layer-1 per-layer embedding, on the residual before the layer's attention mixer reads it.  The rows of the
// tokens' n-grams are gathered on the host (the hash reads the tokens before this call, which are kept by position)
// and go to the card through a pinned buffer.
void Qwen4::ple_run(Block& B, int n) {
    if (!ple_table_.is_open()) throw std::logic_error("qwen4: the PLE table is not open");
    if (!tok_) throw std::logic_error("qwen4: a layer runs without the tokens it is for");
    if (pos_ < 0 || pos_ + n > (int64_t) ple_tok_.size()) throw std::runtime_error("the context is full");
    std::copy(tok_, tok_ + n, ple_tok_.begin() + pos_);
    ple_hash_.rows_batch(ple_tok_.data(), (uint64_t) pos_, (size_t) n, ple_rows_.data());
    ck(cudaEventSynchronize((cudaEvent_t) ev_ple_), "the PLE rows");   // the last copy out of h_ple_ is done
    std::string err;
    if (!ple_table_.gather(ple_rows_.data(), (size_t) n * (size_t) ple_.n_heads, h_ple_, PleOut::F32, err))
        throw std::runtime_error("the PLE table: " + err);
    ck(cudaMemcpyAsync(ple_emb_, h_ple_, (size_t) n * kPleEmbd * sizeof(float), cudaMemcpyHostToDevice, cs(st_)),
       "the PLE rows");
    ck(cudaEventRecord((cudaEvent_t) ev_ple_, cs(st_)), "the PLE rows");
    const PleWeights w{(const uint16_t*) B.ple_key.p, (const uint16_t*) B.ple_value.p, fp(B.ple_norm_key),
                       fp(B.ple_norm_query), fp(B.ple_norm_conv), B.ple_conv};
    // the buffers a mixer fills later are free here
    const PleScratch s{hgate_, ao_, inj_a_};
    ple_block(w, s, ple_emb_, r_, ple_ring_, pos_, nullptr, n, rms_eps_, st_);
    dbg("ple", ple_.layer, r_, kPleWidth);
}

// A mixer's second half, from its four normed streams (hx_): the product with `down` (the low-rank part, and for a
// layer's mixers the injection weights after it), silu of the first, the gates, and the mean of the streams times
// their sigmoid, which is the sublayer's input (xn_).  `inj` gets the scatter weights; null for the
// output mixer.
void Qwen4::hc_mix(const Hc& h, int n, float* inj) {
    lin(h.down, hx_, hct_, n);
    hc4_silu(hct_, h.down.n_out, hlo_, inj, n, st_);
    lin(h.up, hlo_, hgate_, n);
    hc4_mix(hx_, hgate_, xn_, n, st_);
}

// The gated delta net.  One projection gives the queries, keys and values, which a convolution over the last
// four tokens mixes; another gives the gate of the output, which is a sigmoid here and not Qwen3.5's silu.
void Qwen4::gdn(Block& B, int n) {
    lin(B.wqkv, xn_, proj_, n, xq_);
    lin(B.wz, xn_, z_, n, xq_);
    lin(B.alpha, xn_, alpha_, n, xq_);
    lin(B.beta, xn_, beta_, n, xq_);
    conv4_silu(proj_, B.past, fp(B.conv), qkv_, conv_dim_, n, st_,
               snap_bits_ ? snap_at_ + (B.past - state_) : nullptr, rec_n_, snap_bits_);
    gdn_step(qkv_, alpha_, beta_, fp(B.dt), fp(B.a), B.s, z_, fp(B.o_norm), gated_, s_dim_, v_heads_, k_heads_, n,
             rms_eps_, st_, snap_bits_ ? snap_at_ + (B.s - state_) : nullptr, rec_n_, snap_bits_, true);
    lin(B.wo, gated_, ao_, n);
}

// The attention over the cache: n queries from position `pos` against the rows the cache has.  A query that sees
// more than idx_top_k_ + kpool_ - 1 = 2,051 cells attends the 512 best blocks of four cells (by the indexer) and the
// incomplete block at the end (attend_sparse()); up to that many cells the model attends every cell, which is
// attend_dense().
void Qwen4::attend_sparse(Block& B, int64_t pos, int n) {
    const float scale = 1.f / std::sqrt((float) head_dim_);
    if (qsa_needs_select(pos, n)) {
        lin(B.idx_q, xn_, idxq_, n);
        qsa_idx_query(idxq_, fp(B.idx_q_norm), qidx_, rms_eps_, freq_base_, n_rot_, pos, n, st_);
        const size_t score_n = (size_t) chunk_ * n_head_ * opt_.max_context;
        qsa_select(qidx_, B.pool, false, score_, (int) ((pos + n) / kQsaPool), score_n, sel_, pos, n, st_);
    }
    const QsaKv kv = opt_.kv_q4 ? (opt_.kv_q4 == 8 ? QsaKv::Q4V : QsaKv::Q4) : opt_.kv_q8 ? QsaKv::Q8 : QsaKv::F16;
    // with --kv-stream, a call that ends inside the window (cells < the ring's rows) reads the ring as a whole cache
    if (stream_ && pos + n > opt_.kv_stream) attend_streamed(B, kv, scale, pos, n);
    else qsa_attend(q_, B.keys, B.vals, kv, sel_, att_, qwork_, scale, pos, n, st_);
}

// --kv-stream: the call's tokens attend the rows of the window from the ring and the others from staging
// (qsa_attend_streamed(): the blocks before the window that any token selects are listed once and copied from the host's
// cache; the same bytes the attention would read in a whole cache, so the same bits).
void Qwen4::attend_streamed(Block& B, QsaKv kv, float scale, int64_t pos, int n) {
    QsaStreamBuffers b;
    b.table = stab_;
    b.table_blocks = stab_blocks_;
    b.list = slist_;
    b.count = scount_;
    b.cap = stage_cap_;
    b.h_count = h_scount_;
    b.skeys = skeys_;
    b.svals = svals_;
    qsa_attend_streamed(q_, B.keys, B.vals, B.hkeys, B.hvals, kv, sel_, att_, qwork_, scale, pos, n, opt_.kv_stream, ring_rows_, b, st_);
}

// --kv-stream: a cache row of the ring is the row of a position mod ring_rows_.  The ring holds the rows of the positions
// [ring_lo, ring_hi) of this layer; a call at `pos` reads the last opt_.kv_stream before it (and its own), so when the
// ring lacks some of them (a rollback of more than the slack, another sequence's rows, load_rows) they are copied again
// from the whole cache in pinned RAM.
void Qwen4::ring_sync(Block& B, int64_t pos) {
    const int64_t lo = std::max<int64_t>(0, pos - opt_.kv_stream);
    if (B.ring_lo <= lo && pos <= B.ring_hi) return;
    ring_fill(B, lo, pos);
    B.ring_lo = lo;
    B.ring_hi = pos;
}

void Qwen4::ring_fill(Block& B, int64_t from, int64_t to) {
    for (const bool values : {false, true}) {
        const size_t row = kv_row(values);
        uint8_t* ring = (uint8_t*) (values ? B.vals : B.keys);
        const uint8_t* host = values ? B.hvals : B.hkeys;
        for (int64_t p = from; p < to;) {
            const int64_t slot = p % ring_rows_, m = std::min<int64_t>(to - p, ring_rows_ - slot);
            ck(cudaMemcpyAsync(ring + (size_t) slot * row, host + (size_t) p * row, (size_t) m * row, cudaMemcpyHostToDevice,
                               cs(st_)),
               "the ring's refill");
            p += m;
        }
    }
}

// The n tokens' keys or values (rows of src) into the cache at `pos`.  With --kv-stream: into the ring, in one or two
// pieces where it wraps, and the same rows go to the whole cache in pinned RAM.
void Qwen4::store_rows(const float* src, bool values, Block& B, int64_t pos, int n) {
    const int w = n_kv_ * head_dim_;
    uint8_t* dst = (uint8_t*) (values ? B.vals : B.keys);
    const auto put = [&](const float* x, uint8_t* d, int64_t p0, int m) {
        if (opt_.kv_q4) {
            if (!values && opt_.kv_q4 == 8) store_q8(x, d, w, p0, nullptr, m, st_);
            else store_q4(x, d, w, p0, nullptr, m, st_);
        } else if (opt_.kv_q8) {
            store_q8(x, d, w, p0, nullptr, m, st_);
        } else {
            store_f16(x, (uint16_t*) d, w, p0, m, st_);
        }
    };
    if (!stream_) {
        put(src, dst, pos, n);
        return;
    }
    const size_t row = kv_row(values);
    uint8_t* host = values ? B.hvals : B.hkeys;
    for (int t = 0; t < n;) {
        const int64_t slot = (pos + t) % ring_rows_;
        const int m = (int) std::min<int64_t>(n - t, ring_rows_ - slot);
        put(src + (size_t) t * w, dst + (size_t) slot * row, 0, m);
        ck(cudaMemcpyAsync(host + (size_t) (pos + t) * row, dst + (size_t) slot * row, (size_t) m * row,
                           cudaMemcpyDeviceToHost, cs(st_)),
           "the attention cache's copy");
        t += m;
    }
}

void Qwen4::attend_dense(Block& B, int64_t pos, int n) {
    if (!warned_dense_ && qsa_ == Qsa::Dense && pos + n > (int64_t) idx_top_k_ + kpool_ - 1) {
        warned_dense_ = true;
        std::fprintf(stderr, "strata-poly: Qwen4: the context is past %d cells, where the model's attention picks its keys "
                             "with the indexer; STRATA_QWEN4_QSA=dense keeps it dense, which differs from the model\n",
                     idx_top_k_ + kpool_ - 1);
    }
    const float scale = 1.f / std::sqrt((float) head_dim_);
    // a prompt batch through cuBLAS; a few tokens with the kernels that give a token the same bits in any company
    const size_t score_n = (size_t) chunk_ * n_head_ * opt_.max_context;
    const auto* kq = (const uint8_t*) B.keys;
    const auto* vq = (const uint8_t*) B.vals;
    if (opt_.kv_q4 && n >= kStageRows)
        attend_batch_q4(blas_, q_, kq, vq, opt_.kv_q4 == 8, deq_, kDeqRows, pos, n, score_, score_n, awork_, att_,
                        head_dim_, n_head_, n_kv_, scale, st_);
    else if (opt_.kv_q4)
        attend_q4(q_, kq, vq, opt_.kv_q4 == 8, pos, n, score_, chunk_, att_, head_dim_, n_head_, n_kv_, scale, st_, 0, 0,
                  false, nullptr, 0, false, score_n);
    else if (opt_.kv_q8 && n >= kStageRows)
        attend_batch_q8(blas_, q_, kq, vq, deq_, kDeqRows, pos, n, score_, score_n, awork_, att_, head_dim_, n_head_,
                        n_kv_, scale, st_);
    else if (opt_.kv_q8)
        attend_q8(q_, kq, vq, pos, n, score_, chunk_, att_, head_dim_, n_head_, n_kv_, scale, st_, 0, 0, false, nullptr,
                  0, false, score_n);
    else if (n >= kStageRows)
        attend_batch(blas_, q_, B.keys, B.vals, pos, n, score_, score_n, awork_, att_, head_dim_, n_head_, n_kv_, scale,
                     st_);
    else
        attend(q_, B.keys, B.vals, pos, n, score_, chunk_, att_, head_dim_, n_head_, n_kv_, scale, st_, 0, 0, false,
               nullptr, 0, false, score_n);
}

// The attention layer: queries (with the output's gate beside each head's), keys and values of the n tokens from
// position `pos` from the mixer's output (xn_, xq_); their keys and values go in the cache, rotated by the position;
// the output is gated by a sigmoid.
void Qwen4::attn(Block& B, int64_t pos, int n) {
    lin(B.wq, xn_, qg_, n, xq_);
    head_norm_rope(qg_, 2 * head_dim_, fp(B.q_norm), q_, head_dim_, n_head_, n_rot_, theta_scale_, pos, n, rms_eps_, st_,
                   nullptr, nullptr, sections_, nullptr);
    lin(B.wk, xn_, kraw_, n, xq_);
    head_norm_rope(kraw_, head_dim_, fp(B.k_norm), k_, head_dim_, n_kv_, n_rot_, theta_scale_, pos, n, rms_eps_, st_,
                   nullptr, nullptr, sections_, nullptr);
    lin(B.wv, xn_, v_, n, xq_);
    if (stream_) ring_sync(B, pos);
    store_rows(k_, false, B, pos, n);
    store_rows(v_, true, B, pos, n);
    if (stream_) {
        B.ring_hi = pos + n;
        B.ring_lo = std::max<int64_t>(B.ring_lo, pos + n - ring_rows_);
    }
    if (qsa_ == Qsa::Dense) {
        attend_dense(B, pos, n);
    } else {
        // the pooled keys are made from the first token on, whatever the length
        lin(B.idx_k, xn_, idxk_, n);
        qsa_idx_store(idxk_, B.ring, kRing, B.pool, false, fp(B.idx_k_norm), rms_eps_, freq_base_, n_rot_, pos, n, st_);
        if (qsa_ == Qsa::Always || qsa_needs_select(pos, n)) attend_sparse(B, pos, n);
        else attend_dense(B, pos, n);
    }
    mul_sigmoid(att_, qg_ + head_dim_, head_dim_, n * n_head_, 2 * head_dim_, false, st_);
    lin(B.wo, att_, ao_, n);
}

// A layer from its input to its router's copy.  The residual is four streams: a mixer reads them and gives the
// sublayer its one input; the sublayer's output goes back into each stream by that stream's weight.  A prompt batch's
// MoE (moe_rows) does its own routing.
void Qwen4::layer_head(Layer& L, int il, int n) {
    Block& B = blocks_[(size_t) il];
    if (il == ple_.layer) ple_run(B, n);
    hc4_norm(r_, fp(B.hc_attn.norm), hx_, n, rms_eps_, st_);
    hc_mix(B.hc_attn, n, inj_a_);
    kernels::native_quantize_q8_1(xn_, xq_, n_embd_ * n, 1, st_);
    dbg("attn_in", il, xn_, n_embd_);
    if (B.gdn) gdn(B, n);
    else attn(B, pos_, n);
    dbg("attn", il, ao_, n_embd_);
    hc4_post_norm(r_, ao_, nullptr, inj_a_, fp(B.hc_ffn.norm), hx_, n, rms_eps_, st_);
    hc_mix(B.hc_ffn, n, inj_f_);
    kernels::native_quantize_q8_1(xn_, xq_, n_embd_ * n, 1, st_);
    dbg("ffn_in", il, xn_, n_embd_);
    if (!batched(L, n)) moe_router(L, n);
}

void Qwen4::layer_tail(Layer&, int il, int n) {
    hc4_post(r_, fo_, nullptr, inj_f_, n, st_);
    dbg("layer_out", il, r_, kPleWidth);
}

// There is no output norm: the output mixer takes its place, and the matrix reads its mean of the four streams.
void Qwen4::output_rows(int first, int rows, float* h) {
    hc4_norm(r_ + (size_t) first * hc_ * n_embd_, fp(head_hc_.norm), hx_, rows, rms_eps_, st_);
    lin(head_hc_.down, hx_, hct_, rows);
    hc4_silu(hct_, hc_rank_, hlo_, nullptr, rows, st_);
    lin(head_hc_.up, hlo_, hgate_, rows);
    hc4_mix(hx_, hgate_, h, rows, st_);
}

void Qwen4::draft_step(int32_t, int) { not_built(); }
void Qwen4::block_attend(int64_t, int) { not_built(); }
void Qwen4::block_rows(int64_t, int) { not_built(); }

}  // namespace strata::poly

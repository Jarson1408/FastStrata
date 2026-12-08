// src/poly/ple_table_test.cpp - tests of ple_table.{hpp,cpp}. No GPU. The first parts need no model; the vectors
// come from test_scripts/qwen4_ple_ref.py (an independent transcription of llama.cpp mainline).
//
//   ple_table_test --vectors DIR [--shard SHARD2.gguf [--partial]] [--bench] [--bench-rows N]
//
// DIR holds the files `qwen4_ple_ref.py gen-hash|gen-dequant|shard-rows` wrote. With --shard the real PLE table is
// compared in both modes against the python dequant of the same rows (idx.bin, shard_deq.bin).
#include "ple_table.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace strata::poly;

static int g_fail = 0, g_checks = 0;
#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        ++g_checks;                                                            \
        if (!(cond)) {                                                         \
            ++g_fail;                                                          \
            std::printf("FAIL %s:%d: %s  ", __FILE__, __LINE__, #cond);        \
            std::printf(__VA_ARGS__);                                          \
            std::printf("\n");                                                 \
        }                                                                      \
    } while (0)

static double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static std::vector<uint8_t> read_file(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) { std::printf("cannot read %s\n", p.c_str()); std::exit(2); }
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

// ------------------------------------------------------------------------------------------------ hash tests

static void check_case_file(const PleHash& hash, const std::string& path, const char* label) {
    std::ifstream f(path);
    if (!f) { std::printf("cannot read %s\n", path.c_str()); std::exit(2); }
    std::string line;
    int n = 0, bad = 0, nh = (int) hash.n_heads();
    while (std::getline(f, line)) {
        std::istringstream is(line);
        size_t L;
        is >> L;
        std::vector<int32_t> toks(L);
        for (auto& t : toks) is >> t;
        std::vector<uint32_t> want(nh), got(nh), got2(nh);
        for (auto& r : want) is >> r;
        hash.rows_batch(toks.data(), L - 1, 1, got.data());
        PleRing ring;
        for (size_t i = 0; i + 1 < L; ++i) ring.push(toks[i]);
        hash.rows_next(ring, toks[L - 1], got2.data());
        ++n;
        if (got != want || got2 != want) {
            if (bad++ < 3) std::printf("  mismatch in %s case %d (L=%zu)\n", label, n, L);
        }
    }
    CHECK(bad == 0, "%s: %d of %d cases differ", label, bad, n);
    std::printf("hash %-8s %6d cases, %d mismatches\n", label, n, bad);
}

static void test_hash(const std::string& dir) {
    const PleConfig cfg = PleConfig::qwen4_defaults();
    std::string err;
    CHECK(cfg.validate(err), "%s", err.c_str());
    CHECK(cfg.n_heads() == 16 && cfg.emb_width() == 2048 && cfg.min_rows() == 160003086ull, "geometry %u %u %llu", cfg.n_heads(), cfg.emb_width(), (unsigned long long) cfg.min_rows());
    PleHash hash(cfg);

    // hand-computed rows (python ints, written out by hand, see qwen4_ple_ref.py rows_at): [0] = ctx {0, eos, eos}, [5,5,5], [1, eos, 2]
    {
        const int32_t t0[] = {0};
        const uint32_t w0[16] = {2302223, 15210690, 28928934, 36925261, 47242277, 58161622, 62927153, 79927430, 83909867, 94588045, 106037790, 116326396, 121003881, 136607422, 146051848, 155862012};
        uint32_t o[16];
        hash.rows_batch(t0, 0, 1, o);
        CHECK(std::memcmp(o, w0, sizeof o) == 0, "hand [0]");
        const int32_t t1[] = {5, 5, 5};
        const uint32_t w1[16] = {6860281, 15446608, 26882306, 30459442, 44037059, 53323593, 63333853, 76198961, 85222282, 91930172, 102053721, 118761942, 121039096, 138885980, 147995060, 158243351};
        hash.rows_batch(t1, 2, 1, o);
        CHECK(std::memcmp(o, w1, sizeof o) == 0, "hand [5,5,5]");
        const int32_t t2[] = {1, 248044, 2};
        const uint32_t w2[16] = {2292733, 13034254, 21885208, 31230939, 42897215, 58410976, 67497317, 70440500, 81164627, 96060832, 100164380, 114671145, 124972898, 137606593, 149548413, 154668962};
        hash.rows_batch(t2, 2, 1, o);
        CHECK(std::memcmp(o, w2, sizeof o) == 0, "hand [1,eos,2]");
        // bigram head 0 of [0] written out: mixed = (0*m0) ^ (eos*m1) = 4987935063290916060; % 10000019 + 0 = 2302223
        const uint64_t m = (uint64_t) 0 * cfg.multipliers[0] ^ (uint64_t) 248044 * cfg.multipliers[1];
        CHECK(m == 4987935063290916060ull && m % 10000019ull == 2302223ull, "mixed %llu", (unsigned long long) m);
    }
    // structure: the properties the Strata header lists as traps
    {
        uint32_t a[16], b[16];
        // the token's own EOS does not cut: [x, y, EOS] vs [x, y, EOS-as-predecessor] differ; a position's own EOS is hashed as is
        const int32_t s1[] = {7, 9, 248044};
        hash.rows_batch(s1, 2, 1, a);
        const int32_t s2[] = {248044, 9, 3};    // eos two back: cuts forward, ctx = {3, 9, eos}? no: eos is oldest -> position 2 sees prev {eos, 9}
        hash.rows_batch(s2, 2, 1, b);
        CHECK(std::memcmp(a, b, sizeof a) != 0, "own eos vs older eos");
        // an EOS older than the immediate predecessor cuts forward: ctx {3, 9, eos}; with 9 replaced by anything older than the eos nothing changes
        const int32_t c1[] = {1, 248044, 9, 3};
        const int32_t c2[] = {2, 248044, 9, 3};
        hash.rows_batch(c1, 3, 1, a);
        hash.rows_batch(c2, 3, 1, b);
        CHECK(std::memcmp(a, b, sizeof a) == 0, "an eos two back hides everything older");
        // an EOS right before: ctx {3, eos, eos} whatever came before
        const int32_t d1[] = {5, 6, 248044, 3};
        const int32_t d2[] = {8, 9, 248044, 3};
        hash.rows_batch(d1, 3, 1, a);
        hash.rows_batch(d2, 3, 1, b);
        CHECK(std::memcmp(a, b, sizeof a) == 0, "an eos right before hides everything older");
        // a missing predecessor reads as EOS: the first position equals a position after an EOS with eos-or-missing behind it
        const int32_t e1[] = {3};
        const int32_t e2[] = {248044, 3};
        hash.rows_batch(e1, 0, 1, a);
        hash.rows_batch(e2, 1, 1, b);
        CHECK(std::memcmp(a, b, sizeof a) == 0, "start of sequence == after eos");
        // token id 0 is a real token: [0, 3] differs from [3]
        const int32_t f1[] = {0, 3};
        hash.rows_batch(f1, 1, 1, a);
        hash.rows_batch(e1, 0, 1, b);
        CHECK(std::memcmp(a, b, sizeof a) != 0, "token 0 is real");
        // an image position hashes as the image token id (rows equal to the position holding that id)
        const int32_t g1[] = {1, 2, 7};
        const uint8_t im[] = {0, 0, 1};
        const int32_t g2[] = {1, 2, 248056};
        hash.rows_batch(g1, 2, 1, a, im);
        hash.rows_batch(g2, 2, 1, b);
        CHECK(std::memcmp(a, b, sizeof a) == 0, "image stand-in");
        // image id absent (0): the EOS id stands in
        PleConfig noimg = cfg;
        noimg.image_token = 0;
        PleHash h2(noimg);
        const int32_t g3[] = {1, 2, 248044};
        h2.rows_batch(g1, 2, 1, a, im);
        h2.rows_batch(g3, 2, 1, b);
        CHECK(std::memcmp(a, b, sizeof a) == 0, "image stand-in falls back to eos");
        // head ranges: every row inside its head's range
        for (int t = 0; t < 1000; ++t) {
            const int32_t tk[] = {(int32_t)(t * 7919 % 248320), (int32_t)(t * 104729 % 248320), (int32_t)(t * 31 % 248320)};
            hash.rows_batch(tk, 2, 1, a);
            for (int h = 0; h < 16; ++h) CHECK(a[h] >= cfg.head_offsets[h] && a[h] < cfg.head_offsets[h] + cfg.head_vocab_sizes[h], "range head %d", h);
        }
    }

    check_case_file(hash, dir + "/hash_golden.txt", "golden");
    check_case_file(hash, dir + "/hash_cases.txt", "random");

    // another geometry: 4-grams, 2 heads each, 64-bit multipliers (products wrap past 2^64)
    {
        std::ifstream f(dir + "/hash_wrap.txt");
        PleConfig w;
        uint32_t ng, per;
        f >> ng >> per >> w.eos_token >> w.image_token;
        w.ngram_size = ng;
        w.heads_per_ngram = per;
        w.head_dim = 128;
        w.multipliers.resize(ng);
        for (auto& x : w.multipliers) f >> x;
        w.head_offsets.resize(w.n_heads());
        for (auto& x : w.head_offsets) f >> x;
        w.head_vocab_sizes.resize(w.n_heads());
        for (auto& x : w.head_vocab_sizes) f >> x;
        std::string line;
        std::getline(f, line);      // the rest of the vocab line
        std::string e;
        CHECK(w.validate(e), "%s", e.c_str());
        PleHash wh(w);
        const int nh = (int) wh.n_heads();
        int n = 0, bad = 0;
        while (std::getline(f, line)) {
            std::istringstream is(line);
            size_t L;
            is >> L;
            std::vector<int32_t> toks(L);
            for (auto& t : toks) is >> t;
            std::vector<uint32_t> want(nh), got(nh);
            for (auto& r : want) is >> r;
            wh.rows_batch(toks.data(), L - 1, 1, got.data());
            ++n;
            bad += got != want;
        }
        CHECK(bad == 0 && n == 3000, "wrap/4-gram: %d of %d differ", bad, n);
        std::printf("hash %-8s %6d cases, %d mismatches (4-grams, 64-bit wrap)\n", "wrap", n, bad);
    }

    // a sequence: batch chunks, ring decode with rollbacks, with and without image flags
    {
        const std::vector<uint8_t> b = read_file(dir + "/hash_seq.bin");
        uint32_t N;
        std::memcpy(&N, b.data(), 4);
        const int32_t* seq = (const int32_t*) (b.data() + 4);
        const uint8_t* img = b.data() + 4 + (size_t) N * 4;
        const uint32_t* want_plain = (const uint32_t*) (img + N);
        const uint32_t* want_img = want_plain + (size_t) N * 16;
        std::vector<uint32_t> got((size_t) N * 16);
        for (int variant = 0; variant < 2; ++variant) {
            const uint32_t* want = variant ? want_img : want_plain;
            const uint8_t* fl = variant ? img : nullptr;
            std::fill(got.begin(), got.end(), 0u);
            // chunks of mixed sizes: 1, 7, 512, 1000, 33, the rest
            size_t p = 0;
            for (size_t c : {size_t(1), size_t(7), size_t(512), size_t(1000), size_t(33), size_t(N)}) {
                const size_t n = std::min<size_t>(c, N - p);
                hash.rows_batch(seq, p, n, got.data() + p * 16, fl);
                p += n;
            }
            CHECK(std::memcmp(got.data(), want, (size_t) N * 64) == 0, "batch chunks, variant %d", variant);
        }
        // decode with a ring (no image flags): every position, with speculative pushes rolled back
        PleRing ring;
        int bad = 0;
        for (uint32_t p = 0; p < N; ++p) {
            uint32_t o[16];
            hash.rows_next(ring, seq[p], o);
            bad += std::memcmp(o, want_plain + (size_t) p * 16, 64) != 0;
            ring.push(seq[p]);
            if (p % 37 == 20) {
                const uint64_t before = ring.size();
                for (int k = 0; k < 5; ++k) ring.push(248044 - k);   // a rejected window
                CHECK(ring.rollback(5) && ring.size() == before, "rollback");
            }
        }
        CHECK(bad == 0, "ring decode: %d positions differ", bad);
        PleRing r2;
        for (int i = 0; i < 10; ++i) r2.push(i);
        CHECK(!r2.rollback(11) && !r2.rollback(PleRing::kCapacity - PLE_MAX_NGRAM + 1), "rollback bounds");
        std::printf("hash sequence: 4000 positions in chunks and by ring (with rollbacks), %d ring mismatches\n", bad);
    }
}

// ------------------------------------------------------------------------------------------------ numeric tests

static void test_numeric(const std::string& dir) {
    const auto raw = read_file(dir + "/dq_raw.bin");
    const auto f32 = read_file(dir + "/dq_f32.bin");
    const auto f16 = read_file(dir + "/dq_f16.bin");
    const auto bf = read_file(dir + "/dq_bf16.bin");
    const size_t n = raw.size() / 72;
    std::vector<float> o(128);
    size_t bad = 0, badh = 0, badb = 0;
    for (size_t i = 0; i < n; ++i) {
        ple_iq4nl_dequant_row(raw.data() + i * 72, 128, 1.0f, o.data());
        bad += std::memcmp(o.data(), f32.data() + i * 512, 512) != 0;
        for (int j = 0; j < 128; ++j) {
            uint16_t h, b;
            std::memcpy(&h, f16.data() + (i * 128 + j) * 2, 2);
            std::memcpy(&b, bf.data() + (i * 128 + j) * 2, 2);
            badh += ple_float_to_half(o[j]) != h;
            badb += ple_float_to_bf16(o[j]) != b;
        }
    }
    CHECK(bad == 0 && badh == 0 && badb == 0, "dequant %zu rows: f32 %zu, f16 %zu, bf16 %zu values/rows differ", n, bad, badh, badb);
    // half -> float of every one of the 65536 halves against float -> half round trip
    size_t rt = 0;
    for (uint32_t h = 0; h < 65536; ++h) {
        if ((h & 0x7c00) == 0x7c00) continue;
        rt += ple_float_to_half(ple_half_to_float((uint16_t) h)) != h;
    }
    CHECK(rt == 0, "half round trip %zu", rt);
    std::printf("dequant: %zu random rows (%zu values): f32 %zu mismatches, f16 %zu, bf16 %zu; 63,488 finite halves round-trip, %zu bad\n", n, n * 128, bad, badh, badb, rt);
}

// ------------------------------------------------------------------------------------------------ synthetic shard

static void put(std::string& s, const void* p, size_t n) { s.append((const char*) p, n); }
template <class T> static void putv(std::string& s, T v) { put(s, &v, sizeof v); }
static void putstr(std::string& s, const std::string& x) { putv<uint64_t>(s, x.size()); s += x; }

// A one-tensor GGUF (plus an optional scale tensor) with `rows` IQ4_NL rows of `raw`. The header's length is odd on purpose.
static std::string write_synthetic(const std::string& path, const std::vector<uint8_t>& raw, uint64_t rows, bool with_scale, float scale) {
    std::string h;
    put(h, "GGUF", 4);
    putv<uint32_t>(h, 3);
    putv<uint64_t>(h, with_scale ? 2 : 1);
    putv<uint64_t>(h, 3);
    putstr(h, "general.architecture"); putv<uint32_t>(h, 8); putstr(h, "qwen4exp");
    putstr(h, "some.array"); putv<uint32_t>(h, 9); putv<uint32_t>(h, 8); putv<uint64_t>(h, 2); putstr(h, "a"); putstr(h, "bcd");
    putstr(h, "x.ple.ngram_size"); putv<uint32_t>(h, 4); putv<uint32_t>(h, 3);
    putstr(h, "per_layer_token_embd.weight"); putv<uint32_t>(h, 2); putv<uint64_t>(h, 128); putv<uint64_t>(h, rows); putv<uint32_t>(h, 20); putv<uint64_t>(h, 0);
    const uint64_t wbytes = rows * 72;
    if (with_scale) { putstr(h, "per_layer_token_embd.scale"); putv<uint32_t>(h, 1); putv<uint64_t>(h, 1); putv<uint32_t>(h, 0); putv<uint64_t>(h, wbytes); }
    while (h.size() % 32) h.push_back('\0');
    std::string file = h;
    file.append((const char*) raw.data(), (size_t) wbytes);
    if (with_scale) putv<float>(file, scale);
    std::ofstream f(path, std::ios::binary);
    f.write(file.data(), (std::streamsize) file.size());
    return path;
}

static PleConfig small_cfg() {
    PleConfig c;
    c.ngram_size = 3; c.heads_per_ngram = 8; c.head_dim = 128; c.eos_token = 248044; c.image_token = 248056;
    c.multipliers = {23703573157769ull, 20109073645365ull, 8052911324071ull};
    for (int h = 0; h < 16; ++h) { c.head_offsets.push_back((uint64_t) h * 1000); c.head_vocab_sizes.push_back(1000); }
    return c;   // min_rows 16000
}

static void test_synthetic(const std::string& dir, const std::string& tmp) {
    const auto raw = read_file(dir + "/dq_raw.bin");
    const auto f32 = read_file(dir + "/dq_f32.bin");
    const auto f16 = read_file(dir + "/dq_f16.bin");
    const auto bf = read_file(dir + "/dq_bf16.bin");
    const uint64_t R = raw.size() / 72;
    const PleConfig cfg = small_cfg();
    std::string err;

    // the header reader through PleConfig::from_gguf: only the ngram key exists, so it must refuse, naming the PLE metadata
    const std::string p1 = tmp + "/synthetic_shard.gguf";
    write_synthetic(p1, raw, R, false, 1.0f);
    PleConfig dummy;
    CHECK(!PleConfig::from_gguf(p1, dummy, err) && err.find("PLE metadata") != std::string::npos, "from_gguf partial metadata: %s", err.c_str());

    std::mt19937_64 rng(42);
    std::vector<uint32_t> idx(5000);
    for (auto& i : idx) i = (uint32_t)(rng() % R);
    idx[1] = idx[0];       // a duplicate
    idx[2] = (uint32_t)(R - 1);
    idx[3] = 0;

    struct Variant { PleMode mode; uint32_t inflight; uint64_t cache; const char* name; };
    const Variant vs[] = {{PleMode::Ram, 256, 0, "ram"}, {PleMode::Ssd, 256, 0, "ssd"}, {PleMode::Ssd, 4, 0, "ssd inflight 4"},
                          {PleMode::Ssd, 3, 1u << 12, "ssd inflight 3 + cache"}, {PleMode::Ssd, 64, 1u << 18, "ssd cache"}};
    for (const Variant& v : vs) {
        PleTable t;
        PleTableOptions o;
        o.mode = v.mode; o.max_inflight = v.inflight; o.cache_rows = v.cache;
        CHECK(t.open(p1, cfg, o, err), "open %s: %s", v.name, err.c_str());
        CHECK(t.rows() == R && t.row_bytes() == 72 && t.row_values() == 128 && t.scale() == 1.0f, "geometry %s", v.name);
        // raw rows
        std::vector<uint8_t> got(idx.size() * 72);
        CHECK(t.gather_raw(idx.data(), idx.size(), got.data(), err), "%s", err.c_str());
        size_t bad = 0;
        for (size_t i = 0; i < idx.size(); ++i) bad += std::memcmp(got.data() + i * 72, raw.data() + (size_t) idx[i] * 72, 72) != 0;
        CHECK(bad == 0, "raw rows %s: %zu bad", v.name, bad);
        // twice (cache hits), then dequantised in the three types
        CHECK(t.gather_raw(idx.data(), idx.size(), got.data(), err), "%s", err.c_str());
        bad = 0;
        for (size_t i = 0; i < idx.size(); ++i) bad += std::memcmp(got.data() + i * 72, raw.data() + (size_t) idx[i] * 72, 72) != 0;
        CHECK(bad == 0, "raw rows again %s: %zu bad", v.name, bad);
        std::vector<float> of(idx.size() * 128);
        std::vector<uint16_t> oh(idx.size() * 128), ob(idx.size() * 128);
        CHECK(t.gather(idx.data(), idx.size(), of.data(), PleOut::F32, err), "%s", err.c_str());
        CHECK(t.gather(idx.data(), idx.size(), oh.data(), PleOut::F16, err), "%s", err.c_str());
        CHECK(t.gather(idx.data(), idx.size(), ob.data(), PleOut::BF16, err), "%s", err.c_str());
        size_t b32 = 0, b16 = 0, bb = 0;
        for (size_t i = 0; i < idx.size(); ++i) {
            b32 += std::memcmp(of.data() + i * 128, f32.data() + (size_t) idx[i] * 512, 512) != 0;
            b16 += std::memcmp(oh.data() + i * 128, f16.data() + (size_t) idx[i] * 256, 256) != 0;
            bb += std::memcmp(ob.data() + i * 128, bf.data() + (size_t) idx[i] * 256, 256) != 0;
        }
        CHECK(b32 == 0 && b16 == 0 && bb == 0, "dequantised rows %s: f32 %zu f16 %zu bf16 %zu", v.name, b32, b16, bb);
        // out of range
        uint32_t oob = (uint32_t) R;
        CHECK(!t.gather(&oob, 1, of.data(), PleOut::F32, err) && err.find("outside") != std::string::npos, "oob %s", v.name);
        t.prefetch(idx.data(), 100);
        std::printf("synthetic shard, %-24s: %zu rows raw/f32/f16/bf16 equal to python (%s)\n", v.name, idx.size(), t.report().c_str());
    }

    // the scale tensor
    {
        const std::string p2 = tmp + "/synthetic_shard_scale.gguf";
        write_synthetic(p2, raw, R, true, 0.5f);
        for (PleMode m : {PleMode::Ram, PleMode::Ssd}) {
            PleTable t;
            PleTableOptions o;
            o.mode = m;
            CHECK(t.open(p2, cfg, o, err) && t.scale() == 0.5f, "scale tensor: %s", err.c_str());
            std::vector<float> of(idx.size() * 128);
            CHECK(t.gather(idx.data(), 300, of.data(), PleOut::F32, err), "%s", err.c_str());
            size_t bad = 0;
            for (size_t i = 0; i < 300; ++i)
                for (int j = 0; j < 128; ++j) {
                    float e;
                    std::memcpy(&e, f32.data() + ((size_t) idx[i] * 128 + j) * 4, 4);
                    bad += of[i * 128 + j] != e * 0.5f;
                }
            CHECK(bad == 0, "scale %zu bad", bad);
        }
        std::printf("synthetic shard with per_layer_token_embd.scale = 0.5: ram and ssd apply it\n");
    }
    // a truncated shard: refused, or served in part with allow_partial
    {
        const std::string p3 = tmp + "/synthetic_shard_partial.gguf";
        std::string full;
        {
            std::ifstream f(p1, std::ios::binary);
            full.assign((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        }
        const size_t keep = full.size() - 72 * 1000 - 5;     // 1,001 rows short (a partial row)
        std::ofstream(p3, std::ios::binary).write(full.data(), (std::streamsize) keep);
        for (PleMode m : {PleMode::Ram, PleMode::Ssd}) {
            PleTable t;
            PleTableOptions o;
            o.mode = m;
            CHECK(!t.open(p3, cfg, o, err) && err.find("incomplete") != std::string::npos, "partial refused: %s", err.c_str());
            o.allow_partial = true;
            CHECK(t.open(p3, cfg, o, err) && t.rows() == R - 1001 && t.tensor_rows() == R, "partial rows %llu: %s", (unsigned long long) t.rows(), err.c_str());
            std::vector<uint8_t> g(72);
            uint32_t last = (uint32_t)(t.rows() - 1), past = (uint32_t) t.rows();
            CHECK(t.gather_raw(&last, 1, g.data(), err) && std::memcmp(g.data(), raw.data() + (size_t) last * 72, 72) == 0, "partial last row");
            CHECK(!t.gather_raw(&past, 1, g.data(), err), "partial past end");
        }
        std::printf("synthetic shard cut short: refused, and with allow_partial serves the %llu rows that are there\n", (unsigned long long) (R - 1001));
    }
    // a shard that is not the PLE shard / the wrong head dim
    {
        PleConfig c2 = cfg;
        c2.head_dim = 64;
        PleTable t;
        CHECK(!t.open(p1, c2, PleTableOptions{}, err), "head dim 64 against a 128 table");
        PleConfig c3 = cfg;
        c3.head_vocab_sizes[15] = 1000000;      // addresses more rows than the table has
        CHECK(!t.open(p1, c3, PleTableOptions{}, err) && err.find("fewer rows") != std::string::npos, "too few rows: %s", err.c_str());
        CHECK(!t.open(tmp + "/does_not_exist.gguf", cfg, PleTableOptions{}, err), "missing file");
    }
}

// ------------------------------------------------------------------------------------------------ real shard

struct Lat {
    std::vector<double> us;
    void add(double v) { us.push_back(v); }
    std::string str() const {
        std::vector<double> s = us;
        std::sort(s.begin(), s.end());
        double sum = 0;
        for (double v : s) sum += v;
        char b[160];
        std::snprintf(b, sizeof b, "mean %8.1f us  p50 %8.1f  p99 %8.1f  max %8.1f  (n=%zu)", sum / s.size(), s[s.size() / 2], s[(size_t)(s.size() * 0.99)], s.back(), s.size());
        return b;
    }
};

static void test_real(const std::string& dir, const std::string& shard, bool partial, bool bench, size_t bench_tokens) {
    const PleConfig cfg = PleConfig::qwen4_defaults();
    std::string err;
    const auto idxb = read_file(dir + "/idx.bin");
    const auto deq = read_file(dir + "/shard_deq.bin");
    const size_t n = idxb.size() / 4;
    const uint32_t* idx = (const uint32_t*) idxb.data();
    std::vector<float> res[2];
    uint64_t served = 0;
    for (int m = 0; m < 2; ++m) {      // one mode at a time: the Ssd mode must not coexist with a mapping of the file
        PleTable t;
        PleTableOptions o;
        o.mode = m == 0 ? PleMode::Ram : PleMode::Ssd;
        o.allow_partial = partial;
        CHECK(t.open(shard, cfg, o, err), "open real shard: %s", err.c_str());
        if (!t.is_open()) return;
        served = t.rows();
        res[m].resize(n * 128);
        double t0 = now_s();
        CHECK(t.gather(idx, n, res[m].data(), PleOut::F32, err), "%s", err.c_str());
        std::printf("real shard %-3s: %zu random rows in %.1f ms (%s)\n", m == 0 ? "ram" : "ssd", n, (now_s() - t0) * 1e3, t.report().c_str());
    }
    CHECK(std::memcmp(res[0].data(), res[1].data(), n * 512) == 0, "ram and ssd differ");
    CHECK(deq.size() == n * 512 && std::memcmp(res[0].data(), deq.data(), n * 512) == 0, "real rows differ from the python dequant");
    size_t eq = 0;
    for (size_t i = 0; i < n; ++i) eq += std::memcmp(res[0].data() + i * 128, deq.data() + i * 512, 512) == 0;
    std::printf("real shard: %zu of %zu rows: ram == ssd == python dequant (gguf-py); %llu rows served\n", eq, n, (unsigned long long) served);

    if (!bench) return;
    // ---- hashing speed, single thread
    {
        PleHash hash(cfg);
        std::mt19937 r(7);
        const size_t N = 4000000;
        std::vector<int32_t> toks(N);
        for (auto& t : toks) t = (int32_t)(r() % 248320);
        std::vector<uint32_t> out(N * 16);
        double t0 = now_s();
        hash.rows_batch(toks.data(), 0, N, out.data());
        double dt = now_s() - t0;
        uint64_t chk = 0;
        for (size_t i = 0; i < out.size(); i += 4099) chk += out[i];
        std::printf("hash batch : %.2f M tokens/s (%.1f ns a token, 16 rows), %zu tokens, checksum %llu\n", N / dt / 1e6, dt / N * 1e9, N, (unsigned long long) chk);
        PleRing ring;
        t0 = now_s();
        uint32_t o16[16];
        for (size_t i = 0; i < N; ++i) { hash.rows_next(ring, toks[i], o16); ring.push(toks[i]); chk += o16[0]; }
        dt = now_s() - t0;
        std::printf("hash decode: %.2f M tokens/s (%.1f ns a token via the ring), checksum %llu\n", N / dt / 1e6, dt / N * 1e9, (unsigned long long) chk);
    }
    // ---- gather latency: random tokens' rows (the hash of random text), one token = 16 rows per call
    {
        PleHash hash(cfg);
        std::mt19937 r(99);
        const size_t T = bench_tokens;
        std::vector<int32_t> toks(T + 2);
        for (auto& t : toks) t = (int32_t)(r() % 248320);
        std::vector<uint32_t> rows(T * 16);
        hash.rows_batch(toks.data(), 2, T, rows.data());
        if (partial) for (auto& x : rows) x = (uint32_t)(x % served);      // only the first rows exist in a partial file
        std::vector<float> out(2048 * 512);
        for (int m = 0; m < 2; ++m) {
            PleTable t;
            PleTableOptions o;
            o.mode = m == 0 ? PleMode::Ram : PleMode::Ssd;
            o.allow_partial = partial;
            if (!t.open(shard, cfg, o, err)) { std::printf("open: %s\n", err.c_str()); return; }
            for (int pass = 0; pass < 2; ++pass) {
                Lat lat;
                for (size_t i = 0; i < T; ++i) {
                    const double a = now_s();
                    t.gather(rows.data() + i * 16, 16, out.data(), PleOut::F32, err);
                    lat.add((now_s() - a) * 1e6);
                }
                std::printf("gather/token %-3s %-4s: %s\n", m == 0 ? "ram" : "ssd", pass == 0 ? "cold" : "warm", lat.str().c_str());
            }
            if (m == 1) {
                // the device without the row cache: warm in the SSD's own cache only
                PleTable t2;
                PleTableOptions o2 = o;
                o2.cache_rows = 0;
                t2.open(shard, cfg, o2, err);
                Lat lat;
                for (size_t i = 0; i < T; ++i) {
                    const double a = now_s();
                    t2.gather(rows.data() + i * 16, 16, out.data(), PleOut::F32, err);
                    lat.add((now_s() - a) * 1e6);
                }
                std::printf("gather/token ssd nocache (rows seen before, no row cache): %s\n", lat.str().c_str());
            }
            // a prompt batch: 512 / 2048 tokens at once
            for (size_t B : {size_t(512), size_t(2048)}) {
                if (B > T) continue;
                PleTable t3;
                PleTableOptions o3 = o;
                o3.cache_rows = 0;
                t3.open(shard, cfg, o3, err);
                std::vector<uint32_t> rb(rows.begin() + (T - B) * 16, rows.end());
                std::vector<float> ob(B * 2048);
                for (int pass = 0; pass < 2; ++pass) {
                    const double a = now_s();
                    t3.gather(rb.data(), B * 16, ob.data(), PleOut::F32, err);
                    const double dt = now_s() - a;
                    std::printf("gather batch of %4zu tokens (%5zu rows) %-3s %-4s: %8.2f ms = %6.1f us a token, %.1f M rows/s; %s\n", B, B * 16, m == 0 ? "ram" : "ssd",
                                pass == 0 ? "first" : "again", dt * 1e3, dt / B * 1e6, B * 16 / dt / 1e6, m == 1 ? t3.report().c_str() : "");
                }
            }
        }
    }
}

int main(int argc, char** argv) {
    std::string dir, shard, shard1, tmp = ".";
    bool partial = false, bench = false;
    size_t bench_tokens = 2000;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--vectors" && i + 1 < argc) dir = argv[++i];
        else if (a == "--shard" && i + 1 < argc) shard = argv[++i];
        else if (a == "--tmp" && i + 1 < argc) tmp = argv[++i];
        else if (a == "--shard1" && i + 1 < argc) shard1 = argv[++i];
        else if (a == "--partial") partial = true;
        else if (a == "--bench") bench = true;
        else if (a == "--bench-tokens" && i + 1 < argc) bench_tokens = (size_t) std::atoll(argv[++i]);
        else { std::printf("usage: ple_table_test --vectors DIR [--tmp DIR] [--shard SHARD2 [--partial] [--bench] [--bench-tokens N]]\n"); return 2; }
    }
    if (dir.empty()) { std::printf("--vectors DIR is required (python test_scripts/qwen4_ple_ref.py gen-hash|gen-dequant DIR)\n"); return 2; }
    test_hash(dir);
    test_numeric(dir);
    test_synthetic(dir, tmp);
    if (!shard1.empty()) {      // the metadata from the real shard 1 against the values the tests carry
        PleConfig c;
        std::string err;
        const bool ok = PleConfig::from_gguf(shard1, c, err);
        CHECK(ok, "from_gguf: %s", err.c_str());
        const PleConfig d = PleConfig::qwen4_defaults();
        CHECK(ok && c.ngram_size == d.ngram_size && c.heads_per_ngram == d.heads_per_ngram && c.head_dim == d.head_dim && c.eos_token == d.eos_token &&
                  c.image_token == d.image_token && c.multipliers == d.multipliers && c.head_offsets == d.head_offsets && c.head_vocab_sizes == d.head_vocab_sizes,
              "shard 1 metadata differs from qwen4_defaults()");
        std::printf("PleConfig::from_gguf(shard 1): %s the header values (ngram %u, %u heads, head_dim %u, eos %d, image %d)%c", ok ? "reads" : "FAILS on", c.ngram_size, c.n_heads(), c.head_dim, c.eos_token, c.image_token, 10);
    }
    if (!shard.empty()) test_real(dir, shard, partial, bench, bench_tokens);
    std::printf("\n%s: %d checks, %d failed\n", g_fail ? "FAILED" : "PASSED", g_checks, g_fail);
    return g_fail ? 1 : 0;
}

// src/poly/ple_table.cpp - see ple_table.hpp. Plain host C++17.
#include "ple_table.hpp"

#include "strata/platform/direct_file.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <map>
#include <stdexcept>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace strata::poly {

// =================================================================================================== numeric helpers

float ple_half_to_float(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1f;
    uint32_t m = h & 0x3ff;
    uint32_t x;
    if (e == 0) {
        if (m == 0) {
            x = sign;
        } else {  // subnormal: normalise
            e = 127 - 15 + 1;
            while ((m & 0x400) == 0) { m <<= 1; --e; }
            m &= 0x3ff;
            x = sign | (e << 23) | (m << 13);
        }
    } else if (e == 31) {
        x = sign | 0x7f800000u | (m << 13);
    } else {
        x = sign | ((e + 127 - 15) << 23) | (m << 13);
    }
    float f;
    std::memcpy(&f, &x, 4);
    return f;
}

uint16_t ple_float_to_half(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t e = (x >> 23) & 0xff;
    uint32_t m = x & 0x7fffff;
    if (e == 0xff) return (uint16_t)(sign | 0x7c00u | (m ? (0x200u | (m >> 13)) : 0u));
    const int32_t ne = (int32_t) e - 127 + 15;
    if (ne >= 31) return (uint16_t)(sign | 0x7c00u);
    if (ne <= 0) {
        if (ne < -10) return (uint16_t) sign;
        m |= 0x800000u;
        const uint32_t shift = (uint32_t)(14 - ne);
        uint32_t half = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1u);
        const uint32_t mid = 1u << (shift - 1);
        if (rem > mid || (rem == mid && (half & 1u))) ++half;
        return (uint16_t)(sign | half);
    }
    uint32_t half = ((uint32_t) ne << 10) | (m >> 13);
    const uint32_t rem = m & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (half & 1u))) ++half;   // a carry into the exponent is right, up to inf
    return (uint16_t)(sign | half);
}

uint16_t ple_float_to_bf16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    if ((x & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((x >> 16) | 0x40u);   // NaN
    x += 0x7fffu + ((x >> 16) & 1u);
    return (uint16_t)(x >> 16);
}

namespace {
// ggml-common.h kvalues_iq4nl
constexpr int8_t kIq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
constexpr uint32_t kIq4nlBlock = 32, kIq4nlBlockBytes = 18;
constexpr uint32_t kGgmlTypeIq4nl = 20;
}  // namespace

void ple_iq4nl_dequant_row(const uint8_t* row, uint32_t n_values, float scale, float* out) {
    const uint32_t nb = n_values / kIq4nlBlock;
    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t* blk = row + (size_t) b * kIq4nlBlockBytes;
        uint16_t dh;
        std::memcpy(&dh, blk, 2);
        const float d = ple_half_to_float(dh);
        const uint8_t* qs = blk + 2;
        float* y = out + (size_t) b * kIq4nlBlock;
        for (uint32_t j = 0; j < 16; ++j) {
            y[j] = (d * (float) kIq4nl[qs[j] & 0xf]) * scale;
            y[j + 16] = (d * (float) kIq4nl[qs[j] >> 4]) * scale;
        }
    }
}

// =================================================================================================== config

uint64_t PleConfig::min_rows() const {
    uint64_t r = 0;
    for (size_t h = 0; h < head_offsets.size() && h < head_vocab_sizes.size(); ++h) r = std::max(r, head_offsets[h] + head_vocab_sizes[h]);
    return r;
}

PleConfig PleConfig::qwen4_defaults() {
    PleConfig c;
    c.ngram_size = 3;
    c.heads_per_ngram = 8;
    c.head_dim = 128;
    c.eos_token = 248044;
    c.image_token = 248056;
    c.multipliers = {23703573157769ull, 20109073645365ull, 8052911324071ull};
    c.head_offsets = {0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771,
                      80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747};
    c.head_vocab_sizes = {10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
                          10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339};
    return c;
}

bool PleConfig::validate(std::string& err) const {
    if (ngram_size < 2 || ngram_size > PLE_MAX_NGRAM) { err = "PLE n-gram size " + std::to_string(ngram_size) + " is out of range"; return false; }
    if (heads_per_ngram == 0 || n_heads() > PLE_MAX_HEADS) { err = "PLE head count " + std::to_string(n_heads()) + " is out of range"; return false; }
    if (head_dim == 0 || head_dim % 32 != 0) { err = "PLE head dim " + std::to_string(head_dim) + " is not a multiple of 32"; return false; }
    if (multipliers.size() < ngram_size) { err = "PLE layer_multipliers has " + std::to_string(multipliers.size()) + " entries, need " + std::to_string(ngram_size); return false; }
    if (head_offsets.size() < n_heads() || head_vocab_sizes.size() < n_heads()) {
        err = "PLE head_offsets/head_vocab_sizes have fewer than " + std::to_string(n_heads()) + " entries";
        return false;
    }
    for (uint32_t h = 0; h < n_heads(); ++h) {
        if (head_vocab_sizes[h] == 0 || head_offsets[h] > INT32_MAX || head_vocab_sizes[h] > INT32_MAX ||
            head_offsets[h] + head_vocab_sizes[h] > (uint64_t) INT32_MAX) {
            err = "PLE head " + std::to_string(h) + " has a vocab size or offset out of range";
            return false;
        }
    }
    return true;
}

// =================================================================================================== GGUF header (own, small)
//
// Reads the header with plain reads (no mapping): the Ssd mode must not hold a section of the shard. Walks every
// metadata value (strings and arrays are skipped), keeps integer scalars and small integer arrays by key.

namespace {

struct GgufTensorInfo {
    std::string name;
    std::vector<uint64_t> dims;   // GGUF order, dim 0 fastest
    uint32_t type = 0;
    uint64_t offset = 0;          // relative to the data section
};

struct GgufHeader {
    uint32_t version = 0;
    std::map<std::string, uint64_t> ints;
    std::map<std::string, std::vector<uint64_t>> arrays;
    std::vector<GgufTensorInfo> tensors;
    uint64_t alignment = 32;
    uint64_t data_start = 0;
    uint64_t file_size = 0;
    const GgufTensorInfo* find(const std::string& n) const {
        for (const auto& t : tensors) if (t.name == n) return &t;
        return nullptr;
    }
};

FILE* fopen_utf8(const std::string& path) {
#if defined(_WIN32)
    const int wlen = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
    if (wlen <= 0) return nullptr;
    std::wstring w((size_t) wlen, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, w.data(), wlen);
    return _wfopen(w.c_str(), L"rb");
#else
    return std::fopen(path.c_str(), "rb");
#endif
}

int seek64(FILE* f, uint64_t off, int whence) {
#if defined(_WIN32)
    return _fseeki64(f, (long long) off, whence);
#else
    return fseeko(f, (off_t) off, whence);
#endif
}

uint64_t tell64(FILE* f) {
#if defined(_WIN32)
    return (uint64_t) _ftelli64(f);
#else
    return (uint64_t) ftello(f);
#endif
}

struct Rd {
    FILE* f;
    bool ok = true;
    template <class T> T get() {
        T v{};
        if (ok && std::fread(&v, sizeof v, 1, f) != 1) ok = false;
        return v;
    }
    std::string str() {
        const uint64_t n = get<uint64_t>();
        if (!ok || n > (1ull << 30)) { ok = false; return {}; }
        std::string s((size_t) n, '\0');
        if (n && std::fread(s.data(), 1, (size_t) n, f) != n) ok = false;
        return s;
    }
    void skip(uint64_t n) {
        if (ok && n && seek64(f, n, SEEK_CUR) != 0) ok = false;
    }
};

// byte size of a fixed-size metadata type, 0 for string / array
uint32_t meta_size(uint32_t t) {
    switch (t) {
    case 0: case 1: case 7: return 1;
    case 2: case 3: return 2;
    case 4: case 5: case 6: return 4;
    case 10: case 11: case 12: return 8;
    default: return 0;
    }
}

bool meta_is_int(uint32_t t) { return t <= 5 || t == 7 || t == 10 || t == 11; }

uint64_t read_int(Rd& r, uint32_t t) {
    switch (t) {
    case 0: return r.get<uint8_t>();
    case 1: return (uint64_t)(int64_t) r.get<int8_t>();
    case 2: return r.get<uint16_t>();
    case 3: return (uint64_t)(int64_t) r.get<int16_t>();
    case 4: return r.get<uint32_t>();
    case 5: return (uint64_t)(int64_t) r.get<int32_t>();
    case 7: return r.get<uint8_t>();
    case 10: return r.get<uint64_t>();
    case 11: return (uint64_t) r.get<int64_t>();
    default: return 0;
    }
}

void skip_value(Rd& r, uint32_t t, int depth) {
    if (depth > 4) { r.ok = false; return; }
    if (t == 8) { const uint64_t n = r.get<uint64_t>(); r.skip(n); return; }
    if (t == 9) {
        const uint32_t et = r.get<uint32_t>();
        const uint64_t n = r.get<uint64_t>();
        if (!r.ok) return;
        if (const uint32_t sz = meta_size(et)) { r.skip(n * sz); return; }
        for (uint64_t i = 0; i < n && r.ok; ++i) skip_value(r, et, depth + 1);
        return;
    }
    const uint32_t sz = meta_size(t);
    if (sz == 0) { r.ok = false; return; }
    r.skip(sz);
}

bool parse_header(const std::string& path, GgufHeader& h, std::string& err) {
    FILE* f = fopen_utf8(path);
    if (!f) { err = "cannot open " + path; return false; }
    std::setvbuf(f, nullptr, _IOFBF, 1 << 20);
    struct Closer { FILE* f; ~Closer() { std::fclose(f); } } closer{f};
    seek64(f, 0, SEEK_END);
    h.file_size = tell64(f);
    seek64(f, 0, SEEK_SET);
    Rd r{f};
    char magic[4] = {};
    if (std::fread(magic, 1, 4, f) != 4 || std::memcmp(magic, "GGUF", 4) != 0) { err = path + ": not a GGUF file"; return false; }
    h.version = r.get<uint32_t>();
    const uint64_t n_tensors = r.get<uint64_t>();
    const uint64_t n_kv = r.get<uint64_t>();
    if (!r.ok || (h.version != 2 && h.version != 3) || n_tensors > (1u << 20) || n_kv > (1u << 20)) {
        err = path + ": unsupported or corrupt GGUF header";
        return false;
    }
    for (uint64_t i = 0; i < n_kv && r.ok; ++i) {
        const std::string key = r.str();
        const uint32_t t = r.get<uint32_t>();
        if (!r.ok) break;
        if (meta_is_int(t)) {
            h.ints[key] = read_int(r, t);
        } else if (t == 9) {
            const uint32_t et = r.get<uint32_t>();
            const uint64_t n = r.get<uint64_t>();
            if (!r.ok) break;
            if (meta_is_int(et) && n <= 1024) {
                std::vector<uint64_t> v((size_t) n);
                for (auto& x : v) x = read_int(r, et);
                h.arrays[key] = std::move(v);
            } else if (const uint32_t sz = meta_size(et)) {
                r.skip(n * sz);
            } else {
                for (uint64_t k = 0; k < n && r.ok; ++k) skip_value(r, et, 1);
            }
        } else {
            skip_value(r, t, 0);
        }
    }
    for (uint64_t i = 0; i < n_tensors && r.ok; ++i) {
        GgufTensorInfo t;
        t.name = r.str();
        const uint32_t nd = r.get<uint32_t>();
        if (!r.ok || nd == 0 || nd > 4) { r.ok = false; break; }
        t.dims.resize(nd);
        for (auto& d : t.dims) d = r.get<uint64_t>();
        t.type = r.get<uint32_t>();
        t.offset = r.get<uint64_t>();
        h.tensors.push_back(std::move(t));
    }
    if (!r.ok) { err = path + ": truncated or corrupt GGUF header"; return false; }
    if (auto it = h.ints.find("general.alignment"); it != h.ints.end() && it->second > 0) h.alignment = it->second;
    const uint64_t pos = tell64(f);
    h.data_start = (pos + h.alignment - 1) / h.alignment * h.alignment;
    return true;
}

const uint64_t* find_suffix_int(const GgufHeader& h, const std::string& suffix) {
    for (const auto& kv : h.ints)
        if (kv.first.size() >= suffix.size() && kv.first.compare(kv.first.size() - suffix.size(), suffix.size(), suffix) == 0) return &kv.second;
    return nullptr;
}
const std::vector<uint64_t>* find_suffix_arr(const GgufHeader& h, const std::string& suffix) {
    for (const auto& kv : h.arrays)
        if (kv.first.size() >= suffix.size() && kv.first.compare(kv.first.size() - suffix.size(), suffix.size(), suffix) == 0) return &kv.second;
    return nullptr;
}

}  // namespace

bool PleConfig::from_gguf(const std::string& gguf_path, PleConfig& out, std::string& err) {
    GgufHeader h;
    if (!parse_header(gguf_path, h, err)) return false;
    PleConfig c;
    const uint64_t *ng = find_suffix_int(h, ".ple.ngram_size"), *hp = find_suffix_int(h, ".ple.heads_per_ngram"),
                   *eos = find_suffix_int(h, ".ple.eos_token_id"), *img = find_suffix_int(h, ".ple.image_token_id"),
                   *hd = find_suffix_int(h, ".embedding_length_per_layer_input");
    const auto *mu = find_suffix_arr(h, ".ple.layer_multipliers"), *off = find_suffix_arr(h, ".ple.head_offsets"),
               *vs = find_suffix_arr(h, ".ple.head_vocab_sizes");
    if (!ng || !hp || !eos || !hd || !mu || !off || !vs) {
        err = gguf_path + ": the PLE metadata (ple.ngram_size, heads_per_ngram, eos_token_id, layer_multipliers, head_offsets, "
                          "head_vocab_sizes, embedding_length_per_layer_input) is not all there";
        return false;
    }
    c.ngram_size = (uint32_t) *ng;
    c.heads_per_ngram = (uint32_t) *hp;
    c.head_dim = (uint32_t) *hd;
    c.eos_token = (int32_t) *eos;
    c.image_token = img ? (int32_t) *img : 0;   // optional in mainline: absent -> the EOS id stands in
    c.multipliers = *mu;
    c.head_offsets = *off;
    c.head_vocab_sizes = *vs;
    if (!c.validate(err)) { err = gguf_path + ": " + err; return false; }
    out = std::move(c);
    return true;
}

// =================================================================================================== hash

bool PleRing::rollback(uint64_t k) {
    if (k > n_ || k > kCapacity - PLE_MAX_NGRAM) return false;
    n_ -= k;
    return true;
}

PleHash::PleHash(const PleConfig& cfg) : cfg_(cfg) {
    std::string err;
    if (!cfg_.validate(err)) throw std::invalid_argument(err);
    nh_ = cfg_.n_heads();
}

void PleHash::rows_one(int32_t tok, const int32_t* prev, uint32_t* out) const {
    const uint32_t ng = cfg_.ngram_size, n_prev = ng - 1;
    const int64_t eos = cfg_.eos_token;
    int64_t ctx[PLE_MAX_NGRAM];
    ctx[0] = tok;
    bool cut = false;
    for (uint32_t s = 1; s <= n_prev; ++s) {
        const int32_t t = cut ? -1 : prev[n_prev - s];   // predecessor s positions back; prev[] is oldest first
        cut = cut || t < 0 || t == eos;
        ctx[s] = cut ? eos : t;
    }
    // mixed_n = XOR_{j<n} ctx[j]*mult[j] in u64; the n-gram of size n uses the first n terms, so it is built incrementally
    uint64_t mixed = (uint64_t) ctx[0] * cfg_.multipliers[0];
    for (uint32_t n = 2; n <= ng; ++n) {
        mixed ^= (uint64_t) ctx[n - 1] * cfg_.multipliers[n - 1];
        const uint32_t base = (n - 2) * cfg_.heads_per_ngram;
        for (uint32_t g = 0; g < cfg_.heads_per_ngram; ++g) {
            const uint32_t h = base + g;
            out[h] = (uint32_t)(int32_t)(mixed % cfg_.head_vocab_sizes[h] + cfg_.head_offsets[h]);
        }
    }
}

void PleHash::rows_batch(const int32_t* tokens, uint64_t p0, size_t n, uint32_t* out, const uint8_t* is_image) const {
    const uint32_t n_prev = cfg_.ngram_size - 1;
    const int32_t img = cfg_.image_stand_in();
    int32_t prev[PLE_MAX_NGRAM];
    auto tok_at = [&](uint64_t p) { return (is_image && is_image[p]) ? img : tokens[p]; };
    for (size_t i = 0; i < n; ++i) {
        const uint64_t p = p0 + i;
        for (uint32_t k = 0; k < n_prev; ++k) {
            const uint64_t back = n_prev - k;   // prev[k] sits `back` positions before p
            prev[k] = back <= p ? tok_at(p - back) : -1;
        }
        rows_one(tok_at(p), prev, out + i * nh_);
    }
}

void PleHash::rows_next(const PleRing& ring, int32_t tok, uint32_t* out) const {
    const uint32_t n_prev = cfg_.ngram_size - 1;
    int32_t prev[PLE_MAX_NGRAM];
    for (uint32_t k = 0; k < n_prev; ++k) prev[k] = ring.before(n_prev - k);
    rows_one(tok, prev, out);
}

// =================================================================================================== table

struct PleTable::Impl {
    PleTableOptions opt;
    PleConfig cfg;
    bool open = false;
    uint64_t tensor_rows = 0, rows = 0;
    uint32_t row_values = 0, row_bytes = 0;
    uint64_t data_off = 0;        // absolute file offset of row 0
    uint64_t file_size = 0;
    float scale = 1.0f;
    PleStats st;
    std::string path;

    // Ram
    const uint8_t* map_base = nullptr;
#if defined(_WIN32)
    HANDLE hfile = INVALID_HANDLE_VALUE, hmap = nullptr;
#else
    int fd = -1;
    size_t map_len = 0;
#endif
    // Ssd
    strata::platform::DirectFile dfile;
    uint8_t* pool = nullptr;                // max_inflight pages
    std::vector<uint64_t> ctag;             // row + 1; 0 = empty
    std::vector<uint8_t> cdata;
    uint32_t cbits = 0;
    // scratch
    std::vector<uint8_t> raw;
    std::vector<uint32_t> miss;
    std::vector<uint64_t> pages;

    uint32_t cslot(uint64_t row) const { return (uint32_t)((row * 0x9E3779B97F4A7C15ull) >> (64 - cbits)); }

    void do_close() {
        if (!open && !map_base && !pool) return;
#if defined(_WIN32)
        if (map_base) UnmapViewOfFile(map_base);
        if (hmap) CloseHandle(hmap);
        if (hfile != INVALID_HANDLE_VALUE) CloseHandle(hfile);
        hmap = nullptr;
        hfile = INVALID_HANDLE_VALUE;
#else
        if (map_base) munmap((void*) map_base, map_len);
        if (fd >= 0) ::close(fd);
        fd = -1;
        map_len = 0;
#endif
        map_base = nullptr;
        dfile.close();
        if (pool) strata::platform::DirectFile::free_aligned(pool);
        pool = nullptr;
        ctag.clear();
        cdata.clear();
        open = false;
    }

    bool map_ram(std::string& err) {
#if defined(_WIN32)
        const int wlen = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
        std::wstring w((size_t)(wlen > 0 ? wlen : 1), L'\0');
        MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, w.data(), wlen);
        hfile = CreateFileW(w.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, FILE_FLAG_RANDOM_ACCESS, nullptr);
        if (hfile == INVALID_HANDLE_VALUE) { err = "cannot open " + path + " (error " + std::to_string(GetLastError()) + ")"; return false; }
        hmap = CreateFileMappingW(hfile, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!hmap) { err = "CreateFileMapping failed (error " + std::to_string(GetLastError()) + ")"; return false; }
        map_base = (const uint8_t*) MapViewOfFile(hmap, FILE_MAP_READ, 0, 0, 0);
        if (!map_base) { err = "MapViewOfFile failed (error " + std::to_string(GetLastError()) + ")"; return false; }
        return true;
#else
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) { err = "cannot open " + path; return false; }
        struct stat sb;
        if (fstat(fd, &sb) != 0) { err = "cannot stat " + path; return false; }
        map_len = (size_t) sb.st_size;
        void* p = mmap(nullptr, map_len, PROT_READ, MAP_SHARED, fd, 0);
        if (p == MAP_FAILED) { err = "mmap failed for " + path; return false; }
        madvise(p, map_len, MADV_RANDOM);
        map_base = (const uint8_t*) p;
        return true;
#endif
    }

    // Ssd: raw row bytes for rows[0..n) into out (n * row_bytes)
    bool raw_ssd(const uint32_t* rws, size_t n, uint8_t* out, std::string& err) {
        constexpr uint64_t PG = strata::platform::DirectFile::alignment();
        miss.clear();
        for (size_t i = 0; i < n; ++i) {
            const uint64_t r = rws[i];
            if (cbits) {
                const uint32_t s = cslot(r);
                if (ctag[s] == r + 1) {
                    std::memcpy(out + i * row_bytes, cdata.data() + (size_t) s * row_bytes, row_bytes);
                    ++st.cache_hits;
                    continue;
                }
            }
            miss.push_back((uint32_t) i);
        }
        if (miss.empty()) return true;
        std::sort(miss.begin(), miss.end(), [&](uint32_t a, uint32_t b) { return rws[a] < rws[b]; });
        size_t k = 0;
        const size_t cap = opt.max_inflight;
        while (k < miss.size()) {
            pages.clear();
            const size_t begin = k;
            while (k < miss.size()) {
                const uint64_t off = data_off + (uint64_t) rws[miss[k]] * row_bytes;
                const uint64_t p0 = off / PG, p1 = (off + row_bytes - 1) / PG;
                size_t add = 0;
                uint64_t last = pages.empty() ? ~0ull : pages.back();
                if (pages.empty() || last < p0) { ++add; last = p0; }
                if (p1 > last) ++add;
                if (pages.size() + add > cap) break;
                if (pages.empty() || pages.back() < p0) pages.push_back(p0);
                if (p1 > pages.back()) pages.push_back(p1);
                ++k;
            }
            // read the chunk's pages: all submitted, then all collected
            size_t submitted = 0, done = 0;
            bool fail = false;
            for (size_t s = 0; s < pages.size(); ++s) {
                if (!dfile.submit(pages[s] * PG, pool + s * PG, (uint32_t) PG, (uint64_t) s, err)) { fail = true; break; }
                ++submitted;
            }
            strata::platform::Completion c[64];
            while (done < submitted) {
                const int m = dfile.wait(c, 64, 30000);
                if (m <= 0) { err = "PLE table: the drive did not answer in 30 s"; return false; }
                for (int j = 0; j < m; ++j) {
                    if (c[j].tag == strata::platform::DirectFile::WAKE_TAG) continue;
                    const uint64_t pg = pages[(size_t) c[j].tag];
                    const uint64_t want = std::min<uint64_t>(PG, file_size - pg * PG);
                    if (!c[j].ok || c[j].bytes < want) { fail = true; err = "PLE table: a page read failed or came back short"; }
                    ++done;
                }
            }
            if (fail) return false;
            st.pages_read += pages.size();
            st.bytes_read += pages.size() * PG;
            for (size_t q = begin; q < k; ++q) {
                const uint32_t i = miss[q];
                const uint64_t off = data_off + (uint64_t) rws[i] * row_bytes;
                const uint64_t p0 = off / PG;
                const size_t s0 = (size_t)(std::lower_bound(pages.begin(), pages.end(), p0) - pages.begin());
                uint8_t* dst = out + (size_t) i * row_bytes;
                const uint64_t in0 = off - p0 * PG;
                const uint64_t first = std::min<uint64_t>(row_bytes, PG - in0);
                std::memcpy(dst, pool + s0 * PG + in0, (size_t) first);
                if (first < row_bytes) std::memcpy(dst + first, pool + (s0 + 1) * PG, (size_t)(row_bytes - first));
                if (cbits) {
                    const uint32_t s = cslot(rws[i]);
                    ctag[s] = (uint64_t) rws[i] + 1;
                    std::memcpy(cdata.data() + (size_t) s * row_bytes, dst, row_bytes);
                }
            }
        }
        return true;
    }
};

PleTable::PleTable() : impl_(new Impl) {}
PleTable::~PleTable() { close(); delete impl_; }
void PleTable::close() { impl_->do_close(); }
bool PleTable::is_open() const { return impl_->open; }
PleMode PleTable::mode() const { return impl_->opt.mode; }
uint64_t PleTable::rows() const { return impl_->rows; }
uint64_t PleTable::tensor_rows() const { return impl_->tensor_rows; }
uint32_t PleTable::row_values() const { return impl_->row_values; }
uint32_t PleTable::row_bytes() const { return impl_->row_bytes; }
float PleTable::scale() const { return impl_->scale; }
PleStats PleTable::stats() const { return impl_->st; }

std::string PleTable::report() const {
    char b[256];
    std::snprintf(b, sizeof b, "ple table (%s): %llu rows served, %llu gathers, %llu rows, %llu cache hits, %llu pages (%.1f MB)",
                  impl_->opt.mode == PleMode::Ram ? "ram" : "ssd", (unsigned long long) impl_->rows, (unsigned long long) impl_->st.gathers,
                  (unsigned long long) impl_->st.rows, (unsigned long long) impl_->st.cache_hits, (unsigned long long) impl_->st.pages_read,
                  (double) impl_->st.bytes_read / 1e6);
    return b;
}

bool PleTable::open(const std::string& shard_path, const PleConfig& cfg, const PleTableOptions& opt, std::string& err) {
    Impl& m = *impl_;
    m.do_close();
    m.st = PleStats{};
    if (!cfg.validate(err)) return false;
    if (opt.max_inflight < 2 || opt.max_inflight > 4096) { err = "PLE table: max_inflight must be in [2, 4096]"; return false; }
    GgufHeader h;
    if (!parse_header(shard_path, h, err)) return false;
    const GgufTensorInfo* t = h.find("per_layer_token_embd.weight");
    if (!t) { err = shard_path + ": no per_layer_token_embd.weight (this is not the PLE shard)"; return false; }
    if (t->type != kGgmlTypeIq4nl) { err = shard_path + ": per_layer_token_embd.weight is not IQ4_NL (ggml type " + std::to_string(t->type) + ")"; return false; }
    if (t->dims.size() != 2 || t->dims[0] != cfg.head_dim) {
        err = shard_path + ": per_layer_token_embd.weight shape does not start with the head dim " + std::to_string(cfg.head_dim);
        return false;
    }
    if (t->dims[1] < cfg.min_rows()) { err = shard_path + ": the table has fewer rows than the PLE head ranges address"; return false; }
    m.cfg = cfg;
    m.opt = opt;
    m.path = shard_path;
    m.row_values = cfg.head_dim;
    m.row_bytes = cfg.head_dim / kIq4nlBlock * kIq4nlBlockBytes;
    m.tensor_rows = t->dims[1];
    m.data_off = h.data_start + t->offset;
    m.file_size = h.file_size;
    const uint64_t need = m.data_off + m.tensor_rows * m.row_bytes;
    if (h.file_size >= need) {
        m.rows = m.tensor_rows;
    } else if (opt.allow_partial && h.file_size > m.data_off) {
        m.rows = (h.file_size - m.data_off) / m.row_bytes;
    } else {
        err = shard_path + ": the file is incomplete (" + std::to_string(h.file_size) + " of " + std::to_string(need) + " bytes)";
        return false;
    }
    m.scale = opt.scale;
    if (const GgufTensorInfo* s = h.find("per_layer_token_embd.scale"); s && s->type == 0 && s->dims.size() == 1 && s->dims[0] == 1) {
        FILE* f = fopen_utf8(shard_path);
        if (f) {
            float v = 0;
            if (seek64(f, h.data_start + s->offset, SEEK_SET) == 0 && std::fread(&v, 4, 1, f) == 1) m.scale = v;
            std::fclose(f);
        }
    }
    if (opt.mode == PleMode::Ram) {
        if (!m.map_ram(err)) { m.do_close(); return false; }
    } else {
        if (!m.dfile.open(shard_path, err)) { m.do_close(); return false; }
        m.pool = (uint8_t*) strata::platform::DirectFile::alloc_aligned((size_t) opt.max_inflight * strata::platform::DirectFile::alignment());
        if (!m.pool) { err = "PLE table: cannot allocate the read buffers"; m.do_close(); return false; }
        m.cbits = 0;
        if (opt.cache_rows) {
            while ((1ull << m.cbits) < opt.cache_rows && m.cbits < 31) ++m.cbits;
            m.cbits = std::max<uint32_t>(m.cbits, 1);
            m.ctag.assign((size_t) 1 << m.cbits, 0);
            m.cdata.assign(((size_t) 1 << m.cbits) * m.row_bytes, 0);
        }
    }
    m.open = true;
    return true;
}

bool PleTable::gather_raw(const uint32_t* rws, size_t n, uint8_t* out, std::string& err) {
    Impl& m = *impl_;
    if (!m.open) { err = "PLE table: not open"; return false; }
    for (size_t i = 0; i < n; ++i)
        if (rws[i] >= m.rows) { err = "PLE table: row " + std::to_string(rws[i]) + " is outside the " + std::to_string(m.rows) + " rows served"; return false; }
    ++m.st.gathers;
    m.st.rows += n;
    if (m.opt.mode == PleMode::Ram) {
        for (size_t i = 0; i < n; ++i) std::memcpy(out + i * m.row_bytes, m.map_base + m.data_off + (uint64_t) rws[i] * m.row_bytes, m.row_bytes);
        return true;
    }
    return m.raw_ssd(rws, n, out, err);
}

bool PleTable::gather(const uint32_t* rws, size_t n, void* out, PleOut t, std::string& err) {
    Impl& m = *impl_;
    if (!m.open) { err = "PLE table: not open"; return false; }
    const uint8_t* src;
    if (m.opt.mode == PleMode::Ram) {
        for (size_t i = 0; i < n; ++i)
            if (rws[i] >= m.rows) { err = "PLE table: row " + std::to_string(rws[i]) + " is outside the " + std::to_string(m.rows) + " rows served"; return false; }
        ++m.st.gathers;
        m.st.rows += n;
        src = nullptr;
    } else {
        if (m.raw.size() < n * m.row_bytes) m.raw.resize(n * m.row_bytes);
        if (!gather_raw(rws, n, m.raw.data(), err)) return false;
        src = m.raw.data();
    }
    const uint32_t dim = m.row_values;
    float tmp[1024];
    std::vector<float> big;
    float* row_f = tmp;
    if (t != PleOut::F32 && dim > 1024) { big.resize(dim); row_f = big.data(); }
    for (size_t i = 0; i < n; ++i) {
        const uint8_t* rb = src ? src + i * m.row_bytes : m.map_base + m.data_off + (uint64_t) rws[i] * m.row_bytes;
        if (t == PleOut::F32) {
            ple_iq4nl_dequant_row(rb, dim, m.scale, (float*) out + i * dim);
        } else {
            ple_iq4nl_dequant_row(rb, dim, m.scale, row_f);
            uint16_t* o = (uint16_t*) out + i * dim;
            if (t == PleOut::F16) for (uint32_t j = 0; j < dim; ++j) o[j] = ple_float_to_half(row_f[j]);
            else for (uint32_t j = 0; j < dim; ++j) o[j] = ple_float_to_bf16(row_f[j]);
        }
    }
    return true;
}

void PleTable::prefetch(const uint32_t* rws, size_t n) {
    Impl& m = *impl_;
    if (!m.open || n == 0) return;
    if (m.opt.mode == PleMode::Ssd) {
        if (m.raw.size() < n * m.row_bytes) m.raw.resize(n * m.row_bytes);
        std::string err;
        gather_raw(rws, n, m.raw.data(), err);   // fills the row cache; an error shows again on the real gather
        return;
    }
    constexpr uint64_t PG = 4096;
    std::vector<uint64_t> pg;
    pg.reserve(n * 2);
    for (size_t i = 0; i < n; ++i) {
        if (rws[i] >= m.rows) continue;
        const uint64_t off = m.data_off + (uint64_t) rws[i] * m.row_bytes;
        pg.push_back(off / PG);
        pg.push_back((off + m.row_bytes - 1) / PG);
    }
    std::sort(pg.begin(), pg.end());
    pg.erase(std::unique(pg.begin(), pg.end()), pg.end());
#if defined(_WIN32)
    std::vector<WIN32_MEMORY_RANGE_ENTRY> e(pg.size());
    for (size_t i = 0; i < pg.size(); ++i) { e[i].VirtualAddress = (PVOID)(m.map_base + pg[i] * PG); e[i].NumberOfBytes = PG; }
    if (!e.empty()) PrefetchVirtualMemory(GetCurrentProcess(), e.size(), e.data(), 0);
#else
    for (uint64_t p : pg) madvise((void*) (m.map_base + p * PG), PG, MADV_WILLNEED);
#endif
}

}  // namespace strata::poly

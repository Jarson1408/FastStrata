// src/poly/qsa_test.cu - checks the Qwen4 QSA kernels (kernels_qsa.cu) against a double-precision CPU reference written
// from llama.cpp mainline's build_qsa_sel / build_attn_qsa, and times them.  Links kernels.cu for store_f16 / store_q8 /
// store_q4 (the real cache writers); the quantised caches are read back and decoded on the host (independent decoder).
//
// Reference per token (position r, nv = (r + 1) / 4 complete blocks):
//   pooled(b)  = rope(rms_norm(((h(k0) + h(k1)) + h(k2) + h(k3)) / 4) * k_norm) at position 4b, h = fp16 rounding
//                (mainline's fp16 indexer cache; the f32 variant skips it), stored as fp16
//   q_h        = rope(rms_norm(qraw_h) * q_norm) at r
//   score(b)   = sum_h relu(q_h . pooled(b)) / sqrt(128)       (pooled: the GPU's stored keys, read back)
//   cells      = nv <= 512 ? 0..r : the cells of the 512 best blocks (ties: lower block) + 4nv..r
//   out_h      = softmax(q_h . K / 16) V over the cells, KV head h / 8
// Selection must equal the reference's set; a difference is accepted only for blocks whose double score lies within
// 2e-5 relative of the cut (a float vs double near-tie) and is counted.  Attention within 1e-3 of the largest value.
#include "strata/poly/kernels.hpp"
#include "strata/poly/kernels_qsa.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace strata::poly;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); std::exit(2); } } while (0)

constexpr int D = 128, KVW = 512, QW = 4096, IQW = 512;
constexpr float EPS = 1e-6f, BASE = 1e7f;
constexpr int NROT = 64;
constexpr float SCALE = 1.0f / 16.0f;

static std::mt19937 rng(20261204);
static float nrand() { return std::normal_distribution<float>(0.f, 1.f)(rng); }
static float urand(float a, float b) { return std::uniform_real_distribution<float>(a, b)(rng); }
static double rh(double x) { return (double) __half2float(__float2half((float) x)); }

static bool g_ok = true;
static std::string g_only;   // time_cases: only the cases whose label contains this
static bool g_qpos = false;   // queries' last 64 values positive (the zero-score tie case)
#define FAILF(...) do { g_ok = false; std::printf("  FAIL: " __VA_ARGS__); std::printf("\n"); } while (0)

// ---------------------------------------------------------------------------------------------------------- data
struct Data {
    int N = 0;
    std::vector<float> kraw, K, V, kn, qn;   // kraw [N][128], K and V [N][512]
};
static Data make_data(int N) {
    Data d; d.N = N;
    d.kraw.resize((size_t) N * D); d.K.resize((size_t) N * KVW); d.V.resize((size_t) N * KVW);
    for (auto& v : d.kraw) v = nrand();
    for (auto& v : d.K) v = nrand();
    for (auto& v : d.V) v = nrand();
    d.kn.resize(D); d.qn.resize(D);
    for (auto& v : d.kn) v = urand(0.5f, 1.5f);
    for (auto& v : d.qn) v = urand(0.5f, 1.5f);
    return d;
}

struct Fmt { QsaKv kv; bool f32; const char* name; };

static size_t row_bytes(QsaKv kv, bool keys) {
    switch (kv) {
        case QsaKv::F16: return KVW * 2;
        case QsaKv::Q8: return KVW + KVW / 16;
        case QsaKv::Q4V: return keys ? KVW + KVW / 16 : KVW / 2 + KVW / 16;
        case QsaKv::Q4: return KVW / 2 + KVW / 16;
    }
    return 0;
}
static bool is_q8(QsaKv kv, bool keys) { return kv == QsaKv::Q8 || (kv == QsaKv::Q4V && keys); }

// stores N rows of x (device, N * 512 floats) into a cache of the format
static void store_rows(QsaKv kv, bool keys, const float* d_x, void* cache, int64_t pos, int rows) {
    if (kv == QsaKv::F16) store_f16(d_x, (uint16_t*) cache, KVW, pos, rows, nullptr);
    else if (is_q8(kv, keys)) store_q8(d_x, (uint8_t*) cache, KVW, pos, nullptr, rows, nullptr);
    else store_q4(d_x, (uint8_t*) cache, KVW, pos, nullptr, rows, nullptr);
}

// host decode of a cache read back from the card (the reader formulas of kernels.cu, written again)
static int q4_nibble_h(int k) { return k / 2 + 4 * (k % 2); }
static void decode_cache(QsaKv kv, bool keys, const std::vector<uint8_t>& raw, int rows, std::vector<float>& out) {
    out.resize((size_t) rows * KVW);
    const size_t rb = row_bytes(kv, keys);
    for (int r = 0; r < rows; ++r) {
        const uint8_t* p = raw.data() + r * rb;
        for (int c = 0; c < KVW; ++c) {
            float v;
            if (kv == QsaKv::F16) {
                uint16_t b; std::memcpy(&b, p + 2 * c, 2); __half h; std::memcpy(&h, &b, 2); v = __half2float(h);
            } else if (is_q8(kv, keys)) {
                uint16_t b; std::memcpy(&b, p + KVW + 2 * (c / 32), 2); __half h; std::memcpy(&h, &b, 2);
                v = __half2float(h) * float((int8_t) p[c]);
            } else {
                uint16_t b; std::memcpy(&b, p + KVW / 2 + 2 * (c / 32), 2); __half h; std::memcpy(&h, &b, 2);
                const int nib = q4_nibble_h(c % 8);
                v = __half2float(h) * float(int((p[c / 8 * 4 + nib / 2] >> (4 * (nib % 2))) & 15) - 8);
            }
            out[(size_t) r * KVW + c] = v;
        }
    }
}

// --------------------------------------------------------------------------------------------------- reference
static void norm_rope_ref(std::vector<double>& x, const float* w, double pos) {   // 128 values, in place
    double ss = 0; for (double v : x) ss += v * v;
    const double sc = 1.0 / std::sqrt(ss / D + (double) EPS);
    for (int i = 0; i < D; ++i) x[i] = x[i] * sc * w[i];
    for (int j = 0; j < NROT / 2; ++j) {
        const double th = pos * std::pow((double) BASE, -2.0 * j / NROT);
        const double a = x[j], b = x[j + NROT / 2];
        x[j] = a * std::cos(th) - b * std::sin(th);
        x[j + NROT / 2] = a * std::sin(th) + b * std::cos(th);
    }
}
static std::vector<double> pool_ref(const Data& d, int b, bool f32) {
    std::vector<double> m(D);
    for (int i = 0; i < D; ++i) {
        double a[4];
        for (int k = 0; k < 4; ++k) { a[k] = d.kraw[(size_t) (4 * b + k) * D + i]; if (!f32) a[k] = rh(a[k]); }
        m[i] = (((a[0] + a[1]) + a[2]) + a[3]) * 0.25;
    }
    norm_rope_ref(m, d.kn.data(), 4.0 * b);
    return m;
}

struct Stats {
    long tokens = 0, sparse = 0, sel_exact = 0, sel_near = 0, sel_fail = 0, pool_blocks = 0, pool_exact = 0;
    double pool_ulp = 0, q_err = 0, attn_err = 0, attn_err_orig = 0;
    void merge(const Stats& o) {
        tokens += o.tokens; sparse += o.sparse; sel_exact += o.sel_exact; sel_near += o.sel_near; sel_fail += o.sel_fail;
        pool_blocks += o.pool_blocks; pool_exact += o.pool_exact;
        pool_ulp = std::max(pool_ulp, o.pool_ulp); q_err = std::max(q_err, o.q_err);
        attn_err = std::max(attn_err, o.attn_err); attn_err_orig = std::max(attn_err_orig, o.attn_err_orig);
    }
};

// ------------------------------------------------------------------------------------------------ the harness
struct Run {
    const Data* d = nullptr;
    Fmt fmt{};
    float *kraw = nullptr, *ring = nullptr, *kn = nullptr, *qn = nullptr;
    void *pool = nullptr, *kc = nullptr, *vc = nullptr;
    int ring_rows = 16;
    std::vector<float> Kd, Vd;   // decoded caches (what the card reads)
    int N = 0;
    // scratch, grown on demand
    size_t cap_n = 0;
    float *qraw = nullptr, *qidx = nullptr, *qa = nullptr, *out = nullptr, *score = nullptr, *work = nullptr;
    int32_t* sel = nullptr;
    size_t score_cap = 0, work_cap = 0;
    // results of the last call
    std::vector<int32_t> last_sel;
    std::vector<float> last_out;
};

static void run_init(Run& r, const Data& d, Fmt f) {
    r.d = &d; r.fmt = f; r.N = d.N;
    const size_t N = d.N;
    CK(cudaMalloc(&r.kraw, N * D * 4)); CK(cudaMemcpy(r.kraw, d.kraw.data(), N * D * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&r.ring, qsa_ring_bytes(r.ring_rows))); CK(cudaMemset(r.ring, 0, qsa_ring_bytes(r.ring_rows)));
    CK(cudaMalloc(&r.pool, std::max<size_t>(16, qsa_pool_bytes(N + 4, f.f32)))); CK(cudaMemset(r.pool, 0, std::max<size_t>(16, qsa_pool_bytes(N + 4, f.f32))));
    CK(cudaMalloc(&r.kn, D * 4)); CK(cudaMemcpy(r.kn, d.kn.data(), D * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&r.qn, D * 4)); CK(cudaMemcpy(r.qn, d.qn.data(), D * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&r.kc, N * row_bytes(f.kv, true))); CK(cudaMalloc(&r.vc, N * row_bytes(f.kv, false)));
    float* tmp; const int chunk = 4096;
    CK(cudaMalloc(&tmp, (size_t) chunk * KVW * 4));
    for (int p = 0; p < d.N; p += chunk) {
        const int n = std::min(chunk, d.N - p);
        CK(cudaMemcpy(tmp, d.K.data() + (size_t) p * KVW, (size_t) n * KVW * 4, cudaMemcpyHostToDevice));
        store_rows(f.kv, true, tmp, r.kc, p, n);
        CK(cudaMemcpy(tmp, d.V.data() + (size_t) p * KVW, (size_t) n * KVW * 4, cudaMemcpyHostToDevice));
        store_rows(f.kv, false, tmp, r.vc, p, n);
    }
    CK(cudaDeviceSynchronize()); CK(cudaFree(tmp));
    for (int pass = 0; pass < 2; ++pass) {
        const bool keys = pass == 0;
        std::vector<uint8_t> raw(N * row_bytes(f.kv, keys));
        CK(cudaMemcpy(raw.data(), keys ? r.kc : r.vc, raw.size(), cudaMemcpyDeviceToHost));
        decode_cache(f.kv, keys, raw, d.N, keys ? r.Kd : r.Vd);
    }
}
static void run_free(Run& r) {
    for (void* p : {(void*) r.kraw, (void*) r.ring, r.pool, (void*) r.kn, (void*) r.qn, r.kc, r.vc, (void*) r.qraw,
                    (void*) r.qidx, (void*) r.qa, (void*) r.out, (void*) r.score, (void*) r.work, (void*) r.sel})
        if (p) CK(cudaFree(p));
    r = Run();
}
static void grow(Run& r, int n, size_t score_need, size_t work_need) {
    if ((size_t) n > r.cap_n) {
        for (void* p : {(void*) r.qraw, (void*) r.qidx, (void*) r.qa, (void*) r.out, (void*) r.sel}) if (p) CK(cudaFree(p));
        CK(cudaMalloc(&r.qraw, (size_t) n * IQW * 4)); CK(cudaMalloc(&r.qidx, (size_t) n * IQW * 4));
        CK(cudaMalloc(&r.qa, (size_t) n * QW * 4)); CK(cudaMalloc(&r.out, (size_t) n * QW * 4));
        CK(cudaMalloc(&r.sel, (size_t) n * 512 * 4)); r.cap_n = n;
    }
    if (score_need > r.score_cap) { if (r.score) CK(cudaFree(r.score)); CK(cudaMalloc(&r.score, score_need * 4)); r.score_cap = score_need; }
    if (work_need > r.work_cap) { if (r.work) CK(cudaFree(r.work)); CK(cudaMalloc(&r.work, std::max<size_t>(work_need, 1) * 4)); r.work_cap = work_need; }
}

// attention reference of one token over a cell list; K, V as given (N x 512), q [16][256]; returns [16][256]
static void attn_ref(const std::vector<float>& K, const std::vector<float>& V, const float* q, const std::vector<int>& cells,
                     std::vector<double>& o) {
    o.assign(QW, 0.0);
    std::vector<double> s(cells.size());
    for (int h = 0; h < 16; ++h) {
        const int kvh = h / 8;
        double mx = -1e300;
        for (size_t i = 0; i < cells.size(); ++i) {
            const float* k = &K[(size_t) cells[i] * KVW + kvh * 256];
            double a = 0; for (int dd = 0; dd < 256; ++dd) a += (double) q[h * 256 + dd] * k[dd];
            s[i] = a * SCALE; mx = std::max(mx, s[i]);
        }
        double sum = 0; for (auto& v : s) { v = std::exp(v - mx); sum += v; }
        for (size_t i = 0; i < cells.size(); ++i) {
            const float* v = &V[(size_t) cells[i] * KVW + kvh * 256];
            const double p = s[i] / sum;
            for (int dd = 0; dd < 256; ++dd) o[h * 256 + dd] += p * v[dd];
        }
    }
}

// One call of the layer: store, query, select, attend; then the checks on up to `sample` spread tokens plus the tokens
// whose position lies in [x_lo, x_hi] windows.  gpu_pool: the pool read back for the pool checks (done by the caller).
static void do_call(Run& r, int64_t pos, int n, int sample, bool check, Stats& st, size_t score_floats_limit = 0) {
    const Data& d = *r.d;
    const int stride = (d.N / 4) + 8;
    size_t score_floats = score_floats_limit ? score_floats_limit : size_t(stride) * std::min(n, 1024);
    grow(r, n, score_floats, qsa_attend_work_floats(n));
    std::vector<float> qraw((size_t) n * IQW), qa((size_t) n * QW);
    for (auto& v : qraw) v = nrand();
    if (g_qpos) for (size_t i = 0; i < qraw.size(); ++i) if (i % D >= NROT) qraw[i] = std::fabs(qraw[i]);
    for (auto& v : qa) v = nrand();
    CK(cudaMemcpy(r.qraw, qraw.data(), qraw.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(r.qa, qa.data(), qa.size() * 4, cudaMemcpyHostToDevice));
    qsa_idx_store(r.kraw + (size_t) pos * D, r.ring, r.ring_rows, r.pool, r.fmt.f32, r.kn, EPS, BASE, NROT, pos, n, nullptr);
    qsa_idx_query(r.qraw, r.qn, r.qidx, EPS, BASE, NROT, pos, n, nullptr);
    qsa_select(r.qidx, r.pool, r.fmt.f32, r.score, stride, score_floats, r.sel, pos, n, nullptr);
    qsa_attend(r.qa, r.kc, r.vc, r.fmt.kv, r.sel, r.out, r.work, SCALE, pos, n, nullptr);
    CK(cudaDeviceSynchronize());
    {   // keep the last token's selection and output
        r.last_sel.assign(512, -1);
        r.last_out.assign(QW, 0);
        CK(cudaMemcpy(r.last_sel.data(), r.sel + (size_t) (n - 1) * 512, 512 * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(r.last_out.data(), r.out + (size_t) (n - 1) * QW, QW * 4, cudaMemcpyDeviceToHost));
    }
    if (!check) return;
    // tokens to check
    std::vector<int> toks;
    for (int i = 0; i < sample && i < n; ++i) toks.push_back(n <= sample ? i : int((int64_t) i * (n - 1) / std::max(1, sample - 1)));
    toks.push_back(n - 1);
    const int64_t wins[][2] = {{2044, 2060}, {7996, 8004}, {39996, 40004}};
    for (auto& w : wins) for (int64_t p = std::max<int64_t>(pos, w[0]); p <= std::min<int64_t>(pos + n - 1, w[1]); ++p) toks.push_back(int(p - pos));
    std::sort(toks.begin(), toks.end()); toks.erase(std::unique(toks.begin(), toks.end()), toks.end());
    // the GPU's pooled keys, read back
    const int nb_all = int((pos + n) / 4);
    std::vector<uint8_t> praw(qsa_pool_bytes((int64_t) nb_all * 4, r.fmt.f32));
    CK(cudaMemcpy(praw.data(), r.pool, praw.size(), cudaMemcpyDeviceToHost));
    auto gpool = [&](int b, int i) -> double {
        if (r.fmt.f32) return ((const float*) praw.data())[(size_t) b * D + i];
        uint16_t u = ((const uint16_t*) praw.data())[(size_t) b * D + i]; __half h; std::memcpy(&h, &u, 2); return __half2float(h);
    };
    std::vector<float> g_qidx((size_t) n * IQW), g_out((size_t) n * QW);
    CK(cudaMemcpy(g_qidx.data(), r.qidx, g_qidx.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(g_out.data(), r.out, g_out.size() * 4, cudaMemcpyDeviceToHost));
    std::vector<int32_t> g_sel((size_t) n * 512);
    if (qsa_needs_select(pos, n)) CK(cudaMemcpy(g_sel.data(), r.sel, g_sel.size() * 4, cudaMemcpyDeviceToHost));

    for (int t : toks) {
        const int64_t rr = pos + t;
        const int nv = int((rr + 1) / 4);
        ++st.tokens;
        // query reference
        std::vector<double> qref((size_t) 4 * D);
        for (int h = 0; h < 4; ++h) {
            std::vector<double> x(D);
            for (int i = 0; i < D; ++i) x[i] = qraw[(size_t) t * IQW + h * D + i];
            norm_rope_ref(x, d.qn.data(), (double) rr);
            double mx = 0, e = 0;
            for (int i = 0; i < D; ++i) { qref[h * D + i] = x[i]; mx = std::max(mx, std::fabs(x[i])); e = std::max(e, std::fabs(x[i] - g_qidx[(size_t) t * IQW + h * D + i])); }
            st.q_err = std::max(st.q_err, e / mx);
        }
        std::vector<int> cells;
        if (nv <= 512) {
            for (int c = 0; c <= rr; ++c) cells.push_back(c);
        } else {
            ++st.sparse;
            std::vector<double> sc(nv);
            for (int b = 0; b < nv; ++b) {
                double s = 0;
                for (int h = 0; h < 4; ++h) {
                    double a = 0; for (int i = 0; i < D; ++i) a += qref[h * D + i] * gpool(b, i);
                    s += std::max(a, 0.0) / std::sqrt((double) D);
                }
                sc[b] = s;
            }
            std::vector<int> idx(nv); std::iota(idx.begin(), idx.end(), 0);
            std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return sc[a] > sc[b]; });   // ties: lower block first
            std::vector<int> want(idx.begin(), idx.begin() + 512); std::sort(want.begin(), want.end());
            const double cut = sc[idx[511]];
            std::vector<int> got(g_sel.begin() + (size_t) t * 512, g_sel.begin() + (size_t) t * 512 + 512);
            bool valid = std::is_sorted(got.begin(), got.end()) && std::adjacent_find(got.begin(), got.end()) == got.end() &&
                         got.front() >= 0 && got.back() < nv;
            if (valid && got == want) ++st.sel_exact;
            else {
                bool near = valid;
                std::vector<int> diff;
                std::set_symmetric_difference(got.begin(), got.end(), want.begin(), want.end(), std::back_inserter(diff));
                for (int b : diff) if (!valid || std::fabs(sc[b] - cut) > 2e-5 * cut + 1e-7) near = false;
                if (near) { ++st.sel_near; } else { ++st.sel_fail; FAILF("selection differs at position %lld (%zu blocks differ, valid=%d)", (long long) rr, diff.size(), (int) valid); }
            }
            for (int b : got) for (int j = 0; j < 4; ++j) cells.push_back(b * 4 + j);   // the GPU's set (checked above)
            for (int c = nv * 4; c <= rr; ++c) cells.push_back(c);
        }
        std::vector<double> ref;
        attn_ref(r.Kd, r.Vd, &qa[(size_t) t * QW], cells, ref);
        double mx = 0, e = 0;
        for (int i = 0; i < QW; ++i) { mx = std::max(mx, std::fabs(ref[i])); e = std::max(e, std::fabs(ref[i] - g_out[(size_t) t * QW + i])); }
        st.attn_err = std::max(st.attn_err, e / mx);
        if (r.fmt.kv != QsaKv::F16 || true) {   // against the unquantised K, V: the cache's own error
            attn_ref(d.K, d.V, &qa[(size_t) t * QW], cells, ref);
            double mx2 = 0, e2 = 0;
            for (int i = 0; i < QW; ++i) { mx2 = std::max(mx2, std::fabs(ref[i])); e2 = std::max(e2, std::fabs(ref[i] - g_out[(size_t) t * QW + i])); }
            st.attn_err_orig = std::max(st.attn_err_orig, e2 / mx2);
        }
    }
}

// pooled keys of blocks [0, nb) against the reference: ulp-level agreement
static void check_pool(Run& r, int nb, Stats& st) {
    std::vector<uint8_t> praw(qsa_pool_bytes((int64_t) nb * 4, r.fmt.f32));
    CK(cudaMemcpy(praw.data(), r.pool, praw.size(), cudaMemcpyDeviceToHost));
    const int step = std::max(1, nb / 400);
    for (int b = 0; b < nb; b += step) {
        const auto ref = pool_ref(*r.d, b, r.fmt.f32);
        bool exact = true;
        for (int i = 0; i < D; ++i) {
            double g;
            if (r.fmt.f32) g = ((const float*) praw.data())[(size_t) b * D + i];
            else { uint16_t u = ((const uint16_t*) praw.data())[(size_t) b * D + i]; __half h; std::memcpy(&h, &u, 2); g = __half2float(h); }
            const double want = r.fmt.f32 ? ref[i] : rh(ref[i]);
            const double tol = r.fmt.f32 ? 5e-5 * std::fabs(ref[i]) + 1e-7 : std::ldexp(1.0, -10) * std::fabs(ref[i]) + 1e-6;   // 1 fp16 ulp
            const double err = std::fabs(g - want);
            if (err > 0) exact = false;
            st.pool_ulp = std::max(st.pool_ulp, err / tol);
            if (err > tol) { FAILF("pooled key block %d value %d: gpu %g ref %g", b, i, g, want); return; }
        }
        ++st.pool_blocks; st.pool_exact += exact;
    }
}

static std::vector<uint8_t> read_pool(Run& r, int nb) {
    std::vector<uint8_t> p(qsa_pool_bytes((int64_t) nb * 4, r.fmt.f32));
    CK(cudaMemcpy(p.data(), r.pool, p.size(), cudaMemcpyDeviceToHost));
    return p;
}

typedef std::vector<std::pair<int64_t, int>> Calls;
static Calls chunked(int64_t from, int64_t to, int chunk) {
    Calls c; for (int64_t p = from; p < to; p += chunk) c.push_back({p, (int) std::min<int64_t>(chunk, to - p)}); return c;
}
static Calls cat(Calls a, const Calls& b) { a.insert(a.end(), b.begin(), b.end()); return a; }

static Stats run_case(const char* name, const Data& d, Fmt f, const Calls& calls, int sample, bool check_pools = true,
                      Run* keep = nullptr, size_t score_floats = 0) {
    Run local; Run& r = keep ? *keep : local;
    run_init(r, d, f);
    Stats st;
    int64_t end = 0;
    for (auto& c : calls) { do_call(r, c.first, c.second, sample, true, st, score_floats); end = c.first + c.second; }
    if (check_pools) check_pool(r, int(end / 4), st);
    std::printf("[%-26s %-8s] tokens %4ld (sparse %3ld) sel exact %ld near-tie %ld FAIL %ld | pool blocks %ld exact %ld max err %.2f ulp | q err %.1e | attn err %.2e (vs fp32 K/V %.2e)\n",
                name, f.name, st.tokens, st.sparse, st.sel_exact, st.sel_near, st.sel_fail, st.pool_blocks, st.pool_exact, st.pool_ulp, st.q_err, st.attn_err, st.attn_err_orig);
    if (st.attn_err > 1e-3) FAILF("attention error %.2e > 1e-3", st.attn_err);
    if (st.q_err > 1e-4) FAILF("query error %.2e", st.q_err);
    if (!keep) run_free(r);
    return st;
}

// ---------------------------------------------------------------------------------------------------- timing
// ms per call: the minimum over 10 samples of the mean of `reps` back-to-back calls (the card is shared with the
// desktop and other processes: the minimum is the call's own time)
static float time_ms(const std::function<void()>& fn, int reps = 10) {
    fn(); CK(cudaDeviceSynchronize());
    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    float best = 1e30f;
    for (int s = 0; s < 10; ++s) {
        CK(cudaEventRecord(a));
        for (int i = 0; i < reps; ++i) fn();
        CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
        float ms; CK(cudaEventElapsedTime(&ms, a, b));
        best = std::min(best, ms / reps);
    }
    CK(cudaEventDestroy(a)); CK(cudaEventDestroy(b));
    return best;
}

static void time_cases() {
    std::printf("\ntimings (RTX 3060 Laptop, ms per layer call, min of 10 samples of 10 calls; select = score + top-512; sparse only when > 2051 cells)\n");
    const int N = 131072 + 16;
    // device data straight from random numbers, in chunks
    Data d; d.N = N;   // only kn / qn used
    d.kn.assign(D, 1.0f); d.qn.assign(D, 1.0f);
    for (Fmt f : {Fmt{QsaKv::F16, false, "fp16"}, Fmt{QsaKv::Q8, false, "q8"}}) {
        Run r; r.d = &d; r.fmt = f; r.N = N;
        CK(cudaMalloc(&r.kraw, (size_t) N * D * 4));
        CK(cudaMalloc(&r.ring, qsa_ring_bytes(16))); CK(cudaMemset(r.ring, 0, qsa_ring_bytes(16)));
        CK(cudaMalloc(&r.pool, qsa_pool_bytes(N + 4, false)));
        CK(cudaMalloc(&r.kn, D * 4)); CK(cudaMemcpy(r.kn, d.kn.data(), D * 4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&r.qn, D * 4)); CK(cudaMemcpy(r.qn, d.qn.data(), D * 4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&r.kc, (size_t) N * row_bytes(f.kv, true))); CK(cudaMalloc(&r.vc, (size_t) N * row_bytes(f.kv, false)));
        float* tmp; const int chunk = 8192;
        CK(cudaMalloc(&tmp, (size_t) chunk * KVW * 4));
        std::vector<float> h((size_t) chunk * KVW);
        for (int p = 0; p < N; p += chunk) {
            const int n = std::min(chunk, N - p);
            for (int pass = 0; pass < 3; ++pass) {
                for (size_t i = 0; i < (size_t) n * (pass == 0 ? D : KVW); ++i) h[i] = nrand();
                CK(cudaMemcpy(pass == 0 ? r.kraw + (size_t) p * D : tmp, h.data(), (size_t) n * (pass == 0 ? D : KVW) * 4, cudaMemcpyHostToDevice));
                if (pass) store_rows(f.kv, pass == 1, tmp, pass == 1 ? r.kc : r.vc, p, n);
            }
        }
        CK(cudaFree(tmp));
        for (int p = 0; p < N - 512; p += 512) qsa_idx_store(r.kraw + (size_t) p * D, r.ring, 16, r.pool, false, r.kn, EPS, BASE, NROT, p, 512, nullptr);
        CK(cudaDeviceSynchronize());
        std::printf(" cache %s\n", f.name);
        std::printf("  %-22s %8s %8s %8s %8s %8s\n", "case", "store", "query", "select", "attend", "total");
        struct Tc { int cells, n; const char* label; };
        for (Tc tc : {Tc{2048, 1, "2K  decode n=1"}, Tc{2048, 3, "2K  decode n=3"}, Tc{32768, 1, "32K decode n=1"},
                      Tc{32768, 3, "32K decode n=3"}, Tc{131072, 1, "128K decode n=1"}, Tc{131072, 3, "128K decode n=3"},
                      Tc{32768, 512, "32K prompt n=512"}, Tc{131072, 512, "128K prompt n=512"}}) {
            if (!g_only.empty() && std::string(tc.label).find(g_only) == std::string::npos) continue;
            const int64_t pos = tc.cells - tc.n;   // the call ends at `cells`; pos % 4 == 3 - worst case for decode pooling
            const int64_t pos4 = tc.n == 1 ? tc.cells - 1 : pos;
            const int stride = N / 4 + 8;
            const size_t sf = size_t(stride) * std::min(tc.n, 512);
            grow(r, tc.n, sf, qsa_attend_work_floats(tc.n));
            CK(cudaMemset(r.qraw, 0, (size_t) tc.n * IQW * 4));
            std::vector<float> hq((size_t) tc.n * IQW); for (auto& v : hq) v = nrand();
            CK(cudaMemcpy(r.qraw, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice));
            std::vector<float> hqa((size_t) tc.n * QW); for (auto& v : hqa) v = nrand();
            CK(cudaMemcpy(r.qa, hqa.data(), hqa.size() * 4, cudaMemcpyHostToDevice));
            auto st = [&] { qsa_idx_store(r.kraw + (size_t) pos4 * D, r.ring, 16, r.pool, false, r.kn, EPS, BASE, NROT, pos4, tc.n, nullptr); };
            auto qu = [&] { qsa_idx_query(r.qraw, r.qn, r.qidx, EPS, BASE, NROT, pos4, tc.n, nullptr); };
            auto se = [&] { qsa_select(r.qidx, r.pool, false, r.score, stride, sf, r.sel, pos4, tc.n, nullptr); };
            auto at = [&] { qsa_attend(r.qa, r.kc, r.vc, f.kv, r.sel, r.out, r.work, SCALE, pos4, tc.n, nullptr); };
            qu(); CK(cudaDeviceSynchronize());
            const float a = time_ms(st), b = time_ms(qu), c = time_ms(se), e = time_ms(at);
            const float tot = time_ms([&] { st(); qu(); se(); at(); });
            std::printf("  %-22s %8.4f %8.4f %8.4f %8.4f %8.4f\n", tc.label, a, b, c, e, tot);
        }
        run_free(r);
    }
}

// --------------------------------------------------------------------------------------------------------- main
int main(int argc, char** argv) {
    const bool quick = argc > 1 && std::string(argv[1]) == "--quick";
    const bool no_time = argc > 1 && std::string(argv[1]) == "--no-time";
    const Fmt F16{QsaKv::F16, false, "fp16"}, F16P{QsaKv::F16, true, "fp16/f32p"}, Q8{QsaKv::Q8, false, "q8"},
        Q4V{QsaKv::Q4V, false, "q4v"}, Q4{QsaKv::Q4, false, "q4"};
    if (argc > 1 && std::string(argv[1]) == "--time-only") { if (argc > 2) g_only = argv[2]; time_cases(); return 0; }
    std::printf("QSA kernels vs double reference (selection: exact sets; attention: max |diff| / max |ref|)\n");

    // 1. the dense / sparse boundary: prompts ending at 2044..2060 cells, then decode n = 1 through every tail and n = 3
    {
        Data d = make_data(2072);
        for (Fmt f : {F16, F16P, Q8, Q4V, Q4}) {
            run_case("prompt 2060 one call", d, f, {{0, 2060}}, 8);
            Calls c = {{0, 2044}};
            for (int p = 2044; p < 2060; ++p) c.push_back({p, 1});
            c.push_back({2060, 3}); c.push_back({2063, 3}); c.push_back({2066, 3});
            run_case("decode 2044..2068 n=1,3", d, f, c, 4);
            if (quick) break;
        }
    }
    // 2. 8,000 cells: a prompt split in calls (7 + 300 + 1 + ...) against one call: pooled keys bit for bit, last token
    {
        Data d = make_data(8008);
        for (Fmt f : {F16, Q4}) {
            Run ra, rb;
            run_case("split 7+300+rest+decode", d, f, {{0, 7}, {7, 300}, {307, 7693}, {8000, 1}, {8001, 3}, {8004, 4}}, 6, true, &ra, size_t(8008 / 4 + 8) * 41);
            run_case("one call 8008", d, f, {{0, 8008}}, 6, true, &rb, size_t(8008 / 4 + 8) * 4100);
            const auto pa = read_pool(ra, 2002), pb = read_pool(rb, 2002);
            std::printf("  pooled keys of the split run == the one-call run: %s\n", pa == pb ? "bit for bit" : "DIFFERENT");
            if (pa != pb) FAILF("pool differs between call splits");
            // the same last token (position 8007) as call (8004, 4) token 3 vs the one-call's token 8007: re-run both as decode
            run_free(ra); run_free(rb);
        }
    }
    // 3. 40,000 cells in prompt chunks of 512 and a decode tail
    if (!quick) {
        Data d = make_data(40016);
        for (Fmt f : {F16, Q4V}) {
            Calls c = chunked(0, 39990, 512);
            c.push_back({39990, 1}); c.push_back({39991, 3}); c.push_back({39994, 8}); c.push_back({40002, 1}); c.push_back({40003, 3});
            run_case("40K prompt 512 + decode", d, f, c, 2);
        }
    }
    // 3b. 8,000 cells in prompt chunks (every position class) and decode n = 1 tail
    {
        Data d = make_data(8010);
        Calls c = chunked(0, 7990, 300);
        for (int p = 7990; p < 8004; ++p) c.push_back({p, 1});
        run_case("8K chunks + decode", d, F16, c, 5);
    }
    // 4. ties: the keys are one of 3 templates in the unrotated half (exactly equal scores); the cut falls inside a tie
    {
        Data d = make_data(3016);
        std::vector<std::vector<float>> tpl(3, std::vector<float>(4 * D));
        for (auto& t : tpl) for (int i = 0; i < 4 * D; ++i) t[i] = (i % D) < NROT ? 0.0f : nrand();
        for (int b = 0; b < 3016 / 4; ++b) std::memcpy(&d.kraw[(size_t) b * 4 * D], tpl[b % 3].data(), 4 * D * 4);
        for (Fmt f : {F16, F16P}) run_case("ties: 3 equal templates", d, f, cat(chunked(0, 2998, 500), {{2998, 1}, {2999, 3}, {3002, 1}, {3003, 1}}), 6);
    }
    // 5. ties among zero scores: almost every score is relu(negative) = 0, 150 blocks have a positive one
    {
        Data d = make_data(3016);
        for (int b = 0; b < 3016 / 4; ++b) for (int k = 0; k < 4; ++k) for (int i = 0; i < D; ++i) {
            float& v = d.kraw[(size_t) (4 * b + k) * D + i];
            v = i < NROT ? 0.0f : 1.0f + std::fabs(v);
        }
        // half the blocks get negated keys: with positive query values their dots are negative and relu gives exactly 0
        for (int b = 0; b < 3016 / 4; ++b) if (rng() % 2) for (int k = 0; k < 4; ++k) for (int i = NROT; i < D; ++i) d.kraw[(size_t) (4 * b + k) * D + i] *= -1.0f;
        g_qpos = true;
        run_case("ties: half zero scores", d, F16, cat(chunked(0, 2998, 500), {{2998, 1}, {2999, 3}, {3002, 1}}), 6);
        g_qpos = false;
    }

    if (!no_time && !quick) time_cases();
    std::printf("\n%s\n", g_ok ? "ALL OK" : "FAILED");
    return g_ok ? 0 : 1;
}

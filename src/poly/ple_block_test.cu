// src/poly/ple_block_test.cu - checks Qwen4's layer-1 PLE block (kernels_ple.cu) against a double-precision CPU
// reference written from llama.cpp mainline's build_ple (qwen4exp.cpp L1442-1514), at the real shapes with random
// weights (BF16 key/value, F32 norms, F16 conv taps), and times each kernel.
//
//   cases: n in {1, 3, 8, 512, 4096} from position 0; a prompt of 7 + 300 + 1 against one call of 308; a rollback of 3
//   positions (small call) and of 5 positions after a long call, then re-decoding; a snapshot at position 1000 saved,
//   loaded into a second ring and resumed, bit for bit the same as the live ring.
// Metric: max |PLE delta - reference delta| / max |reference delta| over the checked rows, where delta = R' - R (the
// block's own contribution, so the residual does not hide an error); limit 1e-3.  From 512 rows a spread sample of rows
// is checked (rows are independent given the history; the history rows of each are computed by the reference too).
#include "strata/poly/kernels_ple.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <set>
#include <thread>
#include <vector>

using namespace strata::poly;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); std::exit(2); } } while (0)

constexpr int D = 2048, HCN = 4, W = 8192, K = 4, DIL = 3;
constexpr float EPS = 1e-6f;
constexpr int T = 4200;   // positions of random inputs

static std::mt19937 rng(777);
static float urand(float a, float b) { return std::uniform_real_distribution<float>(a, b)(rng); }

static uint16_t f2bf(float f) {
    uint32_t u; std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}
static float bf2f(uint16_t b) { uint32_t u = (uint32_t) b << 16; float f; std::memcpy(&f, &u, 4); return f; }

// host copies (decoded exactly) and device copies
static std::vector<uint16_t> hWk, hWv, hConv;   // bf16 / bf16 / f16 bits
static std::vector<float> fWk, fWv, fConv;      // decoded
static std::vector<float> gk, gq, gc;
static std::vector<float> emb_all, R_all, emb_alt, R_alt;
static uint16_t *dWk, *dWv, *dConv;
static float *dgk, *dgq, *dgc;

template <class V> static void* up(const V& v) {
    void* p; CK(cudaMalloc(&p, v.size() * sizeof(typename V::value_type)));
    CK(cudaMemcpy(p, v.data(), v.size() * sizeof(typename V::value_type), cudaMemcpyHostToDevice));
    return p;
}

// ---------------------------------------------------------------- reference (mainline build_ple, in double)

struct RowRef { std::vector<double> value, nrm; double gate[HCN]; };
static std::map<std::pair<int, int>, RowRef> cache;   // (which input set, position)

static void ref_row(const float* emb, const float* R, RowRef& o) {
    std::vector<double> key(W), val(D);
    for (int r = 0; r < W; ++r) { double a = 0; const float* w = &fWk[(size_t) r * D]; for (int i = 0; i < D; ++i) a += (double) w[i] * emb[i]; key[r] = a; }
    for (int r = 0; r < D; ++r) { double a = 0; const float* w = &fWv[(size_t) r * D]; for (int i = 0; i < D; ++i) a += (double) w[i] * emb[i]; val[r] = a; }
    o.value = val; o.nrm.assign(W, 0.0);
    for (int s = 0; s < HCN; ++s) {
        double skk = 0, srr = 0;
        for (int d = 0; d < D; ++d) { skk += key[s * D + d] * key[s * D + d]; srr += (double) R[s * D + d] * R[s * D + d]; }
        const double rk = 1.0 / std::sqrt(skk / D + EPS), rq = 1.0 / std::sqrt(srr / D + EPS);
        double dot = 0;
        for (int d = 0; d < D; ++d) dot += (key[s * D + d] * rk * gk[s * D + d]) * ((double) R[s * D + d] * rq * gq[s * D + d]);
        const double sc = dot / std::sqrt((double) D);
        const double mag = std::sqrt(std::max(std::fabs(sc), 1e-6));
        const double sg = sc > 0 ? 1.0 : (sc < 0 ? -1.0 : 0.0);
        const double g = 1.0 / (1.0 + std::exp(-sg * mag));
        o.gate[s] = g;
        double sgg = 0;
        for (int d = 0; d < D; ++d) { const double t = val[d] * g; sgg += t * t; }
        const double rg = 1.0 / std::sqrt(sgg / D + EPS);
        for (int d = 0; d < D; ++d) o.nrm[s * D + d] = val[d] * g * rg * gc[s * D + d];
    }
}

static void ensure(int set, const std::set<int>& pos, const std::vector<float>& E, const std::vector<float>& Rr) {
    std::vector<int> need;
    for (int p : pos) if (p >= 0 && !cache.count({set, p})) need.push_back(p);
    std::vector<RowRef> out(need.size());
    std::atomic<int> next{0};
    std::vector<std::thread> th;
    const unsigned nt = std::max(1u, std::thread::hardware_concurrency());
    for (unsigned t = 0; t < nt; ++t) th.emplace_back([&] {
        for (int i; (i = next++) < (int) need.size();) ref_row(&E[(size_t) need[i] * D], &Rr[(size_t) need[i] * W], out[i]);
    });
    for (auto& t : th) t.join();
    for (size_t i = 0; i < need.size(); ++i) cache[{set, need[i]}] = std::move(out[i]);
}

// reference delta (R' - R) of position p for channel c, given the input set
static double ref_delta(int set, int p, int c) {
    const RowRef& me = cache.at({set, p});
    double conv = 0;
    for (int k = 0; k < K; ++k) {
        const int q = p - (K - 1 - k) * DIL;
        if (q < 0) continue;
        conv += (double) fConv[(size_t) c * K + k] * cache.at({set, q}).nrm[c];   // set is the same for history
    }
    const double gated = me.value[c % D] * me.gate[c / D];
    return gated + conv / (1.0 + std::exp(-conv));
}

// ---------------------------------------------------------------- device runner

struct Dev {
    float *emb, *R, *key, *value, *gate, *ring;
    PleWeights w;
};
static Dev dev;

// One call of n rows from position pos0 with inputs taken from E / Rr at `src0` (rows src0..src0+n-1); result R' on the host
static void run_call(float* ring, int64_t pos0, int n, const std::vector<float>& E, const std::vector<float>& Rr, int src0,
                     std::vector<float>& out) {
    CK(cudaMemcpy(dev.emb, &E[(size_t) src0 * D], (size_t) n * D * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dev.R, &Rr[(size_t) src0 * W], (size_t) n * W * 4, cudaMemcpyHostToDevice));
    PleScratch sc{dev.key, dev.value, dev.gate};
    ple_block(dev.w, sc, dev.emb, dev.R, ring, pos0, nullptr, n, EPS, nullptr);
    CK(cudaDeviceSynchronize());
    out.resize((size_t) n * W);
    CK(cudaMemcpy(out.data(), dev.R, (size_t) n * W * 4, cudaMemcpyDeviceToHost));
}

static std::vector<int> sample_rows(int n) {
    std::vector<int> r;
    if (n <= 8) { for (int i = 0; i < n; ++i) r.push_back(i); return r; }
    std::set<int> s{0, 1, 2, n - 1, n - 2, n / 2};
    for (int i = 0; i < 18; ++i) s.insert((int) ((long long) i * (n - 1) / 17));
    return std::vector<int>(s.begin(), s.end());
}

// compare rows (absolute position = pos0 + i, inputs set `set` at src0 + i) of `out`; returns the relative error
static double check(const char* label, int set, int64_t pos0, int src0, int n, const std::vector<float>& out,
                    const std::vector<float>& E, const std::vector<float>& Rr) {
    const auto rows = sample_rows(n);
    std::set<int> need;
    // the reference's history is addressed by position; inputs of position p are row (src0 + p - pos0)
    for (int i : rows) for (int k = 0; k < K; ++k) {
        const int p = (int) pos0 + i - (K - 1 - k) * DIL;
        need.insert(p);
    }
    // ensure() indexes the input arrays by position, so positions map to rows through the identity: callers of check
    // use set arrays where row index == position (src0 == pos0) except the "alt" set, which is built the same way
    ensure(set, need, E, Rr);
    double maxerr = 0, maxref = 0;
    for (int i : rows) {
        const int p = (int) pos0 + i;
        for (int c = 0; c < W; ++c) {
            const double dr = ref_delta(set, p, c);
            const double dg = (double) out[(size_t) i * W + c] - (double) Rr[(size_t) (src0 + i) * W + c];
            maxerr = std::max(maxerr, std::fabs(dg - dr));
            maxref = std::max(maxref, std::fabs(dr));
        }
    }
    const double rel = maxerr / maxref;
    std::printf("  %-46s rows checked %3zu  max|delta ref| %.3f  rel err %.2e  %s\n", label, rows.size(), maxref, rel,
                rel < 1e-3 ? "ok" : "FAIL");
    return rel;
}

static double maxrel_between(const std::vector<float>& a, const std::vector<float>& b) {
    double e = 0, m = 0;
    for (size_t i = 0; i < a.size(); ++i) { e = std::max(e, (double) std::fabs(a[i] - b[i])); m = std::max(m, (double) std::fabs(a[i])); }
    return e / m;
}

int main() {
    int fails = 0;
    fWk.resize((size_t) W * D); fWv.resize((size_t) D * D); hWk.resize(fWk.size()); hWv.resize(fWv.size());
    for (size_t i = 0; i < fWk.size(); ++i) { hWk[i] = f2bf(urand(-0.06f, 0.06f)); fWk[i] = bf2f(hWk[i]); }
    for (size_t i = 0; i < fWv.size(); ++i) { hWv[i] = f2bf(urand(-0.06f, 0.06f)); fWv[i] = bf2f(hWv[i]); }
    hConv.resize((size_t) W * K); fConv.resize(hConv.size());
    for (size_t i = 0; i < hConv.size(); ++i) { __half h = __float2half(urand(-0.8f, 0.8f)); hConv[i] = *(uint16_t*) &h; fConv[i] = __half2float(h); }
    gk.resize(W); gq.resize(W); gc.resize(W);
    for (int i = 0; i < W; ++i) { gk[i] = urand(0.5f, 1.5f); gq[i] = urand(0.5f, 1.5f); gc[i] = urand(0.5f, 1.5f); }
    emb_all.resize((size_t) T * D); emb_alt.resize((size_t) T * D); R_all.resize((size_t) T * W); R_alt.resize((size_t) T * W);
    for (auto& v : emb_all) v = urand(-1.f, 1.f);
    for (auto& v : emb_alt) v = urand(-1.f, 1.f);
    for (auto& v : R_all) v = urand(-3.f, 3.f);
    for (auto& v : R_alt) v = urand(-3.f, 3.f);

    dWk = (uint16_t*) up(hWk); dWv = (uint16_t*) up(hWv); dConv = (uint16_t*) up(hConv);
    dgk = (float*) up(gk); dgq = (float*) up(gq); dgc = (float*) up(gc);
    const int MAXN = 4096;
    CK(cudaMalloc(&dev.emb, (size_t) MAXN * D * 4)); CK(cudaMalloc(&dev.R, (size_t) MAXN * W * 4));
    CK(cudaMalloc(&dev.key, (size_t) MAXN * W * 4)); CK(cudaMalloc(&dev.value, (size_t) MAXN * D * 4));
    CK(cudaMalloc(&dev.gate, (size_t) MAXN * HCN * 4));
    float *ring, *ring2;
    CK(cudaMalloc(&ring, ple_history_bytes())); CK(cudaMalloc(&ring2, ple_history_bytes()));
    dev.w = PleWeights{dWk, dWv, dgk, dgq, dgc, dConv};
    std::printf("ring %zu bytes, snapshot %zu bytes\n", ple_history_bytes(), ple_snapshot_bytes());

    // poison the ring with garbage: positions < 0 must still read as zero
    { std::vector<float> junk((size_t) ple_history_bytes() / 4, 123.0f); CK(cudaMemcpy(ring, junk.data(), ple_history_bytes(), cudaMemcpyHostToDevice)); }

    std::printf("[1] one call of n rows from position 0 (set 0)\n");
    std::vector<float> out;
    for (int n : {1, 3, 8, 512, 4096}) {
        run_call(ring, 0, n, emb_all, R_all, 0, out);
        char lab[64]; std::snprintf(lab, sizeof lab, "n = %d", n);
        fails += check(lab, 0, 0, 0, n, out, emb_all, R_all) >= 1e-3;
    }

    std::printf("[2] a prompt of 7 + 300 + 1 against one call of 308\n");
    std::vector<float> a1, a2, a3, whole, split;
    run_call(ring, 0, 308, emb_all, R_all, 0, whole);
    run_call(ring2, 0, 7, emb_all, R_all, 0, a1);
    run_call(ring2, 7, 300, emb_all, R_all, 7, a2);
    run_call(ring2, 307, 1, emb_all, R_all, 307, a3);
    split = a1; split.insert(split.end(), a2.begin(), a2.end()); split.insert(split.end(), a3.begin(), a3.end());
    fails += check("one call of 308", 0, 0, 0, 308, whole, emb_all, R_all) >= 1e-3;
    fails += check("calls 7 + 300 + 1", 0, 0, 0, 308, split, emb_all, R_all) >= 1e-3;
    { const double e = maxrel_between(whole, split); std::printf("  split vs whole: max abs diff / max %.2e (GEMV vs tiled products differ in float order)  %s\n", e, e < 1e-4 ? "ok" : "FAIL"); fails += e >= 1e-4; }

    std::printf("[3] rollback: a call of 8 at 120 whose last 3 rows are rejected, then decoding again from 125\n");
    run_call(ring, 0, 120, emb_all, R_all, 0, out);   // the prompt
    {
        // rows 120..127 of the speculative call: 120..124 are the straight run's inputs, 125..127 are other tokens
        std::vector<float> E8(emb_all.begin() + 120 * D, emb_all.begin() + 125 * D), R8(R_all.begin() + 120 * W, R_all.begin() + 125 * W);
        E8.insert(E8.end(), emb_alt.begin() + 125 * D, emb_alt.begin() + 128 * D);
        R8.insert(R8.end(), R_alt.begin() + 125 * W, R_alt.begin() + 128 * W);
        run_call(ring, 120, 8, E8, R8, 0, out);
        // rows 0..4 of out are positions 120..124: they depend only on the straight inputs
        std::vector<float> o5(out.begin(), out.begin() + 5 * (size_t) W);
        fails += check("speculative call, accepted rows 120..124", 0, 120, 120, 5, o5, emb_all, R_all) >= 1e-3;
    }
    {
        std::vector<float> d1, d2, d3;
        run_call(ring, 125, 1, emb_all, R_all, 125, d1);   // re-decode from the rolled-back position, 1 + 4 + 12 rows
        run_call(ring, 126, 4, emb_all, R_all, 126, d2);
        run_call(ring, 130, 12, emb_all, R_all, 130, d3);
        std::vector<float> all = d1; all.insert(all.end(), d2.begin(), d2.end()); all.insert(all.end(), d3.begin(), d3.end());
        fails += check("re-decoded 125..141 after the rollback of 3", 0, 125, 125, 17, all, emb_all, R_all) >= 1e-3;
    }
    std::printf("    rollback of 5 after a long call (300 rows, non fused store)\n");
    {
        run_call(ring, 0, 296, emb_all, R_all, 0, out);
        // the rejected tail: positions 296..300 with other inputs (a call of 5 rows)
        std::vector<float> Ew(emb_alt.begin() + 296 * D, emb_alt.begin() + 301 * D), Rw(R_alt.begin() + 296 * W, R_alt.begin() + 301 * W);
        run_call(ring, 296, 5, Ew, Rw, 0, out);
        std::vector<float> e;
        run_call(ring, 296, 40, emb_all, R_all, 296, e);
        fails += check("40 rows from 296 after a long call + rollback", 0, 296, 296, 40, e, emb_all, R_all) >= 1e-3;
    }

    std::printf("[4] snapshot at position 1000\n");
    {
        run_call(ring, 0, 1000, emb_all, R_all, 0, out);   // the whole prompt in one call (ring rows go through the store kernel)
        std::vector<float> snap(ple_snapshot_bytes() / 4);
        ple_history_save(ring, 1000, snap.data(), nullptr);
        std::vector<float> live;
        run_call(ring, 1000, 20, emb_all, R_all, 1000, live);
        // the second ring is full of junk; restore, then resume
        { std::vector<float> junk((size_t) ple_history_bytes() / 4, -77.0f); CK(cudaMemcpy(ring2, junk.data(), ple_history_bytes(), cudaMemcpyHostToDevice)); }
        ple_history_load(ring2, 1000, snap.data(), nullptr);
        std::vector<float> resumed;
        run_call(ring2, 1000, 20, emb_all, R_all, 1000, resumed);
        const bool same = std::memcmp(live.data(), resumed.data(), live.size() * 4) == 0;
        std::printf("  resumed vs live ring: %s\n", same ? "bit-identical ok" : "DIFFERENT FAIL");
        fails += !same;
        fails += check("resumed rows 1000..1019 vs reference", 0, 1000, 1000, 20, resumed, emb_all, R_all) >= 1e-3;
        // snapshot at a position below 9: zeros for the missing rows
        std::vector<float> s5(ple_snapshot_bytes() / 4, 1.f);
        run_call(ring, 0, 5, emb_all, R_all, 0, out);
        ple_history_save(ring, 5, s5.data(), nullptr);
        bool zeros = true;
        for (int i = 0; i < 4 * W; ++i) zeros &= s5[i] == 0.f;
        std::printf("  snapshot at position 5: first 4 rows zero: %s\n", zeros ? "ok" : "FAIL");
        fails += !zeros;
    }

    std::printf("[5] device-side position (pos_dev) equals the host argument\n");
    {
        run_call(ring, 0, 40, emb_all, R_all, 0, out);
        std::vector<float> h1, h2;
        run_call(ring, 40, 3, emb_all, R_all, 40, h1);
        int64_t* dp; CK(cudaMalloc(&dp, 8)); int64_t v = 40; CK(cudaMemcpy(dp, &v, 8, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dev.emb, &emb_all[40 * D], 3 * D * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dev.R, &R_all[40 * W], 3 * W * 4, cudaMemcpyHostToDevice));
        PleScratch sc{dev.key, dev.value, dev.gate};
        ple_block(dev.w, sc, dev.emb, dev.R, ring, 0, dp, 3, EPS, nullptr);
        CK(cudaDeviceSynchronize());
        h2.resize(3 * (size_t) W); CK(cudaMemcpy(h2.data(), dev.R, h2.size() * 4, cudaMemcpyDeviceToHost));
        const bool same = std::memcmp(h1.data(), h2.data(), h1.size() * 4) == 0;
        std::printf("  %s\n", same ? "bit-identical ok" : "DIFFERENT FAIL");
        fails += !same;
    }

    std::printf("[6] timings (RTX, 30 iterations, ms; GB/s = bytes moved / time)\n");
    {
        cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
        for (int n : {1, 512}) {
            CK(cudaMemcpy(dev.emb, emb_all.data(), (size_t) n * D * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dev.R, R_all.data(), (size_t) n * W * 4, cudaMemcpyHostToDevice));
            auto timeit = [&](const char* name, double bytes, auto&& fn) {
                for (int i = 0; i < 3; ++i) fn();
                CK(cudaDeviceSynchronize());
                CK(cudaEventRecord(e0));
                for (int i = 0; i < 30; ++i) fn();
                CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
                float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); ms /= 30;
                std::printf("  n=%-4d %-18s %8.4f ms  %7.1f MB  %7.1f GB/s\n", n, name, ms, bytes / 1e6, bytes / (ms * 1e-3) / 1e9);
            };
            const double xb = (double) n * D * 4;
            timeit("proj key (BF16)", (double) W * D * 2 + xb + (double) n * W * 4, [&] { ple_proj_bf16(dWk, dev.emb, dev.key, n, W, nullptr); });
            timeit("proj value (BF16)", (double) D * D * 2 + xb + (double) n * D * 4, [&] { ple_proj_bf16(dWv, dev.emb, dev.value, n, D, nullptr); });
            timeit("gate_norm", (double) n * W * 4 * 3 + (double) n * D * 4 + 3.0 * W * 4, [&] { ple_gate_norm(dev.R, dev.value, dev.key, dgk, dgq, dgc, dev.gate, n, EPS, nullptr); });
            timeit("conv_update", (double) n * W * 4 * 3 + (double) n * D * 4 + (double) W * K * 2 + 9.0 * W * 4, [&] { ple_conv_update(dev.R, dev.value, dev.gate, dev.key, ring, dConv, 1000, nullptr, n, nullptr); });
            timeit("whole block", (double) W * D * 2 + (double) D * D * 2 + (double) n * (W * 4 * 6 + D * 4 * 3), [&] { ple_block(dev.w, PleScratch{dev.key, dev.value, dev.gate}, dev.emb, dev.R, ring, 1000, nullptr, n, EPS, nullptr); });
        }
    }

    std::printf(fails ? "FAILED (%d)\n" : "all ple block checks passed\n", fails);
    return fails ? 1 : 0;
}

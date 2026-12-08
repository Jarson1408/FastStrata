// src/poly/hc_test.cu - checks the Qwen4 hyper-connection kernels (kernels_hc.cu) against float-free reference loops
// written from llama.cpp mainline's build_hc_mix / build_hc_combine, at the real shapes, and times them.
//
// The Q8_0 products are NOT the engine's (Engine::lin quantizes x to Q8_1 and needs an Engine): the test has its own
// GEMV on random Q8_0 blocks with a float x, the reference does the same sum in double.  So the chain
// init -> norm -> down_inject -> silu -> up -> mix -> post(+norm) -> ... -> head is checked end to end.
// Rows: n in {1, 3, 8, 512, 4096}; from 512 the reference covers 24 rows spread over the call (rows are independent).
#include "strata/poly/kernels_hc.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <thread>
#include <vector>

using namespace strata::poly;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); std::exit(2); } } while (0)

struct Blk { __half d; int8_t qs[32]; };   // ggml block_q8_0, 34 bytes
static_assert(sizeof(Blk) == 34, "block_q8_0");

constexpr int D = 2048, HCN = 4, W = 8192, LR = 256;
constexpr float EPS = 1e-6f;

struct Q8 { int n_out = 0, n_in = 0; std::vector<Blk> h; Blk* d = nullptr; };
struct Sub { std::vector<float> gamma; float* d_gamma = nullptr; Q8 down, up; };   // down: 260 (or 256 head) x 8192

static std::mt19937 rng(1234);
static float urand(float a, float b) { return std::uniform_real_distribution<float>(a, b)(rng); }

static Q8 make_q8(int n_out, int n_in, float scale) {
    Q8 q; q.n_out = n_out; q.n_in = n_in;
    q.h.resize((size_t) n_out * (n_in / 32));
    for (auto& b : q.h) {
        b.d = __float2half(scale * urand(0.5f, 1.5f));
        for (int i = 0; i < 32; ++i) b.qs[i] = (int8_t) (int(rng() % 255) - 127);
    }
    CK(cudaMalloc(&q.d, q.h.size() * sizeof(Blk)));
    CK(cudaMemcpy(q.d, q.h.data(), q.h.size() * sizeof(Blk), cudaMemcpyHostToDevice));
    return q;
}
static Sub make_sub(int down_rows) {
    Sub s; s.gamma.resize(W);
    for (auto& g : s.gamma) g = urand(0.5f, 1.5f);
    CK(cudaMalloc(&s.d_gamma, W * 4));
    CK(cudaMemcpy(s.d_gamma, s.gamma.data(), W * 4, cudaMemcpyHostToDevice));
    s.down = make_q8(down_rows, W, 0.0005f);
    s.up = make_q8(W, LR, 0.001f);
    return s;
}

// test-only Q8_0 GEMV, float x: y[t][o] = sum_i w[o][i] * x[t][i]
__global__ void gemv_q8(const Blk* w, const float* x, float* y, int n_in, int n_out) {
    const int o = blockIdx.x, t = blockIdx.y, l = threadIdx.x;
    const int nb = n_in / 32;
    float acc = 0.f;
    for (int b = l; b < nb; b += 32) {
        const Blk& k = w[(size_t) o * nb + b];
        const float* xx = x + (size_t) t * n_in + b * 32;
        float s = 0.f;
        for (int i = 0; i < 32; ++i) s += (float) k.qs[i] * xx[i];
        acc += __half2float(k.d) * s;
    }
    for (int m = 16; m > 0; m >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, m);
    if (l == 0) y[(size_t) t * n_out + o] = acc;
}
static void run_gemv(const Q8& q, const float* x, float* y, int rows) {
    gemv_q8<<<dim3(q.n_out, rows), 32>>>(q.d, x, y, q.n_in, q.n_out);
    CK(cudaGetLastError());
}

// ---- double reference of one token, straight from mainline -------------------------------------------------------
static double sg(double x) { return 1.0 / (1.0 + std::exp(-x)); }
static double sl(double x) { return x / (1.0 + std::exp(-x)); }
static double dot_q8(const Q8& q, int o, const std::vector<double>& x) {
    const int nb = q.n_in / 32; double acc = 0;
    for (int b = 0; b < nb; ++b) {
        const Blk& k = q.h[(size_t) o * nb + b]; double s = 0;
        for (int i = 0; i < 32; ++i) s += (double) k.qs[i] * x[b * 32 + i];
        acc += (double) __half2float(k.d) * s;
    }
    return acc;
}
// R[4][2048] -> m[2048], inj[4] (inj null for the head)
static void ref_mix(const Sub& w, const std::vector<double>& R, std::vector<double>& m, double* inj) {
    std::vector<double> xn(W);
    for (int s = 0; s < HCN; ++s) {
        double ss = 0;
        for (int d = 0; d < D; ++d) ss += R[s * D + d] * R[s * D + d];
        const double sc = 1.0 / std::sqrt(ss / D + (double) EPS);
        for (int d = 0; d < D; ++d) xn[s * D + d] = R[s * D + d] * sc * w.gamma[s * D + d];
    }
    std::vector<double> lo(LR), gate(W);
    for (int j = 0; j < LR; ++j) lo[j] = sl(dot_q8(w.down, j, xn) / HCN);
    if (inj) for (int s = 0; s < HCN; ++s) inj[s] = dot_q8(w.down, LR + s, xn) / HCN;
    for (int o = 0; o < W; ++o) gate[o] = dot_q8(w.up, o, lo);
    m.assign(D, 0.0);
    for (int d = 0; d < D; ++d) {
        for (int s = 0; s < HCN; ++s) m[d] += xn[s * D + d] * sg(gate[s * D + d]);
        m[d] /= HCN;
    }
}
static void ref_post(std::vector<double>& R, const std::vector<double>& o, const double* inj) {
    for (int s = 0; s < HCN; ++s) {
        const double w = 2.0 * sg(inj[s]);
        for (int d = 0; d < D; ++d) R[s * D + d] += o[d] * w;
    }
}

// relative to the largest magnitude of the reference
static double rel(const std::vector<float>& a, const std::vector<double>& b) {
    double mx = 0, e = 0;
    for (double v : b) mx = std::max(mx, std::fabs(v));
    for (size_t i = 0; i < a.size(); ++i) e = std::max(e, std::fabs((double) a[i] - b[i]));
    return e / std::max(mx, 1e-30);
}


int main() {
    Sub attn = make_sub(LR + HCN), ffn = make_sub(LR + HCN), head = make_sub(LR);
    const int ns[] = {1, 3, 8, 512, 4096};
    bool ok = true;
    const int nmax = 4096;
    float *emb, *R, *R2, *xn, *t, *lo, *inj, *gate, *m, *o, *o2, *y, *inj2, *R3;
    CK(cudaMalloc(&emb, (size_t) nmax * D * 4));  CK(cudaMalloc(&R, (size_t) nmax * W * 4));
    CK(cudaMalloc(&R2, (size_t) nmax * W * 4));   CK(cudaMalloc(&R3, (size_t) nmax * W * 4));
    CK(cudaMalloc(&xn, (size_t) nmax * W * 4));   CK(cudaMalloc(&t, (size_t) nmax * 260 * 4));
    CK(cudaMalloc(&lo, (size_t) nmax * LR * 4));  CK(cudaMalloc(&inj, (size_t) nmax * 4 * 4));
    CK(cudaMalloc(&inj2, (size_t) nmax * 4 * 4)); CK(cudaMalloc(&gate, (size_t) nmax * W * 4));
    CK(cudaMalloc(&m, (size_t) nmax * D * 4));    CK(cudaMalloc(&o, (size_t) nmax * D * 4));
    CK(cudaMalloc(&o2, (size_t) nmax * D * 4));   CK(cudaMalloc(&y, (size_t) nmax * D * 4));

    for (int n : ns) {
        std::vector<float> h_emb((size_t) n * D), h_o((size_t) n * D), h_o2((size_t) n * D);
        for (auto& v : h_emb) v = urand(-2.f, 2.f);
        for (auto& v : h_o) v = urand(-1.f, 1.f);
        for (auto& v : h_o2) v = urand(-1.f, 1.f);
        CK(cudaMemcpy(emb, h_emb.data(), h_emb.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(o, h_o.data(), h_o.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(o2, h_o2.data(), h_o2.size() * 4, cudaMemcpyHostToDevice));

        // GPU chain A: separate kernels everywhere.  m_a: attention input, m_f: ffn input, y: head
        hc4_init(emb, R, n, nullptr);
        hc4_norm(R, attn.d_gamma, xn, n, EPS, nullptr);
        run_gemv(attn.down, xn, t, n);
        hc4_silu(t, 260, lo, inj, n, nullptr);
        run_gemv(attn.up, lo, gate, n);
        hc4_mix(xn, gate, m, n, nullptr);
        std::vector<float> g_ma((size_t) n * D);
        CK(cudaMemcpy(g_ma.data(), m, g_ma.size() * 4, cudaMemcpyDeviceToHost));
        hc4_post(R, o, nullptr, inj, n, nullptr);                // sublayer output o
        CK(cudaMemcpy(R3, R, (size_t) n * W * 4, cudaMemcpyDeviceToDevice));   // for the fused variant below
        hc4_norm(R, ffn.d_gamma, xn, n, EPS, nullptr);
        run_gemv(ffn.down, xn, t, n);
        hc4_silu(t, 260, lo, inj2, n, nullptr);
        run_gemv(ffn.up, lo, gate, n);
        hc4_mix(xn, gate, m, n, nullptr);
        std::vector<float> g_mf((size_t) n * D);
        CK(cudaMemcpy(g_mf.data(), m, g_mf.size() * 4, cudaMemcpyDeviceToHost));
        hc4_post(R, o, o2, inj2, n, nullptr);                    // o + o2 (two-summand form)
        hc4_norm(R, head.d_gamma, xn, n, EPS, nullptr);
        run_gemv(head.down, xn, t, n);
        hc4_silu(t, 256, lo, nullptr, n, nullptr);
        run_gemv(head.up, lo, gate, n);
        hc4_mix(xn, gate, y, n, nullptr);
        std::vector<float> g_y((size_t) n * D), g_R((size_t) n * W);
        CK(cudaMemcpy(g_y.data(), y, g_y.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(g_R.data(), R, g_R.size() * 4, cudaMemcpyDeviceToHost));

        // GPU chain B: hc4_post_norm replaces hc4_post + the ffn hc4_norm (R3 is chain A's R after the attention post)
        // R3 holds the post-attention R already; redo from the init to exercise post_norm on the attention post
        hc4_init(emb, R2, n, nullptr);
        hc4_norm(R2, attn.d_gamma, xn, n, EPS, nullptr);
        run_gemv(attn.down, xn, t, n);
        hc4_silu(t, 260, lo, inj, n, nullptr);
        hc4_post_norm(R2, o, nullptr, inj, ffn.d_gamma, xn, n, EPS, nullptr);
        std::vector<float> f_R((size_t) n * W), f_xn((size_t) n * W), a_R((size_t) n * W), a_xn((size_t) n * W);
        CK(cudaMemcpy(f_R.data(), R2, f_R.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(f_xn.data(), xn, f_xn.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(a_R.data(), R3, a_R.size() * 4, cudaMemcpyDeviceToHost));
        hc4_norm(R3, ffn.d_gamma, xn, n, EPS, nullptr);
        CK(cudaMemcpy(a_xn.data(), xn, a_xn.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaDeviceSynchronize());
        size_t fused_diff = 0;
        for (size_t i = 0; i < f_R.size(); ++i) fused_diff += (f_R[i] != a_R[i]) + (f_xn[i] != a_xn[i]);

        // stream mean
        hc4_stream_mean(R, m, n, nullptr);
        std::vector<float> g_mean((size_t) n * D);
        CK(cudaMemcpy(g_mean.data(), m, g_mean.size() * 4, cudaMemcpyDeviceToHost));

        // reference rows
        std::vector<int> rows;
        if (n <= 8) for (int i = 0; i < n; ++i) rows.push_back(i);
        else for (int i = 0; i < 24; ++i) rows.push_back((int) ((long) i * (n - 1) / 23));
        std::vector<double> e_ma(rows.size()), e_mf(rows.size()), e_y(rows.size()), e_R(rows.size()), e_mean(rows.size());
        std::vector<std::thread> th;
        for (size_t ri = 0; ri < rows.size(); ++ri) th.emplace_back([&, ri] {
            const int r = rows[ri];
            std::vector<double> Rr(W), mm, oo(D), o22(D);
            for (int s = 0; s < HCN; ++s) for (int d = 0; d < D; ++d) Rr[s * D + d] = h_emb[(size_t) r * D + d];
            double ia[4], ifn[4];
            ref_mix(attn, Rr, mm, ia);
            e_ma[ri] = rel(std::vector<float>(g_ma.begin() + (size_t) r * D, g_ma.begin() + (size_t) (r + 1) * D), mm);
            for (int d = 0; d < D; ++d) oo[d] = h_o[(size_t) r * D + d];
            ref_post(Rr, oo, ia);
            ref_mix(ffn, Rr, mm, ifn);
            e_mf[ri] = rel(std::vector<float>(g_mf.begin() + (size_t) r * D, g_mf.begin() + (size_t) (r + 1) * D), mm);
            for (int d = 0; d < D; ++d) o22[d] = (double) h_o[(size_t) r * D + d] + (double) h_o2[(size_t) r * D + d];
            ref_post(Rr, o22, ifn);
            e_R[ri] = rel(std::vector<float>(g_R.begin() + (size_t) r * W, g_R.begin() + (size_t) (r + 1) * W), Rr);
            std::vector<double> yy;
            ref_mix(head, Rr, yy, nullptr);
            e_y[ri] = rel(std::vector<float>(g_y.begin() + (size_t) r * D, g_y.begin() + (size_t) (r + 1) * D), yy);
            std::vector<double> mean(D, 0.0);
            for (int d = 0; d < D; ++d) { for (int s = 0; s < HCN; ++s) mean[d] += Rr[s * D + d]; mean[d] /= HCN; }
            e_mean[ri] = rel(std::vector<float>(g_mean.begin() + (size_t) r * D, g_mean.begin() + (size_t) (r + 1) * D), mean);
            // ref thread-count throttle is the caller's problem: 24 threads at most
        });
        for (auto& x : th) x.join();
        auto mx = [](const std::vector<double>& v) { return *std::max_element(v.begin(), v.end()); };
        const double a = mx(e_ma), f = mx(e_mf), rr = mx(e_R), yy = mx(e_y), mn = mx(e_mean);
        const bool pass = a < 1e-4 && f < 1e-4 && rr < 1e-4 && yy < 1e-4 && mn < 1e-4 && fused_diff == 0;
        ok = ok && pass;
        std::printf("n=%-5d rows checked %-3zu rel.err  m_attn %.2e  m_ffn %.2e  R %.2e  head y %.2e  mean %.2e  "
                    "post_norm vs post+norm: %zu differing values  %s\n",
                    n, rows.size(), a, f, rr, yy, mn, fused_diff, pass ? "PASS" : "FAIL");
    }

    // ---- timings -------------------------------------------------------------------------------------------------
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    auto bench = [&](const char* name, double mb, int n, auto fn) {
        for (int i = 0; i < 5; ++i) fn();
        CK(cudaEventRecord(e0));
        const int it = 200;
        for (int i = 0; i < it; ++i) fn();
        CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
        float ms; CK(cudaEventElapsedTime(&ms, e0, e1));
        const double us = ms * 1000.0 / it;
        std::printf("  %-14s n=%-4d %8.2f us   %7.2f MB moved   %7.1f GB/s\n", name, n, us, mb, mb / 1e3 / (us * 1e-6) );
    };
    std::printf("timings (RTX 3060 Laptop, 336 GB/s peak, one launch each, back to back so launch latency is hidden):\n");
    for (int n : {1, 512}) {
        const double st = (double) n * W * 4 / 1e6;    // MB of one [n][4][2048] float buffer
        const double row = (double) n * D * 4 / 1e6;
        bench("hc4_init", st + row, n, [&] { hc4_init(emb, R, n, nullptr); });
        bench("hc4_norm", 2 * st, n, [&] { hc4_norm(R, attn.d_gamma, xn, n, EPS, nullptr); });
        bench("hc4_silu", (double) n * 260 * 4 / 1e6 * 1.1, n, [&] { hc4_silu(t, 260, lo, inj, n, nullptr); });
        bench("hc4_mix", 2 * st + row, n, [&] { hc4_mix(xn, gate, m, n, nullptr); });
        bench("hc4_post", 2 * st + row, n, [&] { hc4_post(R, o, nullptr, inj, n, nullptr); });
        bench("hc4_post_norm", 3 * st + row, n, [&] { hc4_post_norm(R, o, nullptr, inj, ffn.d_gamma, xn, n, EPS, nullptr); });
        bench("hc4_stream_mean", st + row, n, [&] { hc4_stream_mean(R, m, n, nullptr); });
    }
    std::printf(ok ? "ALL PASS\n" : "FAILED\n");
    return ok ? 0 : 1;
}

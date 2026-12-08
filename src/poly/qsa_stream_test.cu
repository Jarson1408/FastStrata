// src/poly/qsa_stream_test.cu - Qwen4's --kv-stream attention (qsa_attend_streamed) against the same attention over a
// whole cache on the card, bit for bit, in every cache format.
//
// A flat cache of `cells` positions is built with the engine's writers (store_f16 / store_q8 / store_q4 of random
// values), copied to pinned RAM (the host's whole cache) and, for each call, to a ring of the newest rows (row of cell c at
// c % ring_rows) as the engine does.  The indexer's pool and selection (qsa_idx_store / qsa_idx_query / qsa_select) are
// computed once over the flat pool; then the call's attention is run twice, over the flat cache with qsa_attend() and
// through the ring, the host's cache and staging with qsa_attend_streamed(), and the two outputs are compared byte for
// byte.  Calls: one token, windows of 3 to 16, 17 to 512 tokens (the blocks counted first, and staging too short for
// them in the last one: parts of 16 tokens), a call whose first tokens are dense (past 2,051 cells only at its end) and
// whose first cells are out of the window.  Then the time of one layer's call with and without the stream.
//
//   poly_qsa_stream_test [--quick]
// Exit 0: every comparison was bit for bit; 1: one was not.
#include "strata/poly/kernels.hpp"
#include "strata/poly/kernels_qsa.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

using namespace strata::poly;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); std::exit(2); } } while (0)

constexpr int D = 128, KVW = 512, QW = 4096, IQW = 512;
constexpr float EPS = 1e-6f, BASE = 1e7f, SCALE = 1.0f / 16.0f;
constexpr int NROT = 64;

static std::mt19937 rng(20261204);
static float nrand() { return std::normal_distribution<float>(0.f, 1.f)(rng); }
static bool g_ok = true;

static void store_rows(QsaKv kv, bool keys, const float* x, void* cache, int64_t pos, int rows) {
    const bool q8 = kv == QsaKv::Q8 || (kv == QsaKv::Q4V && keys);
    if (kv == QsaKv::F16) store_f16(x, (uint16_t*) cache, KVW, pos, rows, nullptr);
    else if (q8) store_q8(x, (uint8_t*) cache, KVW, pos, nullptr, rows, nullptr);
    else store_q4(x, (uint8_t*) cache, KVW, pos, nullptr, rows, nullptr);
}

static float time_ms(const std::function<void()>& f) {
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    f();
    CK(cudaDeviceSynchronize());
    float best = 1e30f;
    for (int s = 0; s < 8; ++s) {
        CK(cudaEventRecord(a));
        for (int i = 0; i < 10; ++i) f();
        CK(cudaEventRecord(b));
        CK(cudaEventSynchronize(b));
        float ms = 0;
        CK(cudaEventElapsedTime(&ms, a, b));
        best = std::min(best, ms / 10);
    }
    CK(cudaEventDestroy(a));
    CK(cudaEventDestroy(b));
    return best;
}

struct Case { int64_t pos; int n; const char* what; };

static void run_format(QsaKv kv, const char* name, int cells, int window, const std::vector<Case>& cases, bool timing) {
    const int ring_rows = window + 64;
    const size_t krow = qsa_kv_row_bytes(kv, true), vrow = qsa_kv_row_bytes(kv, false);
    std::printf("format %s, %d cells, window %d (ring %d rows)\n", name, cells, window, ring_rows);

    // the flat caches, the host's copy, the pool
    void *kc, *vc, *ring_k, *ring_v, *pool;
    CK(cudaMalloc(&kc, (size_t) cells * krow));
    CK(cudaMalloc(&vc, (size_t) cells * vrow));
    CK(cudaMalloc(&ring_k, (size_t) ring_rows * krow));
    CK(cudaMalloc(&ring_v, (size_t) ring_rows * vrow));
    CK(cudaMalloc(&pool, qsa_pool_bytes(cells + 8, false)));
    uint8_t *hk, *hv;
    CK(cudaMallocHost((void**) &hk, (size_t) cells * krow));
    CK(cudaMallocHost((void**) &hv, (size_t) cells * vrow));
    float *kn, *qn, *tmp, *kraw, *ringi;
    const int chunk = 4096;
    CK(cudaMalloc(&tmp, (size_t) chunk * KVW * 4));
    CK(cudaMalloc(&kraw, (size_t) chunk * D * 4));
    CK(cudaMalloc(&ringi, qsa_ring_bytes(16)));
    CK(cudaMemset(ringi, 0, qsa_ring_bytes(16)));
    CK(cudaMalloc(&kn, D * 4));
    CK(cudaMalloc(&qn, D * 4));
    std::vector<float> h((size_t) chunk * KVW), ones(D, 1.0f);
    CK(cudaMemcpy(kn, ones.data(), D * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(qn, ones.data(), D * 4, cudaMemcpyHostToDevice));
    for (int p = 0; p < cells; p += chunk) {
        const int n = std::min(chunk, cells - p);
        for (int pass = 0; pass < 3; ++pass) {
            const size_t count = (size_t) n * (pass == 0 ? D : KVW);
            for (size_t i = 0; i < count; ++i) h[i] = nrand();
            CK(cudaMemcpy(pass == 0 ? kraw : tmp, h.data(), count * 4, cudaMemcpyHostToDevice));
            if (pass) store_rows(kv, pass == 1, tmp, (uint8_t*) (pass == 1 ? kc : vc) + (size_t) p * (pass == 1 ? krow : vrow), 0, n);
        }
        qsa_idx_store(kraw, ringi, 16, pool, false, kn, EPS, BASE, NROT, p, n, nullptr);
    }
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(hk, kc, (size_t) cells * krow, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hv, vc, (size_t) cells * vrow, cudaMemcpyDeviceToHost));

    // buffers
    const int cap = kQsaStreamTokens * kQsaStreamBlocks;
    QsaStreamBuffers b;
    b.table_blocks = cells / 4 + 2;
    b.cap = cap;
    CK(cudaMalloc(&b.table, (size_t) b.table_blocks * 4));
    CK(cudaMalloc(&b.list, (size_t) cap * 4));
    CK(cudaMalloc(&b.count, 4));
    CK(cudaMallocHost((void**) &b.h_count, 4));
    CK(cudaMalloc(&b.skeys, (size_t) cap * 4 * krow));
    CK(cudaMalloc(&b.svals, (size_t) cap * 4 * vrow));
    const size_t score_floats = size_t(16) << 20;
    float* score;
    CK(cudaMalloc(&score, score_floats * 4));
    int max_n = 0;
    for (const Case& c : cases) max_n = std::max(max_n, c.n);
    float *qraw, *qidx, *q, *o1, *o2, *work;
    int32_t* sel;
    CK(cudaMalloc(&qraw, (size_t) max_n * IQW * 4));
    CK(cudaMalloc(&qidx, (size_t) max_n * IQW * 4));
    CK(cudaMalloc(&q, (size_t) max_n * QW * 4));
    CK(cudaMalloc(&o1, (size_t) max_n * QW * 4));
    CK(cudaMalloc(&o2, (size_t) max_n * QW * 4));
    CK(cudaMalloc(&sel, (size_t) max_n * kQsaTopBlocks * 4));
    size_t wf = 1;
    for (int t = 1; t <= 32; ++t) wf = std::max(wf, qsa_attend_work_floats(t));
    CK(cudaMalloc(&work, wf * 4));

    for (const Case& c : cases) {
        if (c.pos + c.n > cells) continue;
        std::vector<float> hq((size_t) c.n * std::max(IQW, QW));
        for (size_t i = 0; i < (size_t) c.n * IQW; ++i) hq[i] = nrand();
        CK(cudaMemcpy(qraw, hq.data(), (size_t) c.n * IQW * 4, cudaMemcpyHostToDevice));
        for (size_t i = 0; i < (size_t) c.n * QW; ++i) hq[i] = nrand();
        CK(cudaMemcpy(q, hq.data(), (size_t) c.n * QW * 4, cudaMemcpyHostToDevice));
        // the ring as the engine leaves it after writing the call: the rows of [pos + n - ring_rows, pos + n)
        const int64_t end = c.pos + c.n, from = std::max<int64_t>(0, end - ring_rows);
        CK(cudaMemset(ring_k, 0xAB, (size_t) ring_rows * krow));   // what is not there must not be read
        CK(cudaMemset(ring_v, 0xAB, (size_t) ring_rows * vrow));
        for (int64_t p = from; p < end;) {
            const int64_t slot = p % ring_rows, m = std::min<int64_t>(end - p, ring_rows - slot);
            CK(cudaMemcpy((uint8_t*) ring_k + slot * krow, hk + p * krow, m * krow, cudaMemcpyHostToDevice));
            CK(cudaMemcpy((uint8_t*) ring_v + slot * vrow, hv + p * vrow, m * vrow, cudaMemcpyHostToDevice));
            p += m;
        }
        qsa_idx_query(qraw, qn, qidx, EPS, BASE, NROT, c.pos, c.n, nullptr);
        const int stride = (int) ((c.pos + c.n) / 4);
        qsa_select(qidx, pool, false, score, std::max(stride, 1), score_floats, sel, c.pos, c.n, nullptr);
        CK(cudaMemset(o1, 0, (size_t) c.n * QW * 4));
        CK(cudaMemset(o2, 0, (size_t) c.n * QW * 4));
        qsa_attend(q, kc, vc, kv, sel, o1, work, SCALE, c.pos, c.n, nullptr);
        b.h_count[0] = -1;
        qsa_attend_streamed(q, ring_k, ring_v, hk, hv, kv, sel, o2, work, SCALE, c.pos, c.n, window, ring_rows, b, nullptr);
        CK(cudaDeviceSynchronize());
        std::vector<float> a((size_t) c.n * QW), s((size_t) c.n * QW);
        CK(cudaMemcpy(a.data(), o1, a.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(s.data(), o2, s.size() * 4, cudaMemcpyDeviceToHost));
        const bool same = std::memcmp(a.data(), s.data(), a.size() * 4) == 0;
        size_t nonzero = 0;
        for (float v : a) nonzero += v != 0.0f;
        std::printf("  %-52s pos %7lld n %4d: %s%s", c.what, (long long) c.pos, c.n, same ? "PASS" : "FAIL",
                    nonzero > a.size() / 2 ? "" : " (the output is mostly zero: bad case)");
        if (b.h_count[0] >= 0) std::printf("  [%d blocks needed, staging holds %d%s]", b.h_count[0], cap, b.h_count[0] > cap ? ": in parts" : "");
        std::printf("\n");
        if (!same || nonzero <= a.size() / 2) g_ok = false;
    }

    if (timing) {
        std::printf("  one layer's attention call (ms), with and without the stream (min of 8 x 10):\n");
        for (int64_t pos : {int64_t(cells / 2 - 1), int64_t(cells - 3)}) {
            for (int n : {1, 3}) {
                const int64_t end = pos + n, from = end - ring_rows;
                for (int64_t p = from; p < end;) {
                    const int64_t slot = p % ring_rows, m = std::min<int64_t>(end - p, ring_rows - slot);
                    CK(cudaMemcpy((uint8_t*) ring_k + slot * krow, hk + p * krow, m * krow, cudaMemcpyHostToDevice));
                    CK(cudaMemcpy((uint8_t*) ring_v + slot * vrow, hv + p * vrow, m * vrow, cudaMemcpyHostToDevice));
                    p += m;
                }
                std::vector<float> hq((size_t) n * IQW);
                for (auto& v : hq) v = nrand();
                CK(cudaMemcpy(qraw, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice));
                std::vector<float> hq2((size_t) n * QW);
                for (auto& v : hq2) v = nrand();
                CK(cudaMemcpy(q, hq2.data(), hq2.size() * 4, cudaMemcpyHostToDevice));
                qsa_idx_query(qraw, qn, qidx, EPS, BASE, NROT, pos, n, nullptr);
                qsa_select(qidx, pool, false, score, (int) ((pos + n) / 4), score_floats, sel, pos, n, nullptr);
                const float flat = time_ms([&] { qsa_attend(q, kc, vc, kv, sel, o1, work, SCALE, pos, n, nullptr); });
                const float str = time_ms([&] { qsa_attend_streamed(q, ring_k, ring_v, hk, hv, kv, sel, o2, work, SCALE, pos, n, window, ring_rows, b, nullptr); });
                std::printf("    pos %7lld n %d: whole cache on the card %.4f, streamed %.4f\n", (long long) pos, n, flat, str);
            }
        }
    }
    for (void* p : {kc, vc, ring_k, ring_v, pool, (void*) tmp, (void*) kraw, (void*) ringi, (void*) kn, (void*) qn, (void*) b.table, (void*) b.list,
                    (void*) b.count, b.skeys, b.svals, (void*) score, (void*) qraw, (void*) qidx, (void*) q, (void*) o1, (void*) o2, (void*) sel, (void*) work})
        CK(cudaFree(p));
    CK(cudaFreeHost(hk));
    CK(cudaFreeHost(hv));
    CK(cudaFreeHost(b.h_count));
}

int main(int argc, char** argv) {
    const bool quick = argc > 1 && std::string(argv[1]) == "--quick";
    const int cells = 140000;
    const std::vector<Case> cases = {
        {100000, 1, "one token"},
        {100001, 3, "a window of 3"},
        {100003, 8, "a window of 8 (completes a block)"},
        {100000, 16, "16 tokens: the most that need no wait"},
        {120000, 17, "17 tokens: the blocks counted first"},
        {130000, 40, "40 tokens"},
        {131000, 512, "a prompt batch of 512"},
        {5000, 1, "just past the window, dense tokens"},
        {4097, 1, "one past the window"},
        {3900, 512, "512 tokens across the window's start"},
        {1500, 3000, "3,000 tokens: the first are dense and out of the window"},
        {100000, 3000, "3,000 tokens, an elastic read's batch (parts)"},
        {2040, 20, "across 2,051 cells, inside the window"},
        {139990, 1, "the last cells"},
    };
    run_format(QsaKv::Q8, "q8 (--kv-q8)", cells, 4096, cases, !quick);
    if (!quick) {
        run_format(QsaKv::Q8, "q8 (--kv-q8)", cells, 32768, cases, false);
        run_format(QsaKv::F16, "fp16", cells, 8192, cases, false);
        run_format(QsaKv::Q4V, "q4 values, q8 keys (--kv-q4)", cells, 4096, cases, false);
        run_format(QsaKv::Q4, "q4 (--kv-q4 --kv-q4-keys q4)", cells, 4096, cases, false);
    }
    std::printf(g_ok ? "ALL PASS\n" : "FAILED\n");
    return g_ok ? 0 : 1;
}

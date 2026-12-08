// src/poly/qwen4_state_test.cpp - Qwen4's state through save_state / load_state / save_rows / load_rows and through a
// window's rollback, bit for bit (needs the model and a card, so it is run by hand):
//
//   poly_qwen4_state_test MODEL.gguf TEXT.ids [P] [PROFILE]
//
// TEXT.ids: at least P + 40 token ids, comma separated (P defaults to 3002; P past 2,051 cells makes the indexer's
// selection part of it, P % 4 == 2 makes a window's tokens complete a block).  The engine runs with expert swaps off,
// no CPU share and a window of 4, so the same tokens give the same bits.
//   A  read TEXT[0, P) (a read, in calls of the prompt batch), save the state and the rows, feed the next 24 tokens
//      one at a time: logits L1.
//   B  load_state(A's) and feed them again: L2 must equal L1 bit for bit (the ring, the PLE history, the last tokens
//      and the pooled keys of the blocks after P all come back).
//   C  after another sequence went through the engine (reset, a read of other tokens: the caches, the ring, the PLE
//      history and the token ids all hold the other one), load_rows and load_state: L3 must equal L1.
//   D  windows: a window of 4 whose first token is right and the others are wrong, kept at 1 (state and the pooled
//      block a wrong token completed are put back), then the real tokens: the logits must equal L1's; a window with
//      three right tokens kept at 3.
// Exit 0: every comparison was bit for bit; 1: one was not; 2: an error or a bad argument.
#include "engine.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using strata::poly::Engine;
using strata::poly::Options;

namespace {

int failures = 0;

std::vector<int32_t> read_ids(const char* path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error(std::string("cannot open ") + path);
    std::stringstream ss;
    ss << f.rdbuf();
    std::vector<int32_t> ids;
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) ids.push_back((int32_t) std::atoi(tok.c_str()));
    }
    return ids;
}

void feed(Engine& e, const int32_t* t, int n, std::vector<std::vector<float>>& out) {
    for (int i = 0; i < n; ++i) {
        e.eval(t + i, 1, true);
        out.emplace_back(e.logits(), e.logits() + e.n_vocab());
    }
}

void read_all(Engine& e, const int32_t* t, int n) {
    for (int at = 0; at < n;) {
        const int m = std::min(n - at, e.max_read());
        if (!e.read(t + at, m)) throw std::runtime_error("the read was given up");
        at += m;
    }
}

void compare(const char* what, const std::vector<std::vector<float>>& a, const std::vector<std::vector<float>>& b,
             size_t first = 0) {
    size_t same = 0, top1 = 0, n = std::min(a.size() - first, b.size());
    double worst = 0;
    for (size_t i = 0; i < n; ++i) {
        const auto& x = a[first + i];
        const auto& y = b[i];
        if (std::memcmp(x.data(), y.data(), x.size() * sizeof(float)) == 0) ++same;
        for (size_t k = 0; k < x.size(); ++k) worst = std::max(worst, (double) std::fabs(x[k] - y[k]));
        top1 += std::max_element(x.begin(), x.end()) - x.begin() == std::max_element(y.begin(), y.end()) - y.begin();
    }
    const bool ok = same == n;
    std::printf("%-58s %s: %zu of %zu steps bit for bit, same top-1 %zu, largest logit difference %.3g\n", what,
                ok ? "PASS" : "FAIL", same, n, top1, worst);
    if (!ok) ++failures;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s MODEL.gguf TEXT.ids [P] [PROFILE]\n", argv[0]);
        return 2;
    }
    try {
        const std::vector<int32_t> text = read_ids(argv[2]);
        const int P = argc > 3 ? std::atoi(argv[3]) : 3002;
        const int K = 24;
        if ((int) text.size() < P + K + 8) throw std::runtime_error("the text is too short");
        Options o;
        o.model = argv[1];
        if (argc > 4) o.profile = argv[4];
        o.max_context = 16384;
        o.prompt_batch = 512;
        o.threads = 8;
        o.kv_q8 = true;
        o.window = 4;
        o.draft = false;
        o.expert_swaps = 0;
        o.cpu_share = 0;
        o.vram_reserve_mib = 1024;
        // STRATA_TEST_KV_STREAM=N: --kv-stream N.  STRATA_TEST_NO_GPU_EXPERTS=1: every expert on the CPU, so two runs with
        // and without the stream place them alike.  STRATA_TEST_CONTEXT=N: --max-context.  STRATA_TEST_DUMP=FILE: the
        // logits of A's 24 steps as floats, for comparing two runs byte for byte.
        if (const char* v = std::getenv("STRATA_TEST_KV_STREAM")) o.kv_stream = std::atoi(v);
        if (const char* v = std::getenv("STRATA_TEST_NO_GPU_EXPERTS")) o.gpu_experts = std::atoi(v) == 0;
        if (const char* v = std::getenv("STRATA_TEST_CONTEXT")) o.max_context = std::atoi(v);
        auto e = Engine::open(o);

        std::vector<uint8_t> state(e->state_bytes()), rows((size_t) P * e->row_bytes());
        std::printf("state %zu B (recurrent part %zu), rows %zu B a position, P = %d\n", e->state_bytes(),
                    e->state_bytes() - e->state_bytes() % 1, e->row_bytes(), P);

        // A
        e->reset();
        read_all(*e, text.data(), P);
        e->save_state(state.data());
        e->save_rows(0, P, rows.data());
        std::vector<std::vector<float>> l1, l2, l3, l4;
        feed(*e, text.data() + P, K, l1);
        if (const char* path = std::getenv("STRATA_TEST_DUMP")) {
            std::ofstream f(path, std::ios::binary);
            for (const auto& l : l1) f.write((const char*) l.data(), (std::streamsize) (l.size() * sizeof(float)));
        }
        const int whole = (P + K) / 4 * 4;   // the positions whose pooled blocks are whole
        std::vector<uint8_t> rows_a((size_t) whole * e->row_bytes()), rows_c(rows_a.size());
        e->save_rows(0, whole, rows_a.data());

        // A again, the floor: the same read from the start gives the same logits
        e->reset();
        read_all(*e, text.data(), P);
        feed(*e, text.data() + P, K, l4);
        compare("A  the same read twice", l1, l4);

        // B
        e->load_state(state.data(), P);
        feed(*e, text.data() + P, K, l2);
        compare("B  load_state, the rows still in the caches", l1, l2);

        // C: another sequence in the engine, then the rows and the state come back
        e->reset();
        std::vector<int32_t> other(text.rbegin(), text.rbegin() + (P + K + 8));   // as long as the first: every slot is overwritten
        read_all(*e, other.data(), (int) other.size());
        e->load_rows(rows.data(), 0, P, 0, P);
        e->load_state(state.data(), P);
        feed(*e, text.data() + P, K, l3);
        compare("C  another sequence between, load_rows + load_state", l1, l3);
        e->save_rows(0, whole, rows_c.data());
        const bool same_rows = rows_a == rows_c;
        std::printf("%-58s %s: the keys', values' and pooled keys' rows of %d positions after the feed\n",
                    "C  and the rows (the indexer's pool among them)", same_rows ? "PASS" : "FAIL", whole);
        if (!same_rows) ++failures;

        // D: windows.  Wrong tokens after the first.
        const int32_t* t = text.data() + P;
        std::vector<std::vector<float>> l5, l6;
        e->load_state(state.data(), P);
        int32_t w[4] = {t[0], (int32_t) ((t[1] + 1000) % e->n_vocab()), (int32_t) ((t[2] + 2000) % e->n_vocab()),
                        (int32_t) ((t[3] + 3000) % e->n_vocab())};
        e->window(w, 4);
        l5.emplace_back(e->logits_of(0), e->logits_of(0) + e->n_vocab());
        e->keep(1);
        feed(*e, t + 1, K - 1, l5);
        compare("D1 window of 4, one right, kept 1, then the real tokens", l1, l5);

        e->load_state(state.data(), P);
        w[1] = t[1];
        w[2] = t[2];
        e->window(w, 4);
        for (int i = 0; i < 3; ++i) l6.emplace_back(e->logits_of(i), e->logits_of(i) + e->n_vocab());
        e->keep(3);
        feed(*e, t + 3, K - 3, l6);
        compare("D2 window of 4, three right, kept 3, then the real tokens", l1, l6);
        std::printf(failures ? "FAILED\n" : "ALL PASS\n");
        return failures ? 1 : 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "error: %s\n", ex.what());
        return 2;
    }
}

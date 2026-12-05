// src/kernels/qsa_topk_parity.cpp - the QSA top-k the engine dispatches (qsa_block_topk) against the original kernel
// (qsa_block_topk_ref): the selected cells must be identical (GPU, synthetic, no model).
//
// A case is a context under a capacity (the engine's --max-context; max_blocks = capacity / 4 + 2, and without an
// active-block count the dispatch follows it), with consecutive queries at the context's end so that the tail block
// holds 0 to 3 cells.  Three score sets per case: continuous, 64 levels (many ties at the threshold) and all equal
// (the rule's ties go to the lowest index).  The dispatch is called as a decode window calls it (no block count) and as
// the prompt path does (with the call's largest block count).  The reference and the dispatched kernel are also timed.
//
// Usage: qsa_topk_parity --selftest
//        qsa_topk_parity CONTEXT [QUERIES=256] [REPS=10] [CAPACITY=CONTEXT] [COUNT=1]   (COUNT=0: no block count)
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_select.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = strata::kernels;

namespace {
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}

bool run_case(int64_t ctx, int64_t nq, int reps, int64_t capacity, bool counted) {
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t max_blocks = capacity / s.idx_block + 2, cap = k::qsa_selection_width(k::kTopkMaxCells, s);
    std::vector<int32_t> steps((size_t) (nq * k::kStepCount));
    for (int64_t i = 0; i < nq; ++i) {
        int32_t* st = steps.data() + i * k::kStepCount;
        const int64_t pos = ctx - nq + i;
        st[k::kStepPos] = (int32_t) pos;
        st[k::kStepNKv] = (int32_t) (pos + 1);
        st[k::kStepNBid] = (int32_t) ((pos + 1) / s.idx_block);
        st[k::kStepWidth] = (int32_t) k::qsa_selection_width(pos + 1, s);
    }
    std::mt19937 rng((uint32_t) (ctx * 31 + capacity));
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> scores((size_t) (nq * max_blocks)), tied(scores.size()), equal(scores.size(), 0.25f);
    // sasasin: two shapes of the engine's scores (sums of relu'd head dots, >= 0): half of them exactly 0, and the
    // positive ones in a narrow band (most share their exponent: the top-k's candidates run near its LDS budget)
    std::vector<float> relu(scores.size()), band(scores.size()), sparse(scores.size());
    for (int64_t i = 0; i < nq; ++i) {
        const int32_t* st = steps.data() + i * k::kStepCount;
        float* row = scores.data() + i * max_blocks;
        for (int64_t b = 0; b < max_blocks; ++b) row[b] = nd(rng);
        // the tail block as the scorers leave it: far above the others when it holds cells
        if (st[k::kStepNKv] % s.idx_block != 0) row[st[k::kStepNBid]] += 1e9f;
        for (int64_t b = 0; b < max_blocks; ++b)
            tied[(size_t) (i * max_blocks + b)] = row[b] > 1e8f ? row[b] : std::floor(row[b] * 8.0f) / 8.0f;   // ~64 levels
        for (int64_t b = 0; b < max_blocks; ++b) {
            const size_t j = (size_t) (i * max_blocks + b);
            relu[j] = row[b] > 1e8f ? row[b] : (row[b] > 0.f ? row[b] * 40.f : 0.f);
            band[j] = row[b] > 1e8f ? row[b] : 100.f + 3.f * row[b];
            // a few hundred positive blocks, the rest exactly 0: the threshold is 0 with thousands of tied blocks
            sparse[j] = row[b] > 1e8f ? row[b] : (row[b] > 2.6f ? row[b] : 0.f);
        }
    }
    int32_t *d_steps = nullptr, *ids_ref = nullptr, *ids_new = nullptr;
    float* d_scores = nullptr;
    ck(cudaMalloc(&d_steps, steps.size() * 4), "malloc");
    ck(cudaMalloc(&d_scores, scores.size() * 4), "malloc");
    ck(cudaMalloc(&ids_ref, (size_t) (nq * cap) * 4), "malloc");
    ck(cudaMalloc(&ids_new, (size_t) (nq * cap) * 4), "malloc");
    ck(cudaMemcpy(d_steps, steps.data(), steps.size() * 4, cudaMemcpyHostToDevice), "upload");
    const int64_t active = counted ? steps[(size_t) ((nq - 1) * k::kStepCount + k::kStepNBid)] + 1 : -1;
    std::vector<int32_t> a((size_t) (nq * cap)), b(a.size());
    // sasasin: QTP_GMAX=1 (the prompt path's calls): the top-k from group maxima computed here, as the WMMA scorer writes
    // them (STRATA_TOPK_GMAX=1)
    const bool gm = counted && std::getenv("QTP_GMAX") != nullptr;
    const int64_t gstride = (max_blocks + 7) / 8;
    uint32_t* d_gk = nullptr;
    if (gm) ck(cudaMalloc(&d_gk, (size_t) (nq * gstride) * 4), "malloc");
    auto same = [&](const std::vector<float>& sc) -> int64_t {
        ck(cudaMemcpy(d_scores, sc.data(), sc.size() * 4, cudaMemcpyHostToDevice), "upload");
        ck(cudaMemset(ids_ref, 0xff, a.size() * 4), "memset");
        ck(cudaMemset(ids_new, 0xff, a.size() * 4), "memset");
        k::qsa_block_topk_ref(d_scores, d_steps, nq, max_blocks, cap, s, ids_ref, nullptr);
        if (gm) {
            std::vector<uint32_t> g((size_t) (nq * gstride), 0u);
            for (int64_t i = 0; i < nq; ++i) {
                const int64_t nbid = steps[(size_t) (i * k::kStepCount + k::kStepNBid)];
                for (int64_t b = 0; b < nbid; ++b) {
                    float v = sc[(size_t) (i * max_blocks + b)] + 0.0f;
                    uint32_t u;
                    std::memcpy(&u, &v, 4);
                    const uint32_t key = v != v ? 0u : (u & 0x80000000u) ? ~u : (u | 0x80000000u);
                    uint32_t& m = g[(size_t) (i * gstride + b / 8)];
                    m = key > m ? key : m;
                }
            }
            ck(cudaMemcpy(d_gk, g.data(), g.size() * 4, cudaMemcpyHostToDevice), "upload");
            k::qsa_block_topk_gmax_test(d_scores, d_gk, gstride, d_steps, nq, max_blocks, cap, ids_new, nullptr);
        } else
        k::qsa_block_topk(d_scores, d_steps, nq, max_blocks, cap, s, ids_new, nullptr, active);
        ck(cudaDeviceSynchronize(), "sync");
        ck(cudaMemcpy(a.data(), ids_ref, a.size() * 4, cudaMemcpyDeviceToHost), "down");
        ck(cudaMemcpy(b.data(), ids_new, b.size() * 4, cudaMemcpyDeviceToHost), "down");
        int64_t n = 0;
        for (int64_t i = 0; i < nq; ++i) {
            const int64_t w = steps[(size_t) (i * k::kStepCount + k::kStepWidth)];
            n += std::equal(a.begin() + i * cap, a.begin() + i * cap + w, b.begin() + i * cap);
        }
        return n;
    };
    const int64_t same_relu = same(relu), same_band = same(band), same_sparse = same(sparse);
    const int64_t same_tied = same(tied), same_equal = same(equal), same_cont = same(scores);   // d_scores: continuous
    cudaEvent_t e0, e1;
    ck(cudaEventCreate(&e0), "event");
    ck(cudaEventCreate(&e1), "event");
    auto timed = [&](auto f) {
        ck(cudaEventRecord(e0), "record");
        for (int r = 0; r < reps; ++r) f();
        ck(cudaEventRecord(e1), "record");
        ck(cudaEventSynchronize(e1), "time");
        float ms = 0;
        ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
        return ms / (float) reps;
    };
    // sasasin: QTP_TIME_ALL=1 also times the dispatched kernel on each score shape
    if (std::getenv("QTP_TIME_ALL")) {
        const std::vector<float>* sets[] = {&relu, &band, &sparse, &tied, &equal, &scores};
        const char* names[] = {"relu", "band", "sparse", "64 levels", "equal", "continuous"};
        for (int i = 0; i < 6; ++i) {
            ck(cudaMemcpy(d_scores, sets[i]->data(), sets[i]->size() * 4, cudaMemcpyHostToDevice), "upload");
            const float ms = timed([&] { k::qsa_block_topk(d_scores, d_steps, nq, max_blocks, cap, s, ids_new, nullptr, active); });
            std::printf("  %-10s dispatched %.3f ms\n", names[i], ms);
        }
    }
    const float t_ref = timed([&] { k::qsa_block_topk_ref(d_scores, d_steps, nq, max_blocks, cap, s, ids_ref, nullptr); });
    const float t_new = timed([&] { k::qsa_block_topk(d_scores, d_steps, nq, max_blocks, cap, s, ids_new, nullptr, active); });
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaFree(d_steps); cudaFree(d_scores); cudaFree(ids_ref); cudaFree(ids_new);
    if (d_gk) cudaFree(d_gk);
    const bool ok = same_cont == nq && same_tied == nq && same_equal == nq && same_relu == nq && same_band == nq && same_sparse == nq;
    std::printf("%s context %lld under a capacity of %lld (%lld blocks), %lld queries %s: reference %.3f ms, "
                "dispatched %.3f ms (%.1fx); identical ids: continuous %lld/%lld, 64 levels %lld/%lld, equal scores "
                "%lld/%lld, relu %lld, band %lld, sparse %lld\n", ok ? "PASS" : "FAIL", (long long) ctx, (long long) capacity, (long long) max_blocks,
                (long long) nq, counted ? "with their block count" : "without a block count", t_ref, t_new, t_ref / t_new,
                (long long) same_cont, (long long) nq, (long long) same_tied,
                (long long) nq, (long long) same_equal, (long long) nq, (long long) same_relu, (long long) same_band, (long long) same_sparse);
    return ok;
}
// sasasin: --dump FILE [REPS]: the scores of one engine call saved with STRATA_TOPK_DUMP (int64 nq, reach, kStepCount;
// int32 steps; float scores [nq, reach]), laid out with the engine's stride (a 1M-token capacity) and the block count
// as the prompt path passes it.  The dispatched kernel against the reference: identical ids, and its time.
bool run_dump(const char* path, int reps) {
    FILE* f = std::fopen(path, "rb");
    if (!f) { std::fprintf(stderr, "cannot open %s\n", path); return false; }
    int64_t hdr[3];
    if (std::fread(hdr, 8, 3, f) != 3 || hdr[2] != k::kStepCount) { std::fprintf(stderr, "bad header\n"); return false; }
    const int64_t nq = hdr[0], reach = hdr[1];
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t max_blocks = 1048576 / s.idx_block + 2, cap = k::qsa_selection_width(k::kTopkMaxCells, s);
    std::vector<int32_t> steps((size_t) (nq * k::kStepCount));
    std::vector<float> sc((size_t) (nq * reach));
    if (std::fread(steps.data(), 4, steps.size(), f) != steps.size() || std::fread(sc.data(), 4, sc.size(), f) != sc.size()) {
        std::fprintf(stderr, "short file\n");
        return false;
    }
    std::fclose(f);
    int32_t *d_steps = nullptr, *ids_ref = nullptr, *ids_new = nullptr;
    float* d_scores = nullptr;
    ck(cudaMalloc(&d_steps, steps.size() * 4), "malloc");
    ck(cudaMalloc(&d_scores, (size_t) (nq * max_blocks) * 4), "malloc");
    ck(cudaMalloc(&ids_ref, (size_t) (nq * cap) * 4), "malloc");
    ck(cudaMalloc(&ids_new, (size_t) (nq * cap) * 4), "malloc");
    ck(cudaMemcpy(d_steps, steps.data(), steps.size() * 4, cudaMemcpyHostToDevice), "upload");
    for (int64_t i = 0; i < nq; ++i)
        ck(cudaMemcpy(d_scores + i * max_blocks, sc.data() + i * reach, (size_t) reach * 4, cudaMemcpyHostToDevice), "upload");
    ck(cudaMemset(ids_ref, 0xff, (size_t) (nq * cap) * 4), "memset");
    ck(cudaMemset(ids_new, 0xff, (size_t) (nq * cap) * 4), "memset");
    k::qsa_block_topk_ref(d_scores, d_steps, nq, max_blocks, cap, s, ids_ref, nullptr);
    // QTP_GMAX=1: the top-k from the group maxima computed here (as the WMMA scorer writes them)
    const bool gm = std::getenv("QTP_GMAX") != nullptr;
    const int64_t gstride = (reach + 7) / 8;
    uint32_t* d_gk = nullptr;
    if (gm) {
        std::vector<uint32_t> g((size_t) (nq * gstride), 0u);
        for (int64_t i = 0; i < nq; ++i) {
            const int64_t nbid = steps[(size_t) (i * k::kStepCount + k::kStepNBid)];
            for (int64_t b = 0; b < nbid; ++b) {
                float v = sc[(size_t) (i * reach + b)] + 0.0f;
                uint32_t u;
                std::memcpy(&u, &v, 4);
                const uint32_t key = v != v ? 0u : (u & 0x80000000u) ? ~u : (u | 0x80000000u);
                uint32_t& m = g[(size_t) (i * gstride + b / 8)];
                m = key > m ? key : m;
            }
        }
        ck(cudaMalloc(&d_gk, g.size() * 4), "malloc");
        ck(cudaMemcpy(d_gk, g.data(), g.size() * 4, cudaMemcpyHostToDevice), "upload");
    }
    auto topk = [&] {
        if (gm) k::qsa_block_topk_gmax_test(d_scores, d_gk, gstride, d_steps, nq, max_blocks, cap, ids_new, nullptr);
        else k::qsa_block_topk(d_scores, d_steps, nq, max_blocks, cap, s, ids_new, nullptr, reach);
    };
    topk();
    ck(cudaDeviceSynchronize(), "sync");
    std::vector<int32_t> a((size_t) (nq * cap)), b(a.size());
    ck(cudaMemcpy(a.data(), ids_ref, a.size() * 4, cudaMemcpyDeviceToHost), "down");
    ck(cudaMemcpy(b.data(), ids_new, b.size() * 4, cudaMemcpyDeviceToHost), "down");
    int64_t same = 0;
    for (int64_t i = 0; i < nq; ++i) {
        const int64_t w = steps[(size_t) (i * k::kStepCount + k::kStepWidth)];
        same += std::equal(a.begin() + i * cap, a.begin() + i * cap + w, b.begin() + i * cap);
    }
    cudaEvent_t e0, e1;
    ck(cudaEventCreate(&e0), "event");
    ck(cudaEventCreate(&e1), "event");
    ck(cudaEventRecord(e0), "record");
    for (int r = 0; r < reps; ++r) topk();
    ck(cudaEventRecord(e1), "record");
    ck(cudaEventSynchronize(e1), "time");
    float ms = 0;
    ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaFree(d_steps); cudaFree(d_scores); cudaFree(ids_ref); cudaFree(ids_new);
    if (d_gk) cudaFree(d_gk);
    if (std::getenv("QTP_STATS")) {
        unsigned long long st4[4] = {};
        k::qsa_topk_two_stats(st4);
        std::printf("two-read top-k paths: %llu queries, %llu from the maxima, %llu gathered on the second read, %llu emitted from memory\n",
                    st4[0], st4[1], st4[2], st4[3]);
    }
    std::printf("%s %s: %lld queries, %lld blocks: dispatched %.4f ms, identical %lld/%lld\n", same == nq ? "PASS" : "FAIL", path,
                (long long) nq, (long long) reach, ms / (float) reps, (long long) same, (long long) nq);
    return same == nq;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc > 2 && std::strcmp(argv[1], "--dump") == 0) {
        const int reps = argc > 3 ? std::atoi(argv[3]) : 20;
        return run_dump(argv[2], reps) ? 0 : 1;
    }
    if (argc > 1 && std::strcmp(argv[1], "--selftest") == 0) {
        // {context, capacity}: both sides of the register kernel's reach (33,792 blocks = 135,168 cells), short
        // contexts under a long capacity (fewer blocks than the kernel's threads; a prompt batch below the dispatch's
        // 4,608 blocks), and the long contexts themselves
        const int64_t cases[][2] = {{9000, 9000},    {135160, 135160}, {135176, 135176}, {2100, 262144},
                                    {9000, 262144},  {32768, 262144},  {262144, 262144}, {300001, 524288},
                                    {524288, 524288}};
        bool ok = true;
        for (const auto& c : cases) {
            ok = run_case(c[0], 8, 3, c[1], false) && ok;     // a decode window's call
            ok = run_case(c[0], 64, 3, c[1], true) && ok;     // the prompt path's
        }
        std::printf("%s\n", ok ? "qsa_topk_parity: PASS" : "qsa_topk_parity: FAIL");
        return ok ? 0 : 1;
    }
    if (argc < 2) {
        std::fprintf(stderr, "usage: qsa_topk_parity --selftest | CONTEXT [QUERIES=256] [REPS=10] [CAPACITY=CONTEXT] "
                             "[COUNT=1]\n");
        return 2;
    }
    const int64_t ctx = std::atoll(argv[1]);
    const int64_t nq = argc > 2 ? std::atoll(argv[2]) : 256;
    const int reps = argc > 3 ? std::atoi(argv[3]) : 10;
    const int64_t capacity = argc > 4 ? std::atoll(argv[4]) : ctx;
    if (ctx < nq || nq <= 0 || reps <= 0 || capacity < ctx) {
        std::fprintf(stderr, "qsa_topk_parity: CONTEXT >= QUERIES > 0, REPS > 0, CAPACITY >= CONTEXT\n");
        return 2;
    }
    return run_case(ctx, nq, reps, capacity, argc <= 5 || std::atoi(argv[5]) != 0) ? 0 : 1;
}

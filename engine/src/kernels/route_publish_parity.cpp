// src/kernels/route_publish_parity.cpp - sasasin-linux-x86_64-hip-rdna4: STRATA_FUSE_ROUTE_PUBLISH against the three launches.
//
// native_router_top10_multi_publish (one launch) against native_router_top10_multi + resident_hits_plan + doorbell_publish_res,
// on random router logits (ties included) and a random residency table, for 2..8 tokens, with and without the plan, with and
// without a residency table: ids, weights, the plan, the published activation and ids and the ring compared as raw bits.
// A negative control changes one logit and requires the ids or weights to change.  Exit 0 = identical.
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/elementwise.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {
void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e)); std::exit(2); }
}
template <typename T> T* dev(size_t n) {
    void* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 64), "cudaMalloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 64), "cudaMemset");
    return (T*) p;
}
template <typename T> std::vector<T> get(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "D2H");
    return h;
}
template <typename T> void put(T* d, const std::vector<T>& h) { ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "H2D"); }
}  // namespace

// --bench [T]: the fused launch's time in a graph of 48 launches (one a layer), the activation published to mapped host
// memory as in the engine (x_out, ids_out, seq), ~10% misses, with the plan
int bench(int T) {
    constexpr int NE = 512, K = 10, N = 2560, PLAN_INTS = 2048, L = 48;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 2.0f);
    std::uniform_int_distribution<int> coin(0, 9);
    cudaStream_t s;
    ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream");
    float* logits = dev<float>((size_t) L * T * NE);
    float* x = dev<float>((size_t) T * N);
    int32_t* res = dev<int32_t>((size_t) L * NE);
    uint8_t* cache = dev<uint8_t>(1);
    int32_t* ids = dev<int32_t>((size_t) L * T * K);
    float* w = dev<float>((size_t) L * T * K);
    int32_t* plan = dev<int32_t>((size_t) L * PLAN_INTS);
    float* x_out; int32_t* ids_out; uint32_t* seq;
    ck(cudaHostAlloc((void**) &x_out, (size_t) T * N * 4, cudaHostAllocMapped), "host");
    ck(cudaHostAlloc((void**) &ids_out, 4096, cudaHostAllocMapped), "host");
    ck(cudaHostAlloc((void**) &seq, 64, cudaHostAllocMapped), "host");
    std::vector<float> hl((size_t) L * T * NE);
    for (auto& v : hl) v = nd(rng);
    put(logits, hl);
    std::vector<int32_t> hres((size_t) L * NE);
    for (auto& r : hres) r = coin(rng) == 0 ? -1 : (int) (&r - hres.data()) % NE * 3 + 1;
    put(res, hres);
    const char* nomiss = std::getenv("RPP_NOMISS");
    if (nomiss && nomiss[0] == '1') { for (auto& r : hres) r = r < 0 ? 7 : r; put(res, hres); }
    cudaGraph_t g; cudaGraphExec_t ge;
    ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "capture");
    for (int l = 0; l < L; ++l)
        strata::kernels::native_router_top10_multi_publish(logits + (size_t) l * T * NE, ids + (size_t) l * T * K, w + (size_t) l * T * K, T,
                                                           res + (size_t) l * NE, NE, cache, nullptr, 4096, plan + (size_t) l * PLAN_INTS,
                                                           (long long) T * K, x, (int64_t) T * N, x_out, ids_out, seq, s);
    ck(cudaStreamEndCapture(s, &g), "end");
    ck(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0), "inst");
    cudaEvent_t a, b;
    cudaEventCreate(&a); cudaEventCreate(&b);
    for (int i = 0; i < 5; ++i) ck(cudaGraphLaunch(ge, s), "launch");
    ck(cudaStreamSynchronize(s), "sync");
    const int it = 50;
    cudaEventRecord(a, s);
    for (int i = 0; i < it; ++i) ck(cudaGraphLaunch(ge, s), "launch");
    cudaEventRecord(b, s);
    cudaEventSynchronize(b);
    float ms = 0;
    cudaEventElapsedTime(&ms, a, b);
    std::printf("route_publish bench T=%d: %.2f us a launch (48 in a graph, incl. the launch gap)\n", T, ms * 1e3 / (it * L));
    return 0;
}

int main(int argc, char** argv) {
    if (argc >= 2 && std::strcmp(argv[1], "--bench") == 0) return bench(argc > 2 ? std::atoi(argv[2]) : 4);
    constexpr int NE = 512, K = 10, N = 2560, TMAX = 8, PLAN_INTS = 2048;
    constexpr long long capx = (long long) TMAX * K;
    std::mt19937 rng(20261128);
    std::normal_distribution<float> nd(0.0f, 2.0f);
    std::uniform_int_distribution<int> coin(0, 9);
    cudaStream_t s;
    ck(cudaStreamCreate(&s), "stream");
    float* logits = dev<float>((size_t) TMAX * NE);
    float* x = dev<float>((size_t) TMAX * N);
    int32_t* res = dev<int32_t>(NE);
    uint8_t* cache = dev<uint8_t>(1);
    struct Out { int32_t *ids, *plan, *ids_out; float *w, *x_out; uint32_t* seq; };
    auto mk = [&] { return Out{dev<int32_t>(TMAX * K), dev<int32_t>(PLAN_INTS), dev<int32_t>(TMAX * K), dev<float>(TMAX * K), dev<float>((size_t) TMAX * N), dev<uint32_t>(1)}; };
    Out A = mk(), B = mk();
    std::vector<float> hx((size_t) TMAX * N);
    for (auto& v : hx) v = nd(rng);
    put(x, hx);
    int bad = 0, cases = 0;
    for (int round = 0; round < 40; ++round) {
        std::vector<float> hl((size_t) TMAX * NE);
        for (auto& v : hl) v = nd(rng);
        if (round % 4 == 1) for (int i = 0; i < TMAX * NE; i += 7) hl[i] = hl[i / 7 % 5];   // ties
        put(logits, hl);
        std::vector<int32_t> hres(NE);
        for (int e = 0; e < NE; ++e) hres[e] = coin(rng) == 0 ? -1 : e * 3 + 1;   // ~10% misses
        if (round % 5 == 0) for (auto& r : hres) r = r < 0 ? 7 : r;               // all resident
        put(res, hres);
        for (int T = 2; T <= TMAX; ++T)
            for (int mode = 0; mode < 3; ++mode) {   // 0: plan + table, 1: no plan + table, 2: no plan, no table
                const bool plan = mode == 0;
                const int32_t* r = mode == 2 ? nullptr : res;
                for (Out* o : {&A, &B}) {
                    ck(cudaMemsetAsync(o->plan, 0xab, PLAN_INTS * 4, s), "memset");
                    ck(cudaMemsetAsync(o->x_out, 0, (size_t) TMAX * N * 4, s), "memset");
                    ck(cudaMemsetAsync(o->seq, 0, 4, s), "memset");
                }
                strata::kernels::native_router_top10_multi(logits, A.ids, A.w, T, s);
                if (plan) strata::kernels::resident_hits_plan(A.ids, T * K, K, res, NE, cache, nullptr, 4096, A.plan, capx, s);
                strata::kernels::doorbell_publish_res(x, A.ids, r, NE, (int64_t) T * N, (int64_t) T * K, A.x_out, A.ids_out, A.seq, s);
                strata::kernels::native_router_top10_multi_publish(logits, B.ids, B.w, T, r, NE, cache, nullptr, 4096, plan ? B.plan : nullptr,
                                                                   capx, x, (int64_t) T * N, B.x_out, B.ids_out, B.seq, s);
                ck(cudaStreamSynchronize(s), "run");
                auto eq = [&](auto* a, auto* b, size_t n, const char* what) {
                    const auto ha = get(a, n), hb = get(b, n);
                    if (std::memcmp(ha.data(), hb.data(), n * sizeof(ha[0])) == 0) return true;
                    std::printf("  round %d T=%d mode %d: %s differs\n", round, T, mode, what);
                    return false;
                };
                bool ok = eq(A.ids, B.ids, (size_t) T * K, "ids") & eq(A.w, B.w, (size_t) T * K, "weights") &
                          eq(A.ids_out, B.ids_out, (size_t) T * K, "published ids") & eq(A.x_out, B.x_out, (size_t) T * N, "published x") &
                          eq(A.seq, B.seq, 1, "ring");
                if (plan) ok &= eq(A.plan, B.plan, PLAN_INTS, "plan");
                bad += !ok;
                ++cases;
            }
    }
    // negative control: a changed logit must change the routing
    std::vector<float> hl((size_t) TMAX * NE);
    for (auto& v : hl) v = nd(rng);
    put(logits, hl);
    strata::kernels::native_router_top10_multi(logits, A.ids, A.w, 4, s);
    const auto i0 = get(A.ids, 40);
    int best = 0;
    for (int e = 1; e < NE; ++e) if (hl[e] > hl[best]) best = e;
    hl[best] -= 50.0f;
    put(logits, hl);
    strata::kernels::native_router_top10_multi_publish(logits, B.ids, B.w, 4, res, NE, cache, nullptr, 4096, nullptr, capx, x, 4 * N, B.x_out,
                                                       B.ids_out, B.seq, s);
    ck(cudaStreamSynchronize(s), "control");
    const bool control = std::memcmp(i0.data(), get(B.ids, 40).data(), 40 * 4) != 0;
    std::printf("route_publish_parity: %d cases, %d different; negative control %s\n", cases, bad, control ? "detected (good)" : "NOT DETECTED");
    return bad || !control ? 1 : 0;
}

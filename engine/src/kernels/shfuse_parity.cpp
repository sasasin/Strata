// src/kernels/shfuse_parity.cpp - sasasin-linux-x86_64-hip-rdna4: STRATA_SASASIN_SHFUSE against the launches it replaces.
//
// Reference: the router GEMV (bf16_gemv_fp32_mmvf_multi), shared_expert_multi with its own gate (gate and up as two
// launches, the gate GEMV and the sigmoid scale), then the hits-added combine.  Fused: the router GEMV with the gate row
// as one more block (bf16_gemv_fp32_mmvf_multi_aux1), shared_expert_multi with the gate deferred and gate/up paired
// (native_mmvq_pair, the two-row kernel), the combine applying the gate.  The router logits, the raw gate, the shared
// expert's gate/up and the layer output are compared as raw bits for 2..6 tokens, with a negative control (one changed
// input value must change the output).  Exit 0 = identical.  Run with the gfx12 table's switches (STRATA_TSUM=1
// STRATA_SMALL_UNR=3), as the engine has them.
//
//     shfuse_parity [--bench T]   (--bench: the time of each half in a graph of 48 layers)
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/shared_expert.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace K = strata::kernels;

namespace {
void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e)); std::exit(2); }
}
template <typename T> T* dev(size_t n) {
    void* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 256), "cudaMalloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 256), "cudaMemset");
    return (T*) p;
}
template <typename T> std::vector<T> get(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "D2H");
    return h;
}
template <typename T> void put(T* d, const std::vector<T>& h) { ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "H2D"); }
uint16_t bf16(float x) { uint32_t u; std::memcpy(&u, &x, 4); return (uint16_t) ((u + 0x7fff + ((u >> 16) & 1)) >> 16); }
std::vector<uint8_t> q8_0(std::mt19937& rng, size_t rows, size_t cols) {   // random Q8_0 blocks (fp16 scale ~0.01)
    std::vector<uint8_t> b(rows * cols / 32 * 34);
    std::uniform_int_distribution<int> q(-127, 127);
    for (size_t i = 0; i < b.size(); i += 34) {
        const uint16_t h = 0x2000 + (uint16_t) (rng() & 0x3ff);   // positive fp16 near 0.008
        std::memcpy(&b[i], &h, 2);
        for (int j = 0; j < 32; ++j) b[i + 2 + j] = (uint8_t) (int8_t) q(rng);
    }
    return b;
}

constexpr int N = 2560, FF = 640, NE = 512, KX = 10;

struct Layer {
    uint16_t *router, *sgate;
    uint8_t *wg, *wu, *wd;
};
struct Bufs {
    float *x, *logits, *g, *gate, *up, *shared, *parts, *hits, *w, *out;
    int32_t *dst, *count;
    uint8_t* q8;
};

// one layer, the reference (fused = false) or the fused launches
void run(const Layer& L, const Bufs& b, int T, bool fused, cudaStream_t s) {
    K::NativeSharedWeights nw;
    nw.gate_type = nw.up_type = nw.down_type = 8;
    nw.gate_data = L.wg; nw.up_data = L.wu; nw.down_data = L.wd; nw.q8_1 = b.q8;
    bool sg = false;
    if (fused) sg = K::bf16_gemv_fp32_mmvf_multi_aux1(b.x, N, L.router, b.logits, NE, N, NE, T, L.sgate, b.g, 1, s);
    if (!sg) K::bf16_gemv_fp32_mmvf_multi(b.x, N, L.router, b.logits, NE, N, NE, T, s);
    K::shared_expert_multi(T, b.x, nullptr, nw, L.sgate, b.gate, b.up, b.g, b.shared, N, FF, s, nullptr, fused ? ((sg ? 1 : 0) | 2) : 0);
    K::native_moe_combine_multi_hits_added(b.parts, b.hits, b.dst, b.count, b.w, b.shared, b.out, N, KX, T, s,
                                           fused && sg ? b.g : nullptr);
}
}  // namespace

int main(int argc, char** argv) {
    const bool bench = argc >= 2 && std::strcmp(argv[1], "--bench") == 0;
    K::shared_expert_set_native_bf16(true);
    K::native_moe_combine_set_enabled(true);
    std::mt19937 rng(20261201);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    cudaStream_t s;
    ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream");
    const int NL = bench ? 48 : 1;
    std::vector<Layer> layers((size_t) NL);
    for (auto& L : layers) {
        std::vector<uint16_t> r((size_t) NE * N), g(N);
        for (auto& v : r) v = bf16(0.05f * nd(rng));
        for (auto& v : g) v = bf16(0.05f * nd(rng));
        L.router = dev<uint16_t>(r.size()); put(L.router, r);
        L.sgate = dev<uint16_t>(g.size()); put(L.sgate, g);
        auto a = q8_0(rng, FF, N), u = q8_0(rng, FF, N), d = q8_0(rng, N, FF);
        L.wg = dev<uint8_t>(a.size()); put(L.wg, a);
        L.wu = dev<uint8_t>(u.size()); put(L.wu, u);
        L.wd = dev<uint8_t>(d.size()); put(L.wd, d);
    }
    constexpr int TM = 8;
    auto mk = [&] {
        Bufs b{};
        b.x = dev<float>((size_t) TM * N); b.logits = dev<float>((size_t) TM * NE); b.g = dev<float>(TM);
        b.gate = dev<float>((size_t) TM * FF); b.up = dev<float>((size_t) TM * FF); b.shared = dev<float>((size_t) TM * N);
        b.parts = dev<float>((size_t) TM * KX * N); b.hits = dev<float>((size_t) TM * KX * N); b.w = dev<float>((size_t) TM * KX);
        b.out = dev<float>((size_t) TM * N); b.dst = dev<int32_t>(TM * KX); b.count = dev<int32_t>(1);
        b.q8 = dev<uint8_t>((size_t) TM * N / 32 * 36);
        return b;
    };
    Bufs A = mk(), B = mk();
    {   // the same inputs in both
        std::vector<float> x((size_t) TM * N), p((size_t) TM * KX * N), h((size_t) TM * KX * N), w((size_t) TM * KX);
        for (auto& v : x) v = nd(rng);
        for (auto& v : p) v = 0.1f * nd(rng);
        for (auto& v : h) v = 0.1f * nd(rng);
        for (auto& v : w) v = std::fabs(nd(rng)) * 0.1f;
        std::vector<int32_t> dst;
        for (int r = 0; r < TM * KX; ++r) if (rng() % 3) dst.push_back(r);   // ~2/3 of the rows are GPU hits
        const int32_t cnt = (int32_t) dst.size();
        dst.resize(TM * KX, 0);
        for (Bufs* b : {&A, &B}) {
            put(b->x, x); put(b->parts, p); put(b->hits, h); put(b->w, w); put(b->dst, dst);
            put(b->count, std::vector<int32_t>{cnt});
        }
    }
    if (bench) {
        const int T = argc > 2 ? std::atoi(argv[2]) : 4;
        for (int fused = 0; fused < 2; ++fused) {
            cudaGraph_t g; cudaGraphExec_t ge;
            ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "capture");
            for (const Layer& L : layers) run(L, A, T, fused != 0, s);
            ck(cudaStreamEndCapture(s, &g), "end");
            ck(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0), "inst");
            for (int i = 0; i < 5; ++i) ck(cudaGraphLaunch(ge, s), "launch");
            ck(cudaStreamSynchronize(s), "sync");
            cudaEvent_t e0, e1;
            cudaEventCreate(&e0); cudaEventCreate(&e1);
            cudaEventRecord(e0, s);
            for (int i = 0; i < 50; ++i) ck(cudaGraphLaunch(ge, s), "launch");
            cudaEventRecord(e1, s);
            cudaEventSynchronize(e1);
            float ms = 0;
            cudaEventElapsedTime(&ms, e0, e1);
            std::printf("shfuse bench T=%d %s: %.2f us a layer (router, shared expert, combine; 48 layers in a graph)\n", T,
                        fused ? "fused    " : "reference", ms * 1e3 / (50 * NL));
        }
        return 0;
    }
    int bad = 0;
    for (int T = 2; T <= 6; ++T) {
        run(layers[0], A, T, false, s);
        run(layers[0], B, T, true, s);
        ck(cudaStreamSynchronize(s), "run");
        auto eq = [&](const float* a, const float* b, size_t n, const char* what) {
            const auto ha = get(a, n), hb = get(b, n);
            if (std::memcmp(ha.data(), hb.data(), n * 4) == 0) return true;
            std::printf("  T=%d: %s differs\n", T, what);
            return false;
        };
        const bool ok = eq(A.logits, B.logits, (size_t) T * NE, "router logits") & eq(A.gate, B.gate, (size_t) T * FF, "shared gate") &
                        eq(A.up, B.up, (size_t) T * FF, "shared up") & eq(A.out, B.out, (size_t) T * N, "layer output");
        bad += !ok;
    }
    // negative control: one changed input value must change the fused output
    std::vector<float> x = get(B.x, (size_t) TM * N);
    run(layers[0], A, 4, false, s);
    x[5] += 1.0f;
    put(B.x, x);
    run(layers[0], B, 4, true, s);
    ck(cudaStreamSynchronize(s), "control");
    const bool control = std::memcmp(get(A.out, 4 * N).data(), get(B.out, 4 * N).data(), (size_t) 4 * N * 4) != 0;
    std::printf("shfuse_parity: T 2..6, %d different; negative control %s\n", bad, control ? "detected (good)" : "NOT DETECTED");
    return bad || !control ? 1 : 0;
}

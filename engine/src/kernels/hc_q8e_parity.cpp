// src/kernels/hc_q8e_parity.cpp - sasasin-linux-x86_64-hip-rdna4: STRATA_HC_Q8_EXACT against the BF16 read, bit for bit.
//
// The hyper-connection read of a verify window (fused_gr_read_multi) on the pack's BF16 rows, and on the GGUF's Q8_0 copy
// (STRATA_HC_Q8's layout) with the exact read: random Q8_0 down / up matrices, their BF16 rows made the way the pack makes
// them (fused_gr_dequant_q8_0: bf16 round-to-nearest-even of d * q), the same inputs for both, every output compared as
// raw bits (lo, rs, inject_out, mixed, R_out) for 1..8 tokens, with and without the folded previous write (apply).
// A negative control flips one weight code and requires the outputs to change.  Exit 0 = identical, 1 = a difference.
#include "strata/kernels/fused_gr.hpp"
#include "strata/core/geometry.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

constexpr int N = strata::core::kCompiledGeometry.n_embd;
constexpr int HC = strata::core::kCompiledGeometry.hc;
constexpr int D = N * HC;
constexpr int LR = strata::core::kCompiledGeometry.hc_lr;
constexpr int T_MAX = strata::kernels::kFusedGrMaxT;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

template <typename T> T* dev(size_t n) {
    void* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T)), "cudaMalloc");
    ck(cudaMemset(p, 0, n * sizeof(T)), "cudaMemset");
    return (T*) p;
}
template <typename T> void up(T* d, const std::vector<T>& h) { ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "H2D"); }
template <typename T> std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "D2H");
    return h;
}

uint16_t f16_bits(float f) {   // host float -> IEEE half (round to nearest even), enough for the scales here
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t s = (x >> 16) & 0x8000u;
    int e = (int) ((x >> 23) & 0xff) - 127 + 15;
    uint32_t m = x & 0x7fffffu;
    if (e <= 0) return (uint16_t) s;
    uint32_t h = s | ((uint32_t) e << 10) | (m >> 13);
    const uint32_t rest = m & 0x1fffu;
    if (rest > 0x1000u || (rest == 0x1000u && (h & 1u))) ++h;
    return (uint16_t) h;
}

std::vector<uint8_t> random_q8(size_t values, std::mt19937& rng, float scale) {
    std::vector<uint8_t> q(values / 32 * 34);
    std::uniform_real_distribution<float> ud(0.25f, 1.0f);
    std::uniform_int_distribution<int> code(-127, 127);
    for (size_t b = 0; b < values / 32; ++b) {
        const uint16_t h = f16_bits(scale * ud(rng) / 127.0f);
        q[b * 34] = (uint8_t) (h & 255u);
        q[b * 34 + 1] = (uint8_t) (h >> 8);
        for (int i = 0; i < 32; ++i) q[b * 34 + 2 + i] = (uint8_t) (int8_t) code(rng);
    }
    return q;
}

struct Outs {
    float *R, *lo, *rs, *inj, *mixed, *xn;
};

Outs make_outs(int T) {
    return {dev<float>((size_t) T * D), dev<float>((size_t) T * LR), dev<float>((size_t) T * HC), dev<float>((size_t) T * HC),
            dev<float>((size_t) T * N), dev<float>((size_t) T_MAX * D * 4)};
}

}  // namespace

int main() {
    std::mt19937 rng(20261128);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const std::vector<uint8_t> h_qd = random_q8((size_t) LR * D, rng, 0.05f), h_qu = random_q8((size_t) D * LR, rng, 0.08f);
    uint8_t *qd = dev<uint8_t>(h_qd.size()), *qu = dev<uint8_t>(h_qu.size());
    up(qd, h_qd);
    up(qu, h_qu);
    uint16_t *bd = dev<uint16_t>((size_t) LR * D), *bu = dev<uint16_t>((size_t) D * LR);
    strata::kernels::fused_gr_dequant_q8_0(qd, bd, (int64_t) LR * D / 32, nullptr);
    strata::kernels::fused_gr_dequant_q8_0(qu, bu, (int64_t) D * LR / 32, nullptr);
    std::vector<uint16_t> h_inj((size_t) HC * D);
    for (auto& w : h_inj) { float f = 0.03f * nd(rng); uint32_t i; std::memcpy(&i, &f, 4); w = (uint16_t) ((i + ((i >> 16) & 1u) + 0x7FFFu) >> 16); }
    uint16_t* inj = dev<uint16_t>(h_inj.size());
    up(inj, h_inj);
    std::vector<float> h_norm(D), h_R((size_t) T_MAX * D), h_bo((size_t) T_MAX * N), h_ip((size_t) T_MAX * HC);
    for (auto& v : h_norm) v = 1.0f + 0.1f * nd(rng);
    for (auto& v : h_R) v = nd(rng);
    for (auto& v : h_bo) v = 0.5f * nd(rng);
    for (auto& v : h_ip) v = nd(rng);
    float *wn = dev<float>(D), *bo = dev<float>(h_bo.size()), *ip = dev<float>(h_ip.size());
    up(wn, h_norm);
    up(bo, h_bo);
    up(ip, h_ip);
    ck(cudaDeviceSynchronize(), "setup");
    strata::kernels::fused_gr_check();
    std::printf("hc_q8e_parity: read variant %d\n", strata::kernels::fused_gr_variant());

    auto run = [&](int T, bool apply, bool q8, const uint8_t* qdown, Outs& o) {
        std::vector<float> R0(h_R.begin(), h_R.begin() + (size_t) T * D);
        up(o.R, R0);
        strata::kernels::FusedGrArgs a[T_MAX];
        for (int t = 0; t < T; ++t) {
            auto& x = a[t];
            x.R = o.R + (size_t) t * D; x.R_out = o.R + (size_t) t * D; x.apply = apply;
            x.bo_prev = bo + (size_t) t * N; x.inj_prev = ip + (size_t) t * HC;
            x.w_norm = wn; x.w_inject = inj;
            x.w_down = q8 ? nullptr : bd; x.w_up = q8 ? nullptr : bu;
            x.q8_down = q8 ? qdown : nullptr; x.q8_up = q8 ? qu : nullptr;
            x.lo = o.lo + (size_t) t * LR; x.rs = o.rs + (size_t) t * HC; x.inject_out = o.inj + (size_t) t * HC;
            x.mixed = o.mixed + (size_t) t * N;
        }
        strata::kernels::fused_gr_read_multi(a, T, o.xn, nullptr);
        ck(cudaDeviceSynchronize(), "read");
    };
    auto same = [](const float* x, const float* y, size_t n, const char* what, int T, bool apply) {
        const auto a = down(x, n), b = down(y, n);
        if (std::memcmp(a.data(), b.data(), n * 4) == 0) return true;
        size_t i = 0;
        while (i < n && std::memcmp(&a[i], &b[i], 4) == 0) ++i;
        std::printf("  T=%d apply=%d %s differs at %zu: %.9g vs %.9g\n", T, (int) apply, what, i, a[i], b[i]);
        return false;
    };
    int bad = 0;
    Outs A = make_outs(T_MAX), B = make_outs(T_MAX);
    // the reference: the BF16 read with the staged down kernel; against it: BF16 + STRATA_GR_DOWN_PF, exact Q8_0, exact Q8_0 + PF
    static const char* arms[3] = {"bf16+pf", "q8e", "q8e+pf"};
    for (int T = 1; T <= T_MAX; ++T)
        for (int apply = 0; apply < 2; ++apply) {
            strata::kernels::fused_gr_set_down_pf(0);
            run(T, apply, false, qd, A);
            for (int arm = 0; arm < 3; ++arm) {
                strata::kernels::fused_gr_set_down_pf(arm != 1 ? 1 : 0);
                run(T, apply, arm >= 1, qd, B);
                bool ok = same(A.lo, B.lo, (size_t) T * LR, "lo", T, apply) & same(A.rs, B.rs, (size_t) T * HC, "rs", T, apply) &
                          same(A.inj, B.inj, (size_t) T * HC, "inject", T, apply) & same(A.mixed, B.mixed, (size_t) T * N, "mixed", T, apply) &
                          same(A.R, B.R, (size_t) T * D, "R_out", T, apply);
                std::printf("T=%d apply=%d %-7s: %s\n", T, apply, arms[arm], ok ? "identical" : "DIFFERENT");
                bad += !ok;
            }
        }
    strata::kernels::fused_gr_set_down_pf(0);
    // negative control: one code of the Q8_0 down copy changed must change the outputs
    std::vector<uint8_t> h_qd2 = h_qd;
    h_qd2[5 * 34 + 2 + 7] ^= 0x11;
    uint8_t* qd2 = dev<uint8_t>(h_qd2.size());
    up(qd2, h_qd2);
    run(4, true, false, qd, A);
    run(4, true, true, qd2, B);
    const auto a = down(A.mixed, (size_t) 4 * N), b = down(B.mixed, (size_t) 4 * N);
    const bool control = std::memcmp(a.data(), b.data(), a.size() * 4) != 0;
    std::printf("negative control (one Q8_0 code changed): %s\n", control ? "outputs differ (good)" : "OUTPUTS EQUAL (the test has no power)");
    if (!control) ++bad;
    std::printf("hc_q8e_parity: %s\n", bad ? "FAILED" : "all identical");
    // timing (cold weights each read: the 4 matrices of 48 layers do not fit L2 in a window): us per read, BF16 vs exact Q8_0
    cudaEvent_t e0, e1;
    ck(cudaEventCreate(&e0), "event");
    ck(cudaEventCreate(&e1), "event");
    constexpr int kLayers = 24;   // distinct weight copies cycled so a read never finds the previous one's weights in L2
    std::vector<uint16_t*> bds, bus;
    std::vector<uint8_t*> qds, qus;
    for (int l = 0; l < kLayers; ++l) {
        bds.push_back(dev<uint16_t>((size_t) LR * D)); bus.push_back(dev<uint16_t>((size_t) D * LR));
        qds.push_back(dev<uint8_t>(h_qd.size())); qus.push_back(dev<uint8_t>(h_qu.size()));
        ck(cudaMemcpy(bds.back(), bd, (size_t) LR * D * 2, cudaMemcpyDeviceToDevice), "copy");
        ck(cudaMemcpy(bus.back(), bu, (size_t) D * LR * 2, cudaMemcpyDeviceToDevice), "copy");
        up(qds.back(), h_qd); up(qus.back(), h_qu);
    }
    for (int T = 1; T <= 4; ++T) {
        float us[4];
        for (int arm = 0; arm < 4; ++arm) {
            const int q8 = arm >= 2;
            strata::kernels::fused_gr_set_down_pf(arm & 1);
            strata::kernels::FusedGrArgs a[T_MAX];
            auto set = [&](int l) {
                for (int t = 0; t < T; ++t) {
                    auto& x = a[t];
                    x.R = A.R + (size_t) t * D; x.R_out = A.R + (size_t) t * D; x.apply = true;
                    x.bo_prev = bo + (size_t) t * N; x.inj_prev = ip + (size_t) t * HC;
                    x.w_norm = wn; x.w_inject = inj;
                    x.w_down = q8 ? nullptr : bds[l]; x.w_up = q8 ? nullptr : bus[l];
                    x.q8_down = q8 ? qds[l] : nullptr; x.q8_up = q8 ? qus[l] : nullptr;
                    x.lo = A.lo + (size_t) t * LR; x.rs = A.rs + (size_t) t * HC; x.inject_out = A.inj + (size_t) t * HC;
                    x.mixed = A.mixed + (size_t) t * N;
                }
            };
            for (int l = 0; l < kLayers; ++l) { set(l); strata::kernels::fused_gr_read_multi(a, T, A.xn, nullptr); }
            ck(cudaEventRecord(e0, nullptr), "record");
            constexpr int kRounds = 20;
            for (int r = 0; r < kRounds; ++r)
                for (int l = 0; l < kLayers; ++l) { set(l); strata::kernels::fused_gr_read_multi(a, T, A.xn, nullptr); }
            ck(cudaEventRecord(e1, nullptr), "record");
            ck(cudaEventSynchronize(e1), "sync");
            float ms = 0;
            ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
            us[arm] = 1000.0f * ms / (kRounds * kLayers);
        }
        std::printf("T=%d us per read: bf16 %.1f  bf16+pf %.1f  q8e %.1f  q8e+pf %.1f\n", T, us[0], us[1], us[2], us[3]);
    }
    return bad ? 1 : 0;
}

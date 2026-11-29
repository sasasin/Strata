// The engine's fused combine + hyper-connection write + next norm (strata::prefill::gr_combine_write_norm_rs) on synthetic
// data, timed, for ATT: T tokens, 10 routed FP16 expert rows each (gathered at random slots), the inject partial sums on.
#include "strata/prefill/kernels.hpp"
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <random>
int main(int argc, char** argv) {
    const int64_t T = argc > 1 ? atoll(argv[1]) : 8192, N = 2560, HC = 4, KU = 10, D = N * HC;
    const int reps = argc > 2 ? atoi(argv[2]) : 20;
    float *R, *w, *shared, *sg, *inj, *wn, *rs, *ip; uint16_t *Dm, *xn, *wi; int32_t* slot;
    // HCW_CARVE=GiB: one block of that size, the buffers carved from its end with 256-byte rounding (the prompt path's
    // buffers sit in the lent expert-cache slots, the last of one large cudaMalloc)
    const char* cv = std::getenv("HCW_CARVE");
    if (cv) {
        const size_t big = (size_t) (atof(cv) * 1073741824.0);
        uint8_t* base = nullptr;
        if (hipMalloc(&base, big) != hipSuccess) { std::printf("carve alloc failed\n"); return 1; }
        size_t need = 0;
        auto sz = [](size_t b) { return (b + 256 + 255) & ~(size_t) 255; };
        const size_t parts[] = {(size_t) (T * D * 4), (size_t) (T * KU * N * 2), (size_t) (T * KU * 4), (size_t) (T * KU * 4), (size_t) (T * N * 4),
                                (size_t) (T * 4), (size_t) (T * HC * 4), (size_t) (HC * N * 4), (size_t) (T * HC * 4), (size_t) (T * D * 2),
                                (size_t) (HC * D * 2), (size_t) (T * HC * HC * 4)};
        for (size_t p : parts) need += sz(p);
        uint8_t* at = base + big - need;
        void** dst[] = {(void**) &R, (void**) &Dm, (void**) &slot, (void**) &w, (void**) &shared, (void**) &sg, (void**) &inj, (void**) &wn,
                        (void**) &rs, (void**) &xn, (void**) &wi, (void**) &ip};
        for (int i = 0; i < 12; ++i) { *dst[i] = at; at += sz(parts[i]); }
    } else {
    hipMalloc(&R, T * D * 4); hipMalloc(&Dm, T * KU * N * 2); hipMalloc(&slot, T * KU * 4); hipMalloc(&w, T * KU * 4);
    hipMalloc(&shared, T * N * 4); hipMalloc(&sg, T * 4); hipMalloc(&inj, T * HC * 4); hipMalloc(&wn, HC * N * 4);
    hipMalloc(&rs, T * HC * 4); hipMalloc(&xn, T * D * 2); hipMalloc(&wi, HC * D * 2); hipMalloc(&ip, T * HC * HC * 4);
    }
    hipMemset(R, 0, T * D * 4); hipMemset(Dm, 0x3c, T * KU * N * 2); hipMemset(w, 0, T * KU * 4); hipMemset(shared, 0, T * N * 4);
    hipMemset(sg, 0, T * 4); hipMemset(inj, 0, T * HC * 4); hipMemset(wn, 0, HC * N * 4); hipMemset(wi, 0, HC * D * 2);
    std::vector<int32_t> h(T * KU);
    for (int64_t i = 0; i < T * KU; ++i) h[i] = (int32_t) i;
    std::shuffle(h.begin(), h.end(), std::mt19937(1));   // the routed rows sit where their experts' groups put them
    hipMemcpy(slot, h.data(), h.size() * 4, hipMemcpyHostToDevice);
    auto run = [&] {
        if (!strata::prefill::gr_combine_write_norm_rs(R, Dm, slot, w, shared, sg, inj, HC, wn, 1e-6f, rs, xn, T, nullptr,
                                                       nullptr, D, true, wi, ip)) { std::printf("refused\n"); std::exit(1); }
    };
    run(); hipDeviceSynchronize();
    hipEvent_t e0, e1; hipEventCreate(&e0); hipEventCreate(&e1);
    hipEventRecord(e0); for (int r = 0; r < reps; ++r) run(); hipEventRecord(e1); hipEventSynchronize(e1);
    float ms = 0; hipEventElapsedTime(&ms, e0, e1);
    const double bytes = (double) T * (2 * D * 4 + D * 2 + KU * N * 2 + N * 4);
    std::printf("T %lld: %.3f ms a call, %.0f GB/s (%.1f MB a call)\n", (long long) T, ms / reps, bytes * reps / (ms * 1e6), bytes / 1e6);
}

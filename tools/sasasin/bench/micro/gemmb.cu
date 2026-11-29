// The prompt's FP16 GEMMs (Y[T,N] fp32 = X[T,K] . W[N,K]^T): hipBLASLt (strata::prefill::Gemm::f16, the engine's path)
// against candidate gfx12 WMMA kernels, per shape: TFLOPS, and the largest difference against hipBLASLt.
#include "strata/prefill/gemm.hpp"
#include "wmma_gemm.h"
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <random>

typedef _Float16 h8 __attribute__((ext_vector_type(8)));
typedef float f8 __attribute__((ext_vector_type(8)));

// ---- v1: 128 x 256 block, BK 32, LDS double buffer (one barrier a k-tile), 8 waves of 64 x 64 (4 x 4 WMMAs), the next
// tile in registers while this one is multiplied; grouped tile order (GM row tiles sweep the column tiles)
typedef short s8v __attribute__((ext_vector_type(8)));
template <bool BF> struct Frag;
template <> struct Frag<false> { typedef h8 T; static __device__ __forceinline__ f8 mma(T a, T b, f8 c) { return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c); } };
template <> struct Frag<true> { typedef s8v T; static __device__ __forceinline__ f8 mma(T a, T b, f8 c) { return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c); } };
template <int BM, int BN, int BK, int GM, int ST = 2, int MINB = 1, int FP = 0, bool BF = false, int WGM = 2>
__global__ void __launch_bounds__(256, MINB) g12_v1(const _Float16* __restrict__ X, const _Float16* __restrict__ W, float* __restrict__ Y,
                                              int M, int N, int K, int ldy) {
    constexpr int LDK = BK + 8;
    constexpr int WM = BM / WGM, WN = BN / (8 / WGM), TM = WM / 16, TN = WN / 16;
    typedef typename Frag<BF>::T FT;
    constexpr int A_V = BM * BK / 8 / 256, B_V = BN * BK / 8 / 256;   // uint4 loads a thread a tile
    __shared__ __align__(16) _Float16 sA[ST][BM][LDK];
    __shared__ __align__(16) _Float16 sB[ST][BN][LDK];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, l16 = lane & 15, g = lane >> 4;
    const int wm = wave % WGM, wn = wave / WGM;
    const int num_m = (M + BM - 1) / BM, num_n = (N + BN - 1) / BN, b = blockIdx.x;
    const int group = b / (GM * num_n), first_m = group * GM, gsize = min(GM, num_m - first_m);
    const int m0 = (first_m + (b % (GM * num_n)) % gsize) * BM, n0 = ((b % (GM * num_n)) / gsize) * BN;
    constexpr int CPR = BK / 8;                       // uint4 chunks a row
    static_assert(A_V <= 4 && B_V <= 8, "named staging registers");
    // named staging registers (arrays of them went to scratch, as on gfx11)
    uint4 ra0, ra1, ra2, ra3, rb0, rb1, rb2, rb3, rb4, rb5, rb6, rb7;
#define G12_LA(i, v) if constexpr (A_V > i) { const int c = tid + i * 256, r = c / CPR, q = c % CPR; v = *reinterpret_cast<const uint4*>(X + (size_t) min(m0 + r, M - 1) * K + (k0_) + 8 * q); }
#define G12_LB(i, v) if constexpr (B_V > i) { const int c = tid + i * 256, r = c / CPR, q = c % CPR; v = *reinterpret_cast<const uint4*>(W + (size_t) min(n0 + r, N - 1) * K + (k0_) + 8 * q); }
#define G12_SA(i, v) if constexpr (A_V > i) { const int c = tid + i * 256; *reinterpret_cast<uint4*>(&sA[s_][c / CPR][8 * (c % CPR)]) = v; }
#define G12_SB(i, v) if constexpr (B_V > i) { const int c = tid + i * 256; *reinterpret_cast<uint4*>(&sB[s_][c / CPR][8 * (c % CPR)]) = v; }
#define G12_LOAD(k0) { const int k0_ = (k0); G12_LA(0, ra0) G12_LA(1, ra1) G12_LA(2, ra2) G12_LA(3, ra3) \
    G12_LB(0, rb0) G12_LB(1, rb1) G12_LB(2, rb2) G12_LB(3, rb3) G12_LB(4, rb4) G12_LB(5, rb5) G12_LB(6, rb6) G12_LB(7, rb7) }
#define G12_STORE(s) { const int s_ = (s); G12_SA(0, ra0) G12_SA(1, ra1) G12_SA(2, ra2) G12_SA(3, ra3) \
    G12_SB(0, rb0) G12_SB(1, rb1) G12_SB(2, rb2) G12_SB(3, rb3) G12_SB(4, rb4) G12_SB(5, rb5) G12_SB(6, rb6) G12_SB(7, rb7) }
    f8 acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = f8{0, 0, 0, 0, 0, 0, 0, 0};
    G12_LOAD(0)
    G12_STORE(0)
    __syncthreads();
    int cur = 0;
    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool more = k0 + BK < K;
        if (more) { G12_LOAD(k0 + BK) }
        if constexpr (FP) {
            FT a[2][TM], bb[2][TN];
#pragma unroll
            for (int i = 0; i < TM; ++i) a[0][i] = *reinterpret_cast<const FT*>(&sA[cur][WM * wm + 16 * i + l16][8 * g]);
#pragma unroll
            for (int j = 0; j < TN; ++j) bb[0][j] = *reinterpret_cast<const FT*>(&sB[cur][WN * wn + 16 * j + l16][8 * g]);
#pragma unroll
            for (int st = 0; st < BK / 16; ++st) {
                const int p = st & 1;
                if (st + 1 < BK / 16) {
#pragma unroll
                    for (int i = 0; i < TM; ++i) a[p ^ 1][i] = *reinterpret_cast<const FT*>(&sA[cur][WM * wm + 16 * i + l16][16 * (st + 1) + 8 * g]);
#pragma unroll
                    for (int j = 0; j < TN; ++j) bb[p ^ 1][j] = *reinterpret_cast<const FT*>(&sB[cur][WN * wn + 16 * j + l16][16 * (st + 1) + 8 * g]);
                }
#pragma unroll
                for (int i = 0; i < TM; ++i)
#pragma unroll
                    for (int j = 0; j < TN; ++j) acc[i][j] = Frag<BF>::mma(a[p][i], bb[p][j], acc[i][j]);
            }
        } else
#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            FT a[TM], bb[TN];
#pragma unroll
            for (int i = 0; i < TM; ++i) a[i] = *reinterpret_cast<const FT*>(&sA[cur][WM * wm + 16 * i + l16][ks + 8 * g]);
#pragma unroll
            for (int j = 0; j < TN; ++j) bb[j] = *reinterpret_cast<const FT*>(&sB[cur][WN * wn + 16 * j + l16][ks + 8 * g]);
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) acc[i][j] = Frag<BF>::mma(a[i], bb[j], acc[i][j]);
        }
        if constexpr (ST == 2) {
            if (more) { G12_STORE(cur ^ 1) __syncthreads(); cur ^= 1; }
        } else {
            if (more) { __syncthreads(); G12_STORE(0) __syncthreads(); }
        }
    }
#undef G12_LOAD
#undef G12_STORE
#undef G12_LA
#undef G12_LB
#undef G12_SA
#undef G12_SB
    // D[row = 8 g + e][col = l16] of each 16 x 16 tile
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int n = n0 + WN * wn + 16 * j + l16;
            if (n >= N) continue;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int m = m0 + WM * wm + 16 * i + 8 * g + e;
                if (m < M) Y[(size_t) m * ldy + n] = acc[i][j][e];
            }
        }
}

struct Buf { void* p = nullptr; Buf(size_t n) { hipMalloc(&p, n); } ~Buf() { hipFree(p); } };
static hipEvent_t e0, e1;
template <typename F> static float timeit(F f, int reps) {
    f(); hipDeviceSynchronize();
    hipEventRecord(e0); for (int r = 0; r < reps; ++r) f(); hipEventRecord(e1); hipEventSynchronize(e1);
    float ms = 0; hipEventElapsedTime(&ms, e0, e1); return ms / reps;
}
int main(int argc, char** argv) {
    hipEventCreate(&e0); hipEventCreate(&e1);
    struct Sh { int T, N, K; bool bf; };
    std::vector<Sh> shapes = {{8985, 512, 2560, false}, {8985, 640, 2560, false}, {8985, 2560, 640, false}, {8985, 2560, 2560, false},
                              {8985, 2560, 6144, false}, {8985, 12288, 2560, false},
                              {8985, 10240, 320, true}, {8985, 320, 10240, true}, {8985, 512, 2560, true}, {8985, 128, 2560, true},
                              {8985, 2560, 2560, true}, {8985, 10240, 2560, true}};
    const char* only = std::getenv("GB_ONLY");
    hipStream_t st; hipStreamCreate(&st);
    strata::prefill::Gemm gm; std::string err;
    if (!gm.init(st, (int64_t) 12288 * 10240, err)) { printf("init: %s\n", err.c_str()); return 1; }
    for (const Sh& s : shapes) {
        if (only && std::atoi(only) != s.N * 100000 + s.K) continue;
        const int T = s.T, N = s.N, K = s.K;
        Buf X((size_t) T * K * 2), W((size_t) N * K * 2), Y0((size_t) T * N * 4), Y1((size_t) T * N * 4);
        std::vector<uint16_t> hx((size_t) T * K), hw((size_t) N * K);
        std::mt19937 rng(7); std::normal_distribution<float> nd(0.f, 1.f);
        auto enc = [&](float v) -> uint16_t {
            if (s.bf) { uint32_t u; std::memcpy(&u, &v, 4); return (uint16_t) (u >> 16); }
            _Float16 h = (_Float16) v; uint16_t u; std::memcpy(&u, &h, 2); return u; };
        for (auto& v : hx) v = enc(nd(rng));
        for (auto& v : hw) v = enc(nd(rng) * 0.05f);
        hipMemcpy(X.p, hx.data(), hx.size() * 2, hipMemcpyHostToDevice);
        hipMemcpy(W.p, hw.data(), hw.size() * 2, hipMemcpyHostToDevice);
        const double gf = 2.0 * T * N * K / 1e9;
        const uint16_t* x = (const uint16_t*) X.p; const uint16_t* w = (const uint16_t*) W.p;
        auto blt = [&] { if (s.bf) gm.bf16(x, w, (float*) Y0.p, T, N, K, N, 0.f, 0, false); else gm.f16(x, w, (float*) Y0.p, T, N, K, N, 0.f); };
        float t_blt = 1e9; for (int r = 0; r < 3; ++r) t_blt = std::min(t_blt, timeit(blt, 20));
        std::vector<float> ref((size_t) T * N), got((size_t) T * N);
        hipMemcpy(ref.data(), Y0.p, ref.size() * 4, hipMemcpyDeviceToHost);
        auto check = [&](const char* name, float t) {
            hipMemcpy(got.data(), Y1.p, got.size() * 4, hipMemcpyDeviceToHost);
            double md = 0, mx = 0;
            for (size_t i = 0; i < got.size(); i += 97) { md = std::max(md, (double) std::fabs(got[i] - ref[i])); mx = std::max(mx, (double) std::fabs(ref[i])); }
            printf("  %-26s %7.3f ms %6.1f TFLOPS %5.2fx  diff %.1e\n", name, t, gf / t, t_blt / t, md / mx);
        };
        printf("%s T %d N %d K %d (%.1f GFLOP): hipBLASLt %.3f ms %.1f TFLOPS\n", s.bf ? "bf16" : "f16", T, N, K, gf, t_blt, gf / t_blt);
        auto run = [&](auto kern, int bm, int bn, int bk, const char* name) {
            if (K % bk) return;
            const unsigned grid = (unsigned) (((T + bm - 1) / bm) * ((N + bn - 1) / bn));
            hipMemset(Y1.p, 0, (size_t) T * N * 4);
            float tt = 1e9;
            for (int r = 0; r < 3; ++r) tt = std::min(tt, timeit([&] { kern<<<grid, 256, 0, st>>>((const _Float16*) X.p, (const _Float16*) W.p, (float*) Y1.p, T, N, K, N); }, 20));
            check(name, tt);
        };
        if (!s.bf) {
            run(g12_v1<128, 256, 64, 8, 1, 1, 1>, 128, 256, 64, "128x256 BK64 x1 FP");
            run(g12_v1<128, 128, 32, 8, 1, 2, 1>, 128, 128, 32, "128x128 BK32 x1 FP");
            run(g12_v1<128, 128, 64, 8, 1, 2, 1>, 128, 128, 64, "128x128 BK64 x1 FP");
            run(g12_v1<128, 128, 32, 8, 1, 2, 1, false, 4>, 128, 128, 32, "128x128 BK32 x1 FP w4x2");
            run(g12_v1<128, 64, 32, 8, 1, 2, 1, false, 4>, 128, 64, 32, "128x64 BK32 x1 FP w4x2");
            run(g12_v1<256, 64, 32, 8, 1, 2, 1, false, 4>, 256, 64, 32, "256x64 BK32 x1 FP w4x2");
        } else {
            run(g12_v1<128, 256, 64, 8, 1, 1, 1, true>, 128, 256, 64, "128x256 BK64 x1 FP");
            run(g12_v1<128, 128, 32, 8, 1, 2, 1, true>, 128, 128, 32, "128x128 BK32 x1 FP");
            run(g12_v1<128, 128, 64, 8, 1, 2, 1, true>, 128, 128, 64, "128x128 BK64 x1 FP");
            run(g12_v1<128, 128, 32, 8, 1, 2, 1, true, 4>, 128, 128, 32, "128x128 BK32 x1 FP w4x2");
            run(g12_v1<128, 64, 32, 8, 1, 2, 1, true, 4>, 128, 64, 32, "128x64 BK32 x1 FP w4x2");
            run(g12_v1<256, 64, 32, 8, 1, 2, 1, true, 4>, 256, 64, 32, "256x64 BK32 x1 FP w4x2");
            run(g12_v1<128, 64, 64, 8, 1, 2, 1, true, 4>, 128, 64, 64, "128x64 BK64 x1 FP w4x2");
        }
    }
}

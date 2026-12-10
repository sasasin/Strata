#include <mutex>
// src/prefill/gemm.cu - see include/strata/prefill/gemm.hpp.
#include "strata/prefill/gemm.hpp"
#include "strata/kernels/dequant_bf16.hpp"
#include "strata/core/arch_defaults.hpp"   // prompt_f16_resolve (inline)
#include "strata/core/emulate.hpp"
#if defined(STRATA_PREFILL_MMQ) && defined(__HIPCC__)
#include "strata/prefill/mmq_ids_margin.hpp"
#include "strata/prefill/moe_mmq.hpp"
#endif

#ifdef STRATA_USE_HIP
#include "wmma_gemm.h"
#include "strata/kernels/fused_gr.hpp"
#endif

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#if !defined(__HIPCC__)
#include "strata/prefill/dense_fp4_tc.hpp"
#endif
#if !defined(__HIPCC__) && defined(STRATA_CUBLASLT_MXFP8)
#include "gemm_mxfp8.cuh"
#endif

#include <algorithm>
#include <atomic>

#if defined(__HIPCC__) && defined(STRATA_HIPBLASLT_AVAILABLE)
// The HIP compatibility shim maps CUDA shuffle spellings to Strata helpers.
// hipBLASLt's public headers declare native HIP shuffle functions, so keep
// those declarations from being macro-expanded in this translation unit.
#undef __shfl_xor_sync
#undef __shfl_down_sync
#undef __shfl_up_sync
#undef __shfl_sync
#undef __ballot_sync
#endif

#include <algorithm>
#include <cctype>
#include <initializer_list>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>

#if defined(__HIPCC__) && defined(STRATA_HIPBLASLT_AVAILABLE)
#include "hipblaslt_tuning.hpp"
#include <filesystem>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif
#include <hip/hip_runtime_api.h>
#include <hip/hip_fp8.h>
#include <hipblaslt/hipblaslt.h>
#include <hipblaslt/hipblaslt-ext.hpp>
#include "strata/kernels/gfx_arch.hpp"
#include <map>
#include <set>
#include <tuple>
#endif
#if defined(__HIPCC__) && defined(STRATA_ROCBLAS_AVAILABLE)
#include "rocblas_tuning.hpp"
#include "strata/core/amd_community.hpp"
#include <hip/hip_runtime_api.h>
#include <rocblas/rocblas.h>
#include <filesystem>
#include <map>
#include <string>
#include <system_error>
#include <tuple>
#endif

#if defined(__HIPCC__)
#include <hip/hip_fp16.h>
#endif

namespace strata::prefill {
namespace {
#if defined(__HIPCC__)
// STRATA_F16_RANGE (gemm_set_f16_range): the largest |value| and the count beyond 65504 / non-finite, for the BF16
// weights converted to FP16 (slot 0, bf16_to_f16_rows) and the FP16 GEMM outputs widened (slot 1, widen_rows_f16 -
// an output rocBLAS wrote as FP16 is Inf there, not saturated).  As the activation counter in kernels.cu.
__device__ int g_f16_range_on_g = 0;
__device__ unsigned g_f16_range_max_g[2] = {0, 0};
__device__ unsigned long long g_f16_range_over_g[2] = {0, 0};
__device__ __forceinline__ void f16_range_note_g(int k, float f) {
    const float a = fabsf(f);
    const unsigned bits = __float_as_uint(a);
    if (bits > g_f16_range_max_g[k]) atomicMax(&g_f16_range_max_g[k], bits);
    if (a > 65504.0f || isnan(f)) atomicAdd(&g_f16_range_over_g[k], 1ull);
}
// Y's rows, written by an FP16-out GEMM as FP16 at the start of each FP32 row (ldc = 2 ldy halves), widened in place.
// Float c overwrites halves 2c and 2c+1, so a row is walked from its end in blocks: a block's halves are read into
// registers, the block syncs, then writes its floats - which only cover halves of blocks already read.
// STRATA_DBG_NAN: the FP16 outputs that are not finite (an FP32-accumulated sum past 65504 becomes inf in FP16).
__device__ unsigned long long g_f16_nonfinite = 0;
__global__ void widen_rows_f16(float* __restrict__ Y, int64_t n, int64_t ldy, int count_nonfinite) {
    float* y = Y + (int64_t) blockIdx.x * ldy;
    const __half* h = reinterpret_cast<const __half*>(y);
    const int64_t nb = (n + blockDim.x - 1) / blockDim.x;
    for (int64_t b = nb - 1; b >= 0; --b) {
        const int64_t c = b * blockDim.x + threadIdx.x;
        const float v = c < n ? __half2float(h[c]) : 0.0f;
        if (count_nonfinite && c < n && !isfinite(v)) atomicAdd(&g_f16_nonfinite, 1ull);
        if (c < n && g_f16_range_on_g) f16_range_note_g(1, v);
        __syncthreads();
        if (c < n) y[c] = v;
        __syncthreads();
    }
}
// BF16 weight rows -> FP16, saturated (bench/results/2026-10-04-rdna2-fp16-prompt: none leaves FP16's range)
__global__ void bf16_to_f16_rows(const uint16_t* __restrict__ s, __half* __restrict__ d, int64_t n) {
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const float f = __uint_as_float((uint32_t) s[i] << 16);
        if (g_f16_range_on_g) f16_range_note_g(0, f);
        d[i] = __float2half(isnan(f) ? f : fminf(fmaxf(f, -65504.0f), 65504.0f));   // as hf_sat: a NaN stays NaN
    }
}
#endif
}  // namespace

void gemm_set_f16_range(bool on) {
#if defined(__HIPCC__)
    const int v = on ? 1 : 0;
    if (cudaMemcpyToSymbol(g_f16_range_on_g, &v, sizeof v) != cudaSuccess) {
        std::fprintf(stderr, "prefill gemm: setting the FP16 range check failed: %s\n", cudaGetErrorString(cudaGetLastError()));
        std::exit(1);
    }
#else
    (void) on;
#endif
}
bool gemm_f16_range_read(float max_abs[2], unsigned long long over[2], bool reset) {
#if defined(__HIPCC__)
    unsigned bits[2] = {0, 0}; unsigned long long o[2] = {0, 0};
    if (cudaMemcpyFromSymbol(bits, g_f16_range_max_g, sizeof bits) != cudaSuccess ||
        cudaMemcpyFromSymbol(o, g_f16_range_over_g, sizeof o) != cudaSuccess) { cudaGetLastError(); return false; }
    for (int k = 0; k < 2; ++k) { union { unsigned u; float f; } c; c.u = bits[k]; max_abs[k] = c.f; over[k] = o[k]; }
    if (reset) {
        const unsigned z[2] = {0, 0}; const unsigned long long zz[2] = {0, 0};
        cudaMemcpyToSymbol(g_f16_range_max_g, z, sizeof z); cudaMemcpyToSymbol(g_f16_range_over_g, zz, sizeof zz);
    }
    return true;
#else
    (void) max_abs; (void) over; (void) reset;
    return false;
#endif
}

namespace {

void ck(cublasStatus_t s, const char* what) {
    if (s != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "prefill gemm: %s: cuBLAS status %d\n", what, (int) s);
        std::exit(1);
    }
}

// #247/#325: on Windows (seen on gfx1201), hipBLAS can return success with the correct BF16/FP16 product for some
// shapes (hc up once T >= 96, the router) and still leave hipErrorInvalidValue set, which the next kernel's error
// check turns into an exit. The multiply has finished, so that one stale error is cleared after a GEMM that succeeded;
// any other error still stops the engine. Windows only: on Linux a stale hipErrorInvalidValue is a real error from
// an earlier call and keeps being reported. A no-op everywhere else (CUDA compiles none of it).
#if defined(__HIPCC__) && defined(_WIN32)
void absorb_hipblas_sticky(const char* what) {
    const hipError_t sticky = hipGetLastError();
    if (sticky == hipSuccess || sticky == hipErrorInvalidValue) return;
    std::fprintf(stderr, "prefill gemm: %s left %s\n", what, hipGetErrorString(sticky));
    std::exit(1);
}
#define STRATA_ABSORB_HIPBLAS_STICKY(what) absorb_hipblas_sticky(what)
#else
#define STRATA_ABSORB_HIPBLAS_STICKY(what) ((void) 0)
#endif

// A setup call whose failure the engine survives (the handle keeps its defaults), as before #240 - but said.
void note(cublasStatus_t s, const char* what) {
    if (s != CUBLAS_STATUS_SUCCESS) std::fprintf(stderr, "prefill gemm: %s: cuBLAS status %d (continuing)\n", what, (int) s);
}

#if defined(__HIPCC__) && defined(STRATA_HIPBLASLT_AVAILABLE)
struct HipLtCallKey {
    strata::prefill::hipblaslt::InputType type;
    int t;
    int n;
    int k;
    int ldy;
    uint32_t beta_bits;

    bool operator<(const HipLtCallKey& other) const {
        return std::tie(type, n, k, ldy, t, beta_bits) <
               std::tie(other.type, other.n, other.k, other.ldy, other.t, other.beta_bits);
    }
};

struct HipLtCachedAlgo {
    bool supported = false;
    hipblasLtMatmulAlgo_t algo{};
    size_t workspace_bytes = 0;
};

struct HipLtState {
    hipblasLtHandle_t handle = nullptr;
    void* workspace = nullptr;
    size_t workspace_bytes = 0;
    bool is_gfx12 = false;
    strata::prefill::hipblaslt::TuningTable table;
    std::map<HipLtCallKey, HipLtCachedAlgo> cache;
    std::map<std::tuple<int, int, int, int, uint32_t>, HipLtCachedAlgo> fp8_cache;
    uint8_t* fp8_a = nullptr;
    size_t fp8_a_bytes = 0;
    uint8_t* fp8_b = nullptr;
    size_t fp8_b_bytes = 0;
    uint32_t* fp8_meta = nullptr;   // [0]=amax_a_u32, [1]=amax_b_u32, [2]=scale_a_f32, [3]=scale_b_f32
    float* fp8_sa_vec = nullptr;    // per-row weight scales [N] for OUTER_VEC_32F
    size_t fp8_sa_cap = 0;
    float* fp8_sb_vec = nullptr;    // per-token activation scales [T] for OUTER_VEC_32F
    size_t fp8_sb_cap = 0;
    uint64_t lt_launches = 0;
    uint64_t fp8_launches = 0;
    uint64_t fallbacks = 0;
    std::set<std::tuple<strata::prefill::hipblaslt::InputType, int, int, int, int>> fallback_shapes;

    ~HipLtState() {
        if (std::getenv("STRATA_HIPBLASLT_VERBOSE")) {
            std::fprintf(stderr, "prefill gemm: hipBLASLt summary launches=%llu fp8=%llu fallbacks=%llu unique_fallback_shapes=%zu\n",
                         (unsigned long long) lt_launches, (unsigned long long) fp8_launches,
                         (unsigned long long) fallbacks, fallback_shapes.size());
            for (const auto& shape : fallback_shapes) {
                const auto type = std::get<0>(shape);
                std::fprintf(stderr, "prefill gemm: fallback shape dtype=%s T=%d N=%d K=%d ldy=%d\n",
                             type == strata::prefill::hipblaslt::InputType::bf16 ? "bf16" : "f16",
                             std::get<1>(shape), std::get<2>(shape), std::get<3>(shape), std::get<4>(shape));
            }
        }
        if (fp8_a) (void) hipFree(fp8_a);
        if (fp8_b) (void) hipFree(fp8_b);
        if (fp8_meta) (void) hipFree(fp8_meta);
        if (fp8_sa_vec) (void) hipFree(fp8_sa_vec);
        if (fp8_sb_vec) (void) hipFree(fp8_sb_vec);
        if (handle) hipblasLtDestroy(handle);
    }
};

// sasasin-rdna4: vectorized FP8 E4M3 quantization for gfx1201 hipBLASLt (312-347 TFLOPS vs 175 TFLOPS FP16/BF16).
template <bool IS_BF16>
__device__ __forceinline__ float fp8_u16_to_f32(uint16_t u) {
    if constexpr (IS_BF16) return __uint_as_float((uint32_t) u << 16);
    else return __half2float(__ushort_as_half(u));
}

template <bool IS_BF16>
__global__ void __launch_bounds__(256) fp8_amax_16_kernel(
    const uint16_t* __restrict__ src, int64_t rows, int64_t cols, int64_t ld, uint32_t* __restrict__ amax_u) {
    float mx = 0.0f;
    const int64_t tid = (int64_t) blockIdx.x * 256 + threadIdx.x;
    const int64_t stride = (int64_t) gridDim.x * 256;
    const int64_t c8 = cols >> 3;
    if (ld == cols && ((reinterpret_cast<uintptr_t>(src) & 15u) == 0)) {
        const uint4* p = reinterpret_cast<const uint4*>(src);
        const int64_t n8 = (rows * cols) >> 3;
        for (int64_t i = tid; i < n8; i += stride) {
            const uint4 v = p[i];
            mx = fmaxf(mx, fabsf(fp8_u16_to_f32<IS_BF16>((uint16_t) v.x)));
            mx = fmaxf(mx, fabsf(fp8_u16_to_f32<IS_BF16>((uint16_t) (v.x >> 16))));
            mx = fmaxf(mx, fabsf(fp8_u16_to_f32<IS_BF16>((uint16_t) v.y)));
            mx = fmaxf(mx, fabsf(fp8_u16_to_f32<IS_BF16>((uint16_t) (v.y >> 16))));
            mx = fmaxf(mx, fabsf(fp8_u16_to_f32<IS_BF16>((uint16_t) v.z)));
            mx = fmaxf(mx, fabsf(fp8_u16_to_f32<IS_BF16>((uint16_t) (v.z >> 16))));
            mx = fmaxf(mx, fabsf(fp8_u16_to_f32<IS_BF16>((uint16_t) v.w)));
            mx = fmaxf(mx, fabsf(fp8_u16_to_f32<IS_BF16>((uint16_t) (v.w >> 16))));
        }
    } else {
        const int64_t total8 = rows * c8;
        for (int64_t i = tid; i < total8; i += stride) {
            const int64_t r = i / c8, col = (i - r * c8) << 3;
            const uint4 v = *reinterpret_cast<const uint4*>(src + r * ld + col);
            mx = fmaxf(mx, fabsf(fp8_u16_to_f32<IS_BF16>((uint16_t) v.x)));
            mx = fmaxf(mx, fabsf(fp8_u16_to_f32<IS_BF16>((uint16_t) (v.x >> 16))));
            mx = fmaxf(mx, fabsf(fp8_u16_to_f32<IS_BF16>((uint16_t) v.y)));
            mx = fmaxf(mx, fabsf(fp8_u16_to_f32<IS_BF16>((uint16_t) (v.y >> 16))));
            mx = fmaxf(mx, fabsf(fp8_u16_to_f32<IS_BF16>((uint16_t) v.z)));
            mx = fmaxf(mx, fabsf(fp8_u16_to_f32<IS_BF16>((uint16_t) (v.z >> 16))));
            mx = fmaxf(mx, fabsf(fp8_u16_to_f32<IS_BF16>((uint16_t) v.w)));
            mx = fmaxf(mx, fabsf(fp8_u16_to_f32<IS_BF16>((uint16_t) (v.w >> 16))));
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 32));
    __shared__ float smx[8];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) smx[warp] = mx;
    __syncthreads();
    if (warp == 0) {
        float b = lane < 8 ? smx[lane] : 0.0f;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) b = fmaxf(b, __shfl_xor(b, o, 32));
        if (lane == 0 && isfinite(b) && b > 0.0f) atomicMax(amax_u, __float_as_uint(b));
    }
}

template <bool IS_BF16>
__global__ void __launch_bounds__(256) fp8_quant_16_kernel(
    const uint16_t* __restrict__ src, int64_t rows, int64_t cols, int64_t ld,
    const uint32_t* __restrict__ amax_u, float* __restrict__ scale_out, uint8_t* __restrict__ dst) {
    const float amax = __uint_as_float(*amax_u);
    const float scale = fmaxf(amax * (1.0f / 448.0f), 1e-12f);
    const float inv = 1.0f / scale;
    if (blockIdx.x == 0 && threadIdx.x == 0) *scale_out = scale;
    const int64_t tid = (int64_t) blockIdx.x * 256 + threadIdx.x;
    const int64_t stride = (int64_t) gridDim.x * 256;
    const int64_t c8 = cols >> 3;
    const int64_t total8 = rows * c8;
    uint2* dst2 = reinterpret_cast<uint2*>(dst);
    auto pack8 = [&](const uint4& v) -> uint2 {
        const uint8_t b0 = __hip_fp8_e4m3(fp8_u16_to_f32<IS_BF16>((uint16_t) v.x) * inv).__x;
        const uint8_t b1 = __hip_fp8_e4m3(fp8_u16_to_f32<IS_BF16>((uint16_t) (v.x >> 16)) * inv).__x;
        const uint8_t b2 = __hip_fp8_e4m3(fp8_u16_to_f32<IS_BF16>((uint16_t) v.y) * inv).__x;
        const uint8_t b3 = __hip_fp8_e4m3(fp8_u16_to_f32<IS_BF16>((uint16_t) (v.y >> 16)) * inv).__x;
        const uint8_t b4 = __hip_fp8_e4m3(fp8_u16_to_f32<IS_BF16>((uint16_t) v.z) * inv).__x;
        const uint8_t b5 = __hip_fp8_e4m3(fp8_u16_to_f32<IS_BF16>((uint16_t) (v.z >> 16)) * inv).__x;
        const uint8_t b6 = __hip_fp8_e4m3(fp8_u16_to_f32<IS_BF16>((uint16_t) v.w) * inv).__x;
        const uint8_t b7 = __hip_fp8_e4m3(fp8_u16_to_f32<IS_BF16>((uint16_t) (v.w >> 16)) * inv).__x;
        return make_uint2((uint32_t) b0 | ((uint32_t) b1 << 8) | ((uint32_t) b2 << 16) | ((uint32_t) b3 << 24),
                          (uint32_t) b4 | ((uint32_t) b5 << 8) | ((uint32_t) b6 << 16) | ((uint32_t) b7 << 24));
    };
    if (ld == cols && ((reinterpret_cast<uintptr_t>(src) & 15u) == 0)) {
        const uint4* p = reinterpret_cast<const uint4*>(src);
        for (int64_t i = tid; i < total8; i += stride) dst2[i] = pack8(p[i]);
    } else {
        for (int64_t i = tid; i < total8; i += stride) {
            const int64_t r = i / c8, col = (i - r * c8) << 3;
            dst2[i] = pack8(*reinterpret_cast<const uint4*>(src + r * ld + col));
        }
    }
}

template <bool IS_BF16>
__global__ void __launch_bounds__(256) fp8_row_quant_16_kernel(
    const uint16_t* __restrict__ src, int64_t rows, int64_t cols, int64_t ld,
    float* __restrict__ scales_out, uint8_t* __restrict__ dst) {
    const int64_t r = (int64_t) blockIdx.x;
    if (r >= rows) return;
    const uint4* rp = reinterpret_cast<const uint4*>(src + r * ld);
    const int64_t c8 = cols >> 3;
    float mx = 0.0f;
    for (int64_t i = threadIdx.x; i < c8; i += 256) {
        const uint4 v = rp[i];
        mx = fmaxf(mx, fabsf(fp8_u16_to_f32<IS_BF16>((uint16_t) v.x)));
        mx = fmaxf(mx, fabsf(fp8_u16_to_f32<IS_BF16>((uint16_t) (v.x >> 16))));
        mx = fmaxf(mx, fabsf(fp8_u16_to_f32<IS_BF16>((uint16_t) v.y)));
        mx = fmaxf(mx, fabsf(fp8_u16_to_f32<IS_BF16>((uint16_t) (v.y >> 16))));
        mx = fmaxf(mx, fabsf(fp8_u16_to_f32<IS_BF16>((uint16_t) v.z)));
        mx = fmaxf(mx, fabsf(fp8_u16_to_f32<IS_BF16>((uint16_t) (v.z >> 16))));
        mx = fmaxf(mx, fabsf(fp8_u16_to_f32<IS_BF16>((uint16_t) v.w)));
        mx = fmaxf(mx, fabsf(fp8_u16_to_f32<IS_BF16>((uint16_t) (v.w >> 16))));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 32));
    __shared__ float smx[8];
    __shared__ float s_inv;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) smx[warp] = mx;
    __syncthreads();
    if (warp == 0) {
        float b = lane < 8 ? smx[lane] : 0.0f;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) b = fmaxf(b, __shfl_xor(b, o, 32));
        if (lane == 0) {
            const float sc = fmaxf(b * (1.0f / 448.0f), 1e-12f);
            scales_out[r] = sc;
            s_inv = 1.0f / sc;
        }
    }
    __syncthreads();
    const float inv = s_inv;
    uint2* dp = reinterpret_cast<uint2*>(dst + r * cols);
    for (int64_t i = threadIdx.x; i < c8; i += 256) {
        const uint4 v = rp[i];
        const uint8_t b0 = __hip_fp8_e4m3(fp8_u16_to_f32<IS_BF16>((uint16_t) v.x) * inv).__x;
        const uint8_t b1 = __hip_fp8_e4m3(fp8_u16_to_f32<IS_BF16>((uint16_t) (v.x >> 16)) * inv).__x;
        const uint8_t b2 = __hip_fp8_e4m3(fp8_u16_to_f32<IS_BF16>((uint16_t) v.y) * inv).__x;
        const uint8_t b3 = __hip_fp8_e4m3(fp8_u16_to_f32<IS_BF16>((uint16_t) (v.y >> 16)) * inv).__x;
        const uint8_t b4 = __hip_fp8_e4m3(fp8_u16_to_f32<IS_BF16>((uint16_t) v.z) * inv).__x;
        const uint8_t b5 = __hip_fp8_e4m3(fp8_u16_to_f32<IS_BF16>((uint16_t) (v.z >> 16)) * inv).__x;
        const uint8_t b6 = __hip_fp8_e4m3(fp8_u16_to_f32<IS_BF16>((uint16_t) v.w) * inv).__x;
        const uint8_t b7 = __hip_fp8_e4m3(fp8_u16_to_f32<IS_BF16>((uint16_t) (v.w >> 16)) * inv).__x;
        dp[i] = make_uint2((uint32_t) b0 | ((uint32_t) b1 << 8) | ((uint32_t) b2 << 16) | ((uint32_t) b3 << 24),
                           (uint32_t) b4 | ((uint32_t) b5 << 8) | ((uint32_t) b6 << 16) | ((uint32_t) b7 << 24));
    }
}

__global__ void __launch_bounds__(256) widen_rows_bf16_inplace(float* __restrict__ Y, int64_t n, int64_t ldy) {
    float* y = Y + (int64_t) blockIdx.x * ldy;
    const uint16_t* h = reinterpret_cast<const uint16_t*>(y);
    const int64_t nb = (n + 255) >> 8;
    for (int64_t b = nb - 1; b >= 0; --b) {
        const int64_t c = (b << 8) + threadIdx.x;
        const float v = c < n ? __uint_as_float((uint32_t) h[c] << 16) : 0.0f;
        __syncthreads();
        if (c < n) y[c] = v;
        __syncthreads();
    }
}

static bool pf_fp8_gfx12_on() {
    static const int env = [] {
        const char* v = std::getenv("STRATA_PF_FP8_GFX12");
        if (v != nullptr && v[0] != '\0') return v[0] != '0' ? 1 : 0;
        return 0;
    }();
    return env != 0;
}

static bool pf_i8_gfx12_on() {
    static const int env = [] {
        const char* v = std::getenv("STRATA_PF_I8_GFX12");
        if (v != nullptr && v[0] != '\0') return v[0] != '0' ? 1 : 0;
        return 0;
    }();
    return env != 0;
}

// sasasin-rdna4: fast per-row INT8 quantization (7-bit mantissa, 16x finer than FP8 E4M3, 522 GB/s on R9700).
// Uses 2 wave32/row (K <= 2560) or 4 wave32/row (K <= 6144) with single-read register caching and hardware fmed3f.
__device__ __forceinline__ uint32_t i8_pack4(float f0, float f1, float f2, float f3, float inv) {
    const int q0 = __float2int_rn(__builtin_amdgcn_fmed3f(f0 * inv, -127.0f, 127.0f));
    const int q1 = __float2int_rn(__builtin_amdgcn_fmed3f(f1 * inv, -127.0f, 127.0f));
    const int q2 = __float2int_rn(__builtin_amdgcn_fmed3f(f2 * inv, -127.0f, 127.0f));
    const int q3 = __float2int_rn(__builtin_amdgcn_fmed3f(f3 * inv, -127.0f, 127.0f));
    return ((uint32_t) (uint8_t) (int8_t) q0) | (((uint32_t) (uint8_t) (int8_t) q1) << 8) |
           (((uint32_t) (uint8_t) (int8_t) q2) << 16) | (((uint32_t) (uint8_t) (int8_t) q3) << 24);
}

template <bool IS_BF16, int WAVES_PER_ROW, int MAX_REG>
__global__ void __launch_bounds__(256) i8_row_quant_fast_kernel(
    const uint16_t* __restrict__ src, int64_t rows, int64_t cols, int64_t ld,
    float* __restrict__ scales_out, int8_t* __restrict__ dst) {
    constexpr int TPR = WAVES_PER_ROW * 32;
    constexpr int RPB = 256 / TPR;
    const int row_local = (int) threadIdx.x / TPR;
    const int tid_r = (int) threadIdx.x - row_local * TPR;
    const int64_t r = (int64_t) blockIdx.x * RPB + row_local;
    if (r >= rows) return;

    const uint4* rp = reinterpret_cast<const uint4*>(src + r * ld);
    const int64_t c8 = cols >> 3;
    float mx = 0.0f;
    uint4 reg[MAX_REG];
    const bool cached = (c8 <= (int64_t) TPR * MAX_REG);
    auto upd_mx = [&](const uint4& v) {
        if constexpr (!IS_BF16) {
            const float2 f0 = __half22float2(__builtin_bit_cast(__half2, v.x & 0x7FFF7FFFu));
            const float2 f1 = __half22float2(__builtin_bit_cast(__half2, v.y & 0x7FFF7FFFu));
            const float2 f2 = __half22float2(__builtin_bit_cast(__half2, v.z & 0x7FFF7FFFu));
            const float2 f3 = __half22float2(__builtin_bit_cast(__half2, v.w & 0x7FFF7FFFu));
            mx = fmaxf(mx, fmaxf(fmaxf(f0.x, f0.y), fmaxf(f1.x, f1.y)));
            mx = fmaxf(mx, fmaxf(fmaxf(f2.x, f2.y), fmaxf(f3.x, f3.y)));
        } else {
            mx = fmaxf(mx, fmaxf(fabsf(fp8_u16_to_f32<true>((uint16_t) v.x)), fabsf(fp8_u16_to_f32<true>((uint16_t) (v.x >> 16)))));
            mx = fmaxf(mx, fmaxf(fabsf(fp8_u16_to_f32<true>((uint16_t) v.y)), fabsf(fp8_u16_to_f32<true>((uint16_t) (v.y >> 16)))));
            mx = fmaxf(mx, fmaxf(fabsf(fp8_u16_to_f32<true>((uint16_t) v.z)), fabsf(fp8_u16_to_f32<true>((uint16_t) (v.z >> 16)))));
            mx = fmaxf(mx, fmaxf(fabsf(fp8_u16_to_f32<true>((uint16_t) v.w)), fabsf(fp8_u16_to_f32<true>((uint16_t) (v.w >> 16)))));
        }
    };
    if (cached) {
#pragma unroll
        for (int j = 0; j < MAX_REG; ++j) {
            const int64_t i = (int64_t) tid_r + (int64_t) j * TPR;
            if (i < c8) { reg[j] = rp[i]; upd_mx(reg[j]); }
        }
    } else {
        for (int64_t i = tid_r; i < c8; i += TPR) upd_mx(rp[i]);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 32));
    __shared__ float smx[RPB][WAVES_PER_ROW];
    const int w_in_r = tid_r >> 5;
    if ((tid_r & 31) == 0) smx[row_local][w_in_r] = mx;
    __syncthreads();
    float b = smx[row_local][0];
#pragma unroll
    for (int w = 1; w < WAVES_PER_ROW; ++w) b = fmaxf(b, smx[row_local][w]);
    const float sc_val = fmaxf(b * (1.0f / 127.0f), 1e-12f);
    if (tid_r == 0) scales_out[r] = sc_val;
    const float inv = 1.0f / sc_val;
    uint2* dp = reinterpret_cast<uint2*>(dst + r * cols);
    auto pack8 = [&](const uint4& v) -> uint2 {
        if constexpr (!IS_BF16) {
            const float2 f0 = __half22float2(__builtin_bit_cast(__half2, v.x));
            const float2 f1 = __half22float2(__builtin_bit_cast(__half2, v.y));
            const float2 f2 = __half22float2(__builtin_bit_cast(__half2, v.z));
            const float2 f3 = __half22float2(__builtin_bit_cast(__half2, v.w));
            return make_uint2(i8_pack4(f0.x, f0.y, f1.x, f1.y, inv), i8_pack4(f2.x, f2.y, f3.x, f3.y, inv));
        } else {
            return make_uint2(
                i8_pack4(fp8_u16_to_f32<true>((uint16_t) v.x), fp8_u16_to_f32<true>((uint16_t) (v.x >> 16)),
                         fp8_u16_to_f32<true>((uint16_t) v.y), fp8_u16_to_f32<true>((uint16_t) (v.y >> 16)), inv),
                i8_pack4(fp8_u16_to_f32<true>((uint16_t) v.z), fp8_u16_to_f32<true>((uint16_t) (v.z >> 16)),
                         fp8_u16_to_f32<true>((uint16_t) v.w), fp8_u16_to_f32<true>((uint16_t) (v.w >> 16)), inv));
        }
    };
    if (cached) {
#pragma unroll
        for (int j = 0; j < MAX_REG; ++j) {
            const int64_t i = (int64_t) tid_r + (int64_t) j * TPR;
            if (i < c8) dp[i] = pack8(reg[j]);
        }
    } else {
        for (int64_t i = tid_r; i < c8; i += TPR) dp[i] = pack8(rp[i]);
    }
}

typedef int pf_v2i __attribute__((ext_vector_type(2)));
typedef int pf_v8i __attribute__((ext_vector_type(8)));

__device__ __forceinline__ pf_v8i pf_wmma_i8(pf_v2i a, pf_v2i b, pf_v8i c) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
#else
    (void) a; (void) b;
    __builtin_trap();
    return c;
#endif
}

// sasasin-rdna4: zero-LDS, zero-barrier per-128-element block INT8 quantization (20x finer than per-row K=2560,
// eliminates activation outlier crushing while running at full memory bandwidth!).
// 16 lanes = 128 elements (BLK=128) or 32 lanes = 256 elements (BLK=256), 8 elements = 1 uint4 per lane.
template <bool IS_BF16, int BLK = 128>
__global__ void __launch_bounds__(256) i8_blk128_quant_kernel(
    const uint16_t* __restrict__ src, int64_t rows, int64_t cols, int64_t ld,
    float* __restrict__ scales_out, int8_t* __restrict__ dst) {
    static_assert(BLK == 128 || BLK == 256, "BLK must be 128 or 256");
    constexpr int LPB = BLK / 8;         // 16 or 32 lanes per block
    constexpr int BPG = 256 / LPB;       // 16 or 8 blocks per CTA
    constexpr int SH_B = BLK == 128 ? 7 : 8;
    const int sub = (int) threadIdx.x / LPB;
    const int lane_b = (int) threadIdx.x & (LPB - 1);
    const int64_t nblk = cols >> SH_B;
    const int64_t gblk = (int64_t) blockIdx.x * BPG + sub;
    const int64_t r = gblk / nblk;
    if (r >= rows) return;
    const int64_t blk = gblk - r * nblk;
    const uint4 v = reinterpret_cast<const uint4*>(src + r * ld + (blk << SH_B))[lane_b];
    float f0, f1, f2, f3, f4, f5, f6, f7;
    if constexpr (!IS_BF16) {
        const float2 p0 = __half22float2(__builtin_bit_cast(__half2, v.x));
        const float2 p1 = __half22float2(__builtin_bit_cast(__half2, v.y));
        const float2 p2 = __half22float2(__builtin_bit_cast(__half2, v.z));
        const float2 p3 = __half22float2(__builtin_bit_cast(__half2, v.w));
        f0 = p0.x; f1 = p0.y; f2 = p1.x; f3 = p1.y;
        f4 = p2.x; f5 = p2.y; f6 = p3.x; f7 = p3.y;
    } else {
        f0 = fp8_u16_to_f32<true>((uint16_t) v.x); f1 = fp8_u16_to_f32<true>((uint16_t) (v.x >> 16));
        f2 = fp8_u16_to_f32<true>((uint16_t) v.y); f3 = fp8_u16_to_f32<true>((uint16_t) (v.y >> 16));
        f4 = fp8_u16_to_f32<true>((uint16_t) v.z); f5 = fp8_u16_to_f32<true>((uint16_t) (v.z >> 16));
        f6 = fp8_u16_to_f32<true>((uint16_t) v.w); f7 = fp8_u16_to_f32<true>((uint16_t) (v.w >> 16));
    }
    float mx = fmaxf(fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3))),
                     fmaxf(fmaxf(fabsf(f4), fabsf(f5)), fmaxf(fabsf(f6), fabsf(f7))));
    if constexpr (LPB == 32) mx = fmaxf(mx, __shfl_xor(mx, 16, 32));
    mx = fmaxf(mx, __shfl_xor(mx, 8, LPB));
    mx = fmaxf(mx, __shfl_xor(mx, 4, LPB));
    mx = fmaxf(mx, __shfl_xor(mx, 2, LPB));
    mx = fmaxf(mx, __shfl_xor(mx, 1, LPB));
    const float sc = fmaxf(mx * (1.0f / 127.0f), 1e-12f);
    if (lane_b == 0) scales_out[blk * rows + r] = sc;
    const float inv = 1.0f / sc;
    reinterpret_cast<uint2*>(dst + r * cols + (blk << SH_B))[lane_b] =
        make_uint2(i8_pack4(f0, f1, f2, f3, inv), i8_pack4(f4, f5, f6, f7, inv));
}

// sasasin-rdna4 (STRATA_HC_DOWN_I8=1): direct 1-pass conversion of raw GGUF Q8_0 weights [M, K]
// (34-byte 32-elem sub-blocks) into per-256-col INT8 [M, K] + scales [K/256, M].
__global__ void __launch_bounds__(256) q8_0_raw_to_i8_blk256_kernel(
    const uint8_t* __restrict__ src, int M, int K, float* __restrict__ sA, int8_t* __restrict__ dA) {
    const int nb = K >> 5;
    const int nblk = K >> 8;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int64_t idx = (int64_t) blockIdx.x * 8 + warp;
    const int64_t total = (int64_t) M * nblk;
    if (idx >= total) return;
    const int row = (int) (idx / nblk);
    const int blk = (int) (idx - (int64_t) row * nblk);
    const uint8_t* bp = src + ((size_t) row * nb + (size_t) blk * 8) * 34;
    float d[8];
    int8_t q[8];
    float max_d = 0.0f;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        const uint8_t* b = bp + s * 34;
        const float ds = __half2float(__ushort_as_half((unsigned short) (b[0] | (b[1] << 8))));
        d[s] = ds;
        q[s] = (int8_t) b[2 + lane];
        max_d = fmaxf(max_d, fabsf(ds));
    }
    const float sc = max_d > 1e-30f ? max_d : 1e-30f;
    const float inv_max = max_d > 1e-30f ? (1.0f / max_d) : 0.0f;
    if (lane == 0) sA[(size_t) blk * M + row] = sc;
    int8_t* dp = dA + (size_t) row * K + (size_t) blk * 256;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        if (d[s] == max_d && max_d > 0.0f) {
            dp[s * 32 + lane] = q[s];
        } else {
            const float ratio = d[s] * inv_max;
            dp[s * 32 + lane] = (int8_t) __float2int_rn(fminf(fmaxf((float) q[s] * ratio, -127.0f), 127.0f));
        }
    }
}

// sasasin-rdna4 (STRATA_HC_DOWN_I8=1): direct 1-pass conversion of T32-SoA Q8_0 HC down weights [M, K]
// (32-elem sub-blocks) into per-256-col INT8 [M, K] + scales [K/256, M], skipping BF16 dequant + requant.
__global__ void __launch_bounds__(256) q8_t32_to_i8_blk256_kernel(
    const uint8_t* __restrict__ src, int M, int K, float* __restrict__ sA, int8_t* __restrict__ dA) {
    const int nb = K >> 5;
    const int nblk = K >> 8;
    const int ntm = M >> 5;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int64_t idx = (int64_t) blockIdx.x * 8 + warp;
    const int64_t total = (int64_t) ntm * nblk;
    if (idx >= total) return;
    const int tile_m = (int) (idx / nblk);
    const int blk = (int) (idx - (int64_t) tile_m * nblk);
    const int4* qs_t = reinterpret_cast<const int4*>(src);
    const uint32_t* d_t = reinterpret_cast<const uint32_t*>(src + (size_t) M * (size_t) K);
    float d[8];
    float max_d = 0.0f;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const uint32_t d01 = d_t[((size_t) tile_m * (nb >> 1) + (blk * 4 + p)) * 32 + lane];
        const float d0 = __half2float(__ushort_as_half((unsigned short) (d01 & 0xffffu)));
        const float d1 = __half2float(__ushort_as_half((unsigned short) (d01 >> 16)));
        d[2 * p + 0] = d0;
        d[2 * p + 1] = d1;
        max_d = fmaxf(max_d, fmaxf(fabsf(d0), fabsf(d1)));
    }
    const int row = tile_m * 32 + lane;
    const float sc = max_d > 1e-30f ? max_d : 1e-30f;
    const float inv_max = max_d > 1e-30f ? (1.0f / max_d) : 0.0f;
    sA[(size_t) blk * M + row] = sc;
    auto rescale4 = [](uint32_t u, float r) -> uint32_t {
        const int q0 = __float2int_rn(fminf(fmaxf((float) (int8_t) (u & 255u) * r, -127.0f), 127.0f));
        const int q1 = __float2int_rn(fminf(fmaxf((float) (int8_t) ((u >> 8) & 255u) * r, -127.0f), 127.0f));
        const int q2 = __float2int_rn(fminf(fmaxf((float) (int8_t) ((u >> 16) & 255u) * r, -127.0f), 127.0f));
        const int q3 = __float2int_rn(fminf(fmaxf((float) (int8_t) (u >> 24) * r, -127.0f), 127.0f));
        return ((uint32_t) (uint8_t) (int8_t) q0) | (((uint32_t) (uint8_t) (int8_t) q1) << 8) |
               (((uint32_t) (uint8_t) (int8_t) q2) << 16) | (((uint32_t) (uint8_t) (int8_t) q3) << 24);
    };
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        const int kb = blk * 8 + s;
        const float ratio = d[s] * inv_max;
        const size_t base = ((size_t) tile_m * nb + kb) * 2;
        const int4 qa = qs_t[(base + 0) * 32 + lane];
        const int4 qb = qs_t[(base + 1) * 32 + lane];
        int4* dst = reinterpret_cast<int4*>(dA + (size_t) row * K + (size_t) kb * 32);
        if (d[s] == max_d && max_d > 0.0f) {
            dst[0] = qa;
            dst[1] = qb;
        } else {
            dst[0] = make_int4((int) rescale4((uint32_t) qa.x, ratio), (int) rescale4((uint32_t) qa.y, ratio),
                               (int) rescale4((uint32_t) qa.z, ratio), (int) rescale4((uint32_t) qa.w, ratio));
            dst[1] = make_int4((int) rescale4((uint32_t) qb.x, ratio), (int) rescale4((uint32_t) qb.y, ratio),
                               (int) rescale4((uint32_t) qb.z, ratio), (int) rescale4((uint32_t) qb.w, ratio));
        }
    }
}

__device__ __forceinline__ uint16_t pf_f32_to_bf16(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0u;
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}

// sasasin-rdna4: zero-spill double-buffered 128x128x64 gfx12 Block-Scaled INT8 WMMA GEMM (BK=128 or BK=256).
// Accumulates exact INT32 over STAGES stages (STAGES=2 -> 128 K, STAGES=4 -> 256 K) with scale prefetch overlapped
// with the flush stage's 32 INT8 WMMAs, then folds block scales into FP32 facc.
// SILU_OUT16: 0 = FP32 Y, 1 = silu(v/4) -> BF16 uint16_t*, 2 = silu(v/4) -> FP16 uint16_t* (HC down fusion).
template <bool HAS_BETA, int STAGES = 2, int SILU_OUT16 = 0>
__global__ void __launch_bounds__(256, 2) gemm_i8_blk128_wmma_g12_db(
    const int8_t* __restrict__ A, const int8_t* __restrict__ B,
    const float* __restrict__ sA, const float* __restrict__ sB,
    float* __restrict__ Y, int N, int T, int K, int ldy, float beta) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const int n_tiles = (N + 127) >> 7;
    const int t_tiles = (T + 127) >> 7;
    const int bid = (int) blockIdx.x;
    const int group = 8;
    const int tiles_per_band = group * t_tiles;
    const int band = bid / tiles_per_band;
    const int rem = bid - band * tiles_per_band;
    const int g_n = min(group, n_tiles - band * group);
    const int tm = band * group + (rem % g_n);
    const int tn = rem / g_n;
    const int m0 = tm << 7;
    const int n0 = tn << 7;
    if (m0 >= N || n0 >= T) return;

    __shared__ __align__(32) uint8_t smem[2][256 * 64];
    auto ap = [&](int buf, int r, int c) -> uint8_t* { return smem[buf] + ((c << 7) + (r ^ (8 * (c & 1)))) * 8; };
    auto bp = [&](int buf, int r, int c) -> uint8_t* { return smem[buf] + 128 * 64 + ((c << 7) + (r ^ (8 * (c & 1)))) * 8; };

    const int tid = (int) threadIdx.x;
    const int lane = tid & 31, wave = tid >> 5;
    const int wm = wave & 3, wn = wave >> 2;
    const int l16 = lane & 15, hi = lane >> 4;
    const int ur = 16 * wave + ((lane & 15) ^ (8 * (lane >> 4)));
    const int uj = lane >> 4;

    const int gm = min(m0 + ur, N - 1);
    const int gn = min(n0 + ur, T - 1);
    const uint4* Asrc = reinterpret_cast<const uint4*>(A + (size_t) gm * K + (uj << 5));
    const uint4* Bsrc = reinterpret_cast<const uint4*>(B + (size_t) gn * K + (uj << 5));

    auto store_ab = [&](int buf, uint4 a0, uint4 a1, uint4 b0, uint4 b1) {
        *reinterpret_cast<uint2*>(ap(buf, ur, 4 * uj + 0)) = make_uint2(a0.x, a0.y);
        *reinterpret_cast<uint2*>(ap(buf, ur, 4 * uj + 1)) = make_uint2(a0.z, a0.w);
        *reinterpret_cast<uint2*>(ap(buf, ur, 4 * uj + 2)) = make_uint2(a1.x, a1.y);
        *reinterpret_cast<uint2*>(ap(buf, ur, 4 * uj + 3)) = make_uint2(a1.z, a1.w);
        *reinterpret_cast<uint2*>(bp(buf, ur, 4 * uj + 0)) = make_uint2(b0.x, b0.y);
        *reinterpret_cast<uint2*>(bp(buf, ur, 4 * uj + 1)) = make_uint2(b0.z, b0.w);
        *reinterpret_cast<uint2*>(bp(buf, ur, 4 * uj + 2)) = make_uint2(b1.x, b1.y);
        *reinterpret_cast<uint2*>(bp(buf, ur, 4 * uj + 3)) = make_uint2(b1.z, b1.w);
    };

    const int ns = K >> 6;
    uint4 a0 = Asrc[0], a1 = Asrc[1], b0 = Bsrc[0], b1 = Bsrc[1];
    store_ab(0, a0, a1, b0, b1);

    float facc[2][4][8];
    pf_v8i iacc[2][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            iacc[mt][nt] = pf_v8i{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int i = 0; i < 8; ++i) facc[mt][nt][i] = 0.0f;
        }

    int cur = 0;
#pragma unroll 1
    for (int s = 0; s < ns; ++s) {
        __syncthreads();
        const int nxt = cur ^ 1;
        if (s + 1 < ns) {
            const int off = 4 * (s + 1);
            a0 = Asrc[off]; a1 = Asrc[off + 1];
            b0 = Bsrc[off]; b1 = Bsrc[off + 1];
        }
        const bool do_flush = (s & (STAGES - 1)) == (STAGES - 1);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int kc = 2 * q + hi;
            const pf_v2i B0 = __builtin_bit_cast(pf_v2i, *reinterpret_cast<const uint2*>(bp(cur, 64 * wn + l16, kc)));
            const pf_v2i B1 = __builtin_bit_cast(pf_v2i, *reinterpret_cast<const uint2*>(bp(cur, 64 * wn + 16 + l16, kc)));
            const pf_v2i B2 = __builtin_bit_cast(pf_v2i, *reinterpret_cast<const uint2*>(bp(cur, 64 * wn + 32 + l16, kc)));
            const pf_v2i B3 = __builtin_bit_cast(pf_v2i, *reinterpret_cast<const uint2*>(bp(cur, 64 * wn + 48 + l16, kc)));
            const pf_v2i A0 = __builtin_bit_cast(pf_v2i, *reinterpret_cast<const uint2*>(ap(cur, 32 * wm + l16, kc)));
            const pf_v2i A1 = __builtin_bit_cast(pf_v2i, *reinterpret_cast<const uint2*>(ap(cur, 32 * wm + 16 + l16, kc)));
            iacc[0][0] = pf_wmma_i8(A0, B0, iacc[0][0]);
            iacc[0][1] = pf_wmma_i8(A0, B1, iacc[0][1]);
            iacc[0][2] = pf_wmma_i8(A0, B2, iacc[0][2]);
            iacc[0][3] = pf_wmma_i8(A0, B3, iacc[0][3]);
            iacc[1][0] = pf_wmma_i8(A1, B0, iacc[1][0]);
            iacc[1][1] = pf_wmma_i8(A1, B1, iacc[1][1]);
            iacc[1][2] = pf_wmma_i8(A1, B2, iacc[1][2]);
            iacc[1][3] = pf_wmma_i8(A1, B3, iacc[1][3]);
            __builtin_amdgcn_sched_group_barrier(0x100, 6, 0);
            __builtin_amdgcn_sched_group_barrier(0x008, 8, 0);
        }
        if (do_flush) {
            const int blk = s / STAGES;
            const float* sA_b = sA + (size_t) blk * N;
            const float* sB_b = sB + (size_t) blk * T;
            float sb_v[4];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int t_idx = n0 + 64 * wn + 16 * nt + l16;
                sb_v[nt] = (t_idx < T) ? sB_b[t_idx] : 0.0f;
            }
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int rbase = m0 + 32 * wm + 16 * mt + 8 * hi;
                float sa0[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) sa0[i] = (rbase + i < N) ? sA_b[rbase + i] : 0.0f;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const float sbt = sb_v[nt];
#pragma unroll
                    for (int i = 0; i < 8; ++i)
                        facc[mt][nt][i] = fmaf((float) iacc[mt][nt][i], sa0[i] * sbt, facc[mt][nt][i]);
                    iacc[mt][nt] = pf_v8i{0, 0, 0, 0, 0, 0, 0, 0};
                }
            }
        }
        if (s + 1 < ns) store_ab(nxt, a0, a1, b0, b1);
        cur = nxt;
    }

#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int t_idx = n0 + 64 * wn + 16 * nt + l16;
        if (t_idx < T) {
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int rbase = m0 + 32 * wm + 16 * mt + 8 * hi;
                if constexpr (SILU_OUT16 > 0) {
                    auto act_silu = [](float v) -> uint16_t {
                        const float x = v * 0.25f;
                        const float s = x / (1.0f + __expf(-x));
                        if constexpr (SILU_OUT16 == 2)
                            return __half_as_ushort(__float2half_rn(fminf(fmaxf(s, -65504.0f), 65504.0f)));
                        else
                            return pf_f32_to_bf16(s);
                    };
                    uint16_t* yp16 = reinterpret_cast<uint16_t*>(Y) + (size_t) t_idx * ldy + rbase;
                    if (rbase + 8 <= N && ((reinterpret_cast<uintptr_t>(yp16) & 15u) == 0)) {
                        const uint16_t h0 = act_silu(facc[mt][nt][0]), h1 = act_silu(facc[mt][nt][1]);
                        const uint16_t h2 = act_silu(facc[mt][nt][2]), h3 = act_silu(facc[mt][nt][3]);
                        const uint16_t h4 = act_silu(facc[mt][nt][4]), h5 = act_silu(facc[mt][nt][5]);
                        const uint16_t h6 = act_silu(facc[mt][nt][6]), h7 = act_silu(facc[mt][nt][7]);
                        *reinterpret_cast<uint4*>(yp16) = make_uint4(
                            (uint32_t) h0 | ((uint32_t) h1 << 16), (uint32_t) h2 | ((uint32_t) h3 << 16),
                            (uint32_t) h4 | ((uint32_t) h5 << 16), (uint32_t) h6 | ((uint32_t) h7 << 16));
                    } else {
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            if (rbase + i < N) yp16[i] = act_silu(facc[mt][nt][i]);
                        }
                    }
                } else {
                    float* yp = Y + (size_t) t_idx * ldy + rbase;
                    if (rbase + 8 <= N && ((reinterpret_cast<uintptr_t>(yp) & 15u) == 0)) {
                        float4* y4 = reinterpret_cast<float4*>(yp);
                        if constexpr (HAS_BETA) {
                            const float4 c0 = y4[0], c1 = y4[1];
                            y4[0] = make_float4(fmaf(beta, c0.x, facc[mt][nt][0]), fmaf(beta, c0.y, facc[mt][nt][1]),
                                                fmaf(beta, c0.z, facc[mt][nt][2]), fmaf(beta, c0.w, facc[mt][nt][3]));
                            y4[1] = make_float4(fmaf(beta, c1.x, facc[mt][nt][4]), fmaf(beta, c1.y, facc[mt][nt][5]),
                                                fmaf(beta, c1.z, facc[mt][nt][6]), fmaf(beta, c1.w, facc[mt][nt][7]));
                        } else {
                            y4[0] = make_float4(facc[mt][nt][0], facc[mt][nt][1], facc[mt][nt][2], facc[mt][nt][3]);
                            y4[1] = make_float4(facc[mt][nt][4], facc[mt][nt][5], facc[mt][nt][6], facc[mt][nt][7]);
                        }
                    } else {
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            if (rbase + i < N) {
                                const float val = facc[mt][nt][i];
                                yp[i] = HAS_BETA ? fmaf(beta, yp[i], val) : val;
                            }
                        }
                    }
                }
            }
        }
    }
#else
    (void) A; (void) B; (void) sA; (void) sB; (void) Y; (void) N; (void) T; (void) K; (void) ldy; (void) beta;
    __builtin_trap();
#endif
}

// sasasin-rdna4: double-buffered 128x128x64 gfx12 INT8 WMMA GEMM (up to 293 TOPS on R9700).
// Fuses per-row W scale x per-token X scale directly into FP32 output Y (zero extra pass, zero autotune).
template <bool HAS_BETA, bool OUT_F16 = false>
__global__ void __launch_bounds__(256, 3) gemm_i8_wmma_g12_db(
    const int8_t* __restrict__ A, const int8_t* __restrict__ B,
    const float* __restrict__ sA, const float* __restrict__ sB,
    float* __restrict__ Y, int N, int T, int K, int ldy, float beta) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const int n_tiles = (N + 127) >> 7;
    const int t_tiles = (T + 127) >> 7;
    const int bid = (int) blockIdx.x;
    const int group = 8;
    const int tiles_per_band = group * t_tiles;
    const int band = bid / tiles_per_band;
    const int rem = bid - band * tiles_per_band;
    const int g_n = min(group, n_tiles - band * group);
    const int tm = band * group + (rem % g_n);
    const int tn = rem / g_n;
    const int m0 = tm << 7;
    const int n0 = tn << 7;
    if (m0 >= N || n0 >= T) return;

    __shared__ __align__(32) uint8_t smem[2][256 * 64];
    auto ap = [&](int buf, int r, int c) -> uint8_t* { return smem[buf] + ((c << 7) + (r ^ (8 * (c & 1)))) * 8; };
    auto bp = [&](int buf, int r, int c) -> uint8_t* { return smem[buf] + 128 * 64 + ((c << 7) + (r ^ (8 * (c & 1)))) * 8; };

    const int tid = (int) threadIdx.x;
    const int lane = tid & 31, wave = tid >> 5;
    const int wm = wave & 3, wn = wave >> 2;
    const int l16 = lane & 15, hi = lane >> 4;
    const int ur = 16 * wave + ((lane & 15) ^ (8 * (lane >> 4)));
    const int uj = lane >> 4;

    const int gm = min(m0 + ur, N - 1);
    const int gn = min(n0 + ur, T - 1);
    const uint4* Asrc = reinterpret_cast<const uint4*>(A + (size_t) gm * K + (uj << 5));
    const uint4* Bsrc = reinterpret_cast<const uint4*>(B + (size_t) gn * K + (uj << 5));

    auto store_ab = [&](int buf, uint4 a0, uint4 a1, uint4 b0, uint4 b1) {
        *reinterpret_cast<uint2*>(ap(buf, ur, 4 * uj + 0)) = make_uint2(a0.x, a0.y);
        *reinterpret_cast<uint2*>(ap(buf, ur, 4 * uj + 1)) = make_uint2(a0.z, a0.w);
        *reinterpret_cast<uint2*>(ap(buf, ur, 4 * uj + 2)) = make_uint2(a1.x, a1.y);
        *reinterpret_cast<uint2*>(ap(buf, ur, 4 * uj + 3)) = make_uint2(a1.z, a1.w);
        *reinterpret_cast<uint2*>(bp(buf, ur, 4 * uj + 0)) = make_uint2(b0.x, b0.y);
        *reinterpret_cast<uint2*>(bp(buf, ur, 4 * uj + 1)) = make_uint2(b0.z, b0.w);
        *reinterpret_cast<uint2*>(bp(buf, ur, 4 * uj + 2)) = make_uint2(b1.x, b1.y);
        *reinterpret_cast<uint2*>(bp(buf, ur, 4 * uj + 3)) = make_uint2(b1.z, b1.w);
    };

    const int ns = K >> 6;
    uint4 a0 = Asrc[0], a1 = Asrc[1], b0 = Bsrc[0], b1 = Bsrc[1];
    store_ab(0, a0, a1, b0, b1);

    pf_v8i acc[2][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) acc[mt][nt] = pf_v8i{0, 0, 0, 0, 0, 0, 0, 0};

    int cur = 0;
#pragma unroll 1
    for (int s = 0; s < ns; ++s) {
        __syncthreads();
        const int nxt = cur ^ 1;
        if (s + 1 < ns) {
            const int off = 4 * (s + 1);
            a0 = Asrc[off]; a1 = Asrc[off + 1];
            b0 = Bsrc[off]; b1 = Bsrc[off + 1];
        }
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int kc = 2 * q + hi;
            const pf_v2i B0 = __builtin_bit_cast(pf_v2i, *reinterpret_cast<const uint2*>(bp(cur, 64 * wn + l16, kc)));
            const pf_v2i B1 = __builtin_bit_cast(pf_v2i, *reinterpret_cast<const uint2*>(bp(cur, 64 * wn + 16 + l16, kc)));
            const pf_v2i B2 = __builtin_bit_cast(pf_v2i, *reinterpret_cast<const uint2*>(bp(cur, 64 * wn + 32 + l16, kc)));
            const pf_v2i B3 = __builtin_bit_cast(pf_v2i, *reinterpret_cast<const uint2*>(bp(cur, 64 * wn + 48 + l16, kc)));
            const pf_v2i A0 = __builtin_bit_cast(pf_v2i, *reinterpret_cast<const uint2*>(ap(cur, 32 * wm + l16, kc)));
            const pf_v2i A1 = __builtin_bit_cast(pf_v2i, *reinterpret_cast<const uint2*>(ap(cur, 32 * wm + 16 + l16, kc)));
            acc[0][0] = pf_wmma_i8(A0, B0, acc[0][0]);
            acc[0][1] = pf_wmma_i8(A0, B1, acc[0][1]);
            acc[0][2] = pf_wmma_i8(A0, B2, acc[0][2]);
            acc[0][3] = pf_wmma_i8(A0, B3, acc[0][3]);
            acc[1][0] = pf_wmma_i8(A1, B0, acc[1][0]);
            acc[1][1] = pf_wmma_i8(A1, B1, acc[1][1]);
            acc[1][2] = pf_wmma_i8(A1, B2, acc[1][2]);
            acc[1][3] = pf_wmma_i8(A1, B3, acc[1][3]);
        }
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            __builtin_amdgcn_sched_group_barrier(0x100, 6, 0);
            __builtin_amdgcn_sched_group_barrier(0x008, 8, 0);
        }
        if (s + 1 < ns) store_ab(nxt, a0, a1, b0, b1);
        cur = nxt;
    }

    float sa_v[2][8];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int rbase = m0 + 32 * wm + 16 * mt + 8 * hi;
#pragma unroll
        for (int i = 0; i < 8; ++i) sa_v[mt][i] = (rbase + i < N) ? sA[rbase + i] : 0.0f;
    }
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int t_idx = n0 + 64 * wn + 16 * nt + l16;
        if (t_idx < T) {
            const float sb_t = sB[t_idx];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int rbase = m0 + 32 * wm + 16 * mt + 8 * hi;
                if constexpr (OUT_F16) {
                    _Float16* yh = reinterpret_cast<_Float16*>(Y) + (size_t) t_idx * ldy + rbase;
                    if (rbase + 8 <= N && ((reinterpret_cast<uintptr_t>(yh) & 15u) == 0)) {
                        typedef _Float16 h8_t __attribute__((ext_vector_type(8)));
                        h8_t hv;
#pragma unroll
                        for (int i = 0; i < 8; ++i)
                            hv[i] = (_Float16) fminf(fmaxf((float) acc[mt][nt][i] * (sa_v[mt][i] * sb_t), -65504.0f), 65504.0f);
                        *reinterpret_cast<uint4*>(yh) = __builtin_bit_cast(uint4, hv);
                    } else {
                        for (int i = 0; i < 8 && rbase + i < N; ++i) {
                            const float val = (float) acc[mt][nt][i] * (sa_v[mt][i] * sb_t);
                            yh[i] = (_Float16) fminf(fmaxf(val, -65504.0f), 65504.0f);
                        }
                    }
                } else {
                    float* yp = Y + (size_t) t_idx * ldy + rbase;
                    if (rbase + 8 <= N && ((reinterpret_cast<uintptr_t>(yp) & 15u) == 0)) {
                        float v[8];
#pragma unroll
                        for (int i = 0; i < 8; ++i) v[i] = (float) acc[mt][nt][i] * (sa_v[mt][i] * sb_t);
                        float4* y4 = reinterpret_cast<float4*>(yp);
                        if constexpr (HAS_BETA) {
                            const float4 c0 = y4[0], c1 = y4[1];
                            y4[0] = make_float4(fmaf(beta, c0.x, v[0]), fmaf(beta, c0.y, v[1]), fmaf(beta, c0.z, v[2]), fmaf(beta, c0.w, v[3]));
                            y4[1] = make_float4(fmaf(beta, c1.x, v[4]), fmaf(beta, c1.y, v[5]), fmaf(beta, c1.z, v[6]), fmaf(beta, c1.w, v[7]));
                        } else {
                            y4[0] = make_float4(v[0], v[1], v[2], v[3]);
                            y4[1] = make_float4(v[4], v[5], v[6], v[7]);
                        }
                    } else {
                        for (int i = 0; i < 8 && rbase + i < N; ++i) {
                            const float val = (float) acc[mt][nt][i] * (sa_v[mt][i] * sb_t);
                            yp[i] = HAS_BETA ? fmaf(beta, yp[i], val) : val;
                        }
                    }
                }
            }
        }
    }
#else
    (void) A; (void) B; (void) sA; (void) sB; (void) Y; (void) N; (void) T; (void) K; (void) ldy; (void) beta;
    __builtin_trap();
#endif
}

static bool ensure_fp8_bufs(HipLtState& st, size_t need_a, size_t need_b, size_t need_sa = 0, size_t need_sb = 0) {
    if (!st.fp8_meta) {
        if (hipMalloc((void**) &st.fp8_meta, 16) != hipSuccess) { (void) hipGetLastError(); return false; }
    }
    if (need_a > st.fp8_a_bytes) {
        if (st.fp8_a) { (void) hipFree(st.fp8_a); st.fp8_a = nullptr; st.fp8_a_bytes = 0; }
        if (hipMalloc((void**) &st.fp8_a, need_a) != hipSuccess) { (void) hipGetLastError(); return false; }
        st.fp8_a_bytes = need_a;
    }
    if (need_b > st.fp8_b_bytes) {
        if (st.fp8_b) { (void) hipFree(st.fp8_b); st.fp8_b = nullptr; st.fp8_b_bytes = 0; }
        if (hipMalloc((void**) &st.fp8_b, need_b) != hipSuccess) { (void) hipGetLastError(); return false; }
        st.fp8_b_bytes = need_b;
    }
    if (need_sa > st.fp8_sa_cap) {
        if (st.fp8_sa_vec) { (void) hipFree(st.fp8_sa_vec); st.fp8_sa_vec = nullptr; st.fp8_sa_cap = 0; }
        if (hipMalloc((void**) &st.fp8_sa_vec, need_sa * sizeof(float)) != hipSuccess) { (void) hipGetLastError(); return false; }
        st.fp8_sa_cap = need_sa;
    }
    if (need_sb > st.fp8_sb_cap) {
        if (st.fp8_sb_vec) { (void) hipFree(st.fp8_sb_vec); st.fp8_sb_vec = nullptr; st.fp8_sb_cap = 0; }
        if (hipMalloc((void**) &st.fp8_sb_vec, need_sb * sizeof(float)) != hipSuccess) { (void) hipGetLastError(); return false; }
        st.fp8_sb_cap = need_sb;
    }
    return true;
}

struct I8XCacheRef {
    const uint16_t* ptr = nullptr;
    bool* valid = nullptr;
    bool* bf16 = nullptr;
    int64_t* t = nullptr;
    int64_t* k = nullptr;
    int64_t* ldx = nullptr;
    int* blk = nullptr;
};

static bool pf_i8_xcache_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_PF_I8_XCACHE");
        return v != nullptr && v[0] == '1';
    }();
    return on;
}

static bool try_gfx12_i8_wmma(HipLtState* state, bool is_bf16, const uint16_t* x, const uint16_t* w, float* y,
                              int64_t t, int64_t n, int64_t k, int64_t ldy, float beta, void* stream, int64_t ldx,
                              const I8XCacheRef* xcache = nullptr, bool out_f16 = false) {
    if (!state || !state->is_gfx12 || !pf_i8_gfx12_on()) return false;
    if (out_f16 && (beta != 0.0f || k > 2560)) return false;
    static const int64_t min_t = [] { const char* v = std::getenv("STRATA_PF_I8_MIN_T"); return v ? std::atoll(v) : 512ll; }();
    static const int64_t min_n = [] { const char* v = std::getenv("STRATA_PF_I8_MIN_N"); return v ? std::atoll(v) : 640ll; }();
    static const int64_t max_n = [] { const char* v = std::getenv("STRATA_PF_I8_MAX_N"); return v ? std::atoll(v) : 0ll; }();
    static const int64_t min_k = [] { const char* v = std::getenv("STRATA_PF_I8_MIN_K"); return v ? std::atoll(v) : 1024ll; }();
    static const int64_t max_k = [] { const char* v = std::getenv("STRATA_PF_I8_MAX_K"); return v ? std::atoll(v) : 2560ll; }();
    const int64_t ldx_eff = ldx > k ? ldx : k;
    if (t < min_t || n < min_n || (max_n > 0 && n > max_n) || k < min_k || (max_k > 0 && k > max_k) || (k & 63) != 0 ||
        (ldx_eff & 7) != 0 || ldy < n ||
        (reinterpret_cast<uintptr_t>(w) & 15u) != 0 || (reinterpret_cast<uintptr_t>(x) & 15u) != 0)
        return false;
    const size_t bytes_a = (size_t) n * (size_t) k;
    const size_t bytes_b = (size_t) t * (size_t) k;
    if (bytes_a > (64ull << 20) || bytes_b > (256ull << 20)) return false;
    static const int blk_mode = [] {
        const char* v = std::getenv("STRATA_PF_I8_BLK");
        return v ? std::atoi(v) : 0;
    }();
    const bool use_blk256 = ((blk_mode == 256) || (blk_mode == 4 && k > 2560)) && ((k & 255) == 0);
    const bool use_blk128 = !use_blk256 && ((blk_mode == 128) || (blk_mode == 2 && k > 2560)) && ((k & 127) == 0);
    const int cur_blk = use_blk256 ? 256 : (use_blk128 ? 128 : 0);
    const size_t nblk = use_blk256 ? (size_t) (k >> 8) : (use_blk128 ? (size_t) (k >> 7) : 1u);
    const void* prev_b = state->fp8_b;
    const void* prev_sb = state->fp8_sb_vec;
    if (!ensure_fp8_bufs(*state, bytes_a, bytes_b, (size_t) n * nblk, (size_t) t * nblk)) return false;
    const bool buf_reallocated = (state->fp8_b != prev_b || state->fp8_sb_vec != prev_sb);
    const bool x_can_cache = pf_i8_xcache_on() && xcache != nullptr && xcache->ptr != nullptr && x == xcache->ptr;
    const bool x_hit = x_can_cache && !buf_reallocated && *xcache->valid && *xcache->bf16 == is_bf16 &&
                       *xcache->t == t && *xcache->k == k && *xcache->ldx == ldx_eff && *xcache->blk == cur_blk;
    if (!x_can_cache && xcache != nullptr && xcache->valid != nullptr) *xcache->valid = false;

    hipStream_t hs = (hipStream_t) stream;
    int8_t* dA = reinterpret_cast<int8_t*>(state->fp8_a);
    int8_t* dB = reinterpret_cast<int8_t*>(state->fp8_b);
    float* sA = state->fp8_sa_vec;
    float* sB = state->fp8_sb_vec;
    const unsigned grid = (unsigned) (((n + 127) >> 7) * ((t + 127) >> 7));
    if (use_blk256) {
        const unsigned ga = (unsigned) (((size_t) n * nblk + 7u) >> 3);
        const unsigned gb = (unsigned) (((size_t) t * nblk + 7u) >> 3);
        if (is_bf16) {
            i8_blk128_quant_kernel<true, 256><<<ga, 256, 0, hs>>>(w, n, k, k, sA, dA);
            if (!x_hit) i8_blk128_quant_kernel<true, 256><<<gb, 256, 0, hs>>>(x, t, k, ldx_eff, sB, dB);
        } else {
            i8_blk128_quant_kernel<false, 256><<<ga, 256, 0, hs>>>(w, n, k, k, sA, dA);
            if (!x_hit) i8_blk128_quant_kernel<false, 256><<<gb, 256, 0, hs>>>(x, t, k, ldx_eff, sB, dB);
        }
        if (beta == 0.0f) {
            gemm_i8_blk128_wmma_g12_db<false, 4><<<grid, 256, 0, hs>>>(dA, dB, sA, sB, y, (int) n, (int) t, (int) k, (int) ldy, 0.0f);
        } else {
            gemm_i8_blk128_wmma_g12_db<true, 4><<<grid, 256, 0, hs>>>(dA, dB, sA, sB, y, (int) n, (int) t, (int) k, (int) ldy, beta);
        }
    } else if (use_blk128) {
        const unsigned ga = (unsigned) (((size_t) n * nblk + 15u) >> 4);
        const unsigned gb = (unsigned) (((size_t) t * nblk + 15u) >> 4);
        if (is_bf16) {
            i8_blk128_quant_kernel<true, 128><<<ga, 256, 0, hs>>>(w, n, k, k, sA, dA);
            if (!x_hit) i8_blk128_quant_kernel<true, 128><<<gb, 256, 0, hs>>>(x, t, k, ldx_eff, sB, dB);
        } else {
            i8_blk128_quant_kernel<false, 128><<<ga, 256, 0, hs>>>(w, n, k, k, sA, dA);
            if (!x_hit) i8_blk128_quant_kernel<false, 128><<<gb, 256, 0, hs>>>(x, t, k, ldx_eff, sB, dB);
        }
        if (beta == 0.0f) {
            gemm_i8_blk128_wmma_g12_db<false, 2><<<grid, 256, 0, hs>>>(dA, dB, sA, sB, y, (int) n, (int) t, (int) k, (int) ldy, 0.0f);
        } else {
            gemm_i8_blk128_wmma_g12_db<true, 2><<<grid, 256, 0, hs>>>(dA, dB, sA, sB, y, (int) n, (int) t, (int) k, (int) ldy, beta);
        }
    } else {
        auto launch_q = [&](const uint16_t* src, int64_t rows, int64_t ld, float* sc, int8_t* dst) {
            if (k <= 2560) {
                const unsigned g = (unsigned) ((rows + 3) >> 2);
                if (is_bf16) i8_row_quant_fast_kernel<true, 2, 5><<<g, 256, 0, hs>>>(src, rows, k, ld, sc, dst);
                else i8_row_quant_fast_kernel<false, 2, 5><<<g, 256, 0, hs>>>(src, rows, k, ld, sc, dst);
            } else {
                const unsigned g = (unsigned) ((rows + 1) >> 1);
                if (is_bf16) i8_row_quant_fast_kernel<true, 4, 6><<<g, 256, 0, hs>>>(src, rows, k, ld, sc, dst);
                else i8_row_quant_fast_kernel<false, 4, 6><<<g, 256, 0, hs>>>(src, rows, k, ld, sc, dst);
            }
        };
        launch_q(w, n, k, sA, dA);
        if (!x_hit) launch_q(x, t, ldx_eff, sB, dB);
        if (out_f16) {
            gemm_i8_wmma_g12_db<false, true><<<grid, 256, 0, hs>>>(dA, dB, sA, sB, y, (int) n, (int) t, (int) k, (int) ldy, 0.0f);
        } else if (beta == 0.0f) {
            gemm_i8_wmma_g12_db<false, false><<<grid, 256, 0, hs>>>(dA, dB, sA, sB, y, (int) n, (int) t, (int) k, (int) ldy, 0.0f);
        } else {
            gemm_i8_wmma_g12_db<true, false><<<grid, 256, 0, hs>>>(dA, dB, sA, sB, y, (int) n, (int) t, (int) k, (int) ldy, beta);
        }
    }
    if (hipGetLastError() != hipSuccess) return false;
    if (x_can_cache && !x_hit) {
        *xcache->valid = true;
        *xcache->bf16 = is_bf16;
        *xcache->t = t;
        *xcache->k = k;
        *xcache->ldx = ldx_eff;
        *xcache->blk = cur_blk;
    }
    ++state->fp8_launches;
    return true;
}

static bool try_hipblaslt_fp8(HipLtState* state, bool is_bf16, const uint16_t* x, const uint16_t* w, float* y,
                              int64_t t, int64_t n, int64_t k, int64_t ldy, float beta, void* stream, int64_t ldx) {
    if (!state || !state->is_gfx12 || !pf_fp8_gfx12_on()) return false;
    static const int64_t min_t = [] { const char* v = std::getenv("STRATA_PF_FP8_MIN_T"); return v ? std::atoll(v) : 512ll; }();
    static const int64_t min_n = [] { const char* v = std::getenv("STRATA_PF_FP8_MIN_N"); return v ? std::atoll(v) : 640ll; }();
    static const int64_t min_k = [] { const char* v = std::getenv("STRATA_PF_FP8_MIN_K"); return v ? std::atoll(v) : 512ll; }();
    static const int64_t max_k = [] { const char* v = std::getenv("STRATA_PF_FP8_MAX_K"); return v ? std::atoll(v) : 8192ll; }();
    // 0: scalar all, 1: outer_vec (per-row W x per-token X) for K > 2560 (default), 2: outer_vec all
    static const int outer_mode = [] { const char* v = std::getenv("STRATA_PF_FP8_OUTER"); return v ? std::atoi(v) : 1; }();
    const int64_t ldx_eff = ldx > k ? ldx : k;
    if (t < min_t || n < min_n || k < min_k || (max_k > 0 && k > max_k) || (n & 15) != 0 || (k & 15) != 0 ||
        (ldx_eff & 7) != 0 || (beta != 0.0f && beta != 1.0f) || ldy < n ||
        (reinterpret_cast<uintptr_t>(w) & 15u) != 0 || (reinterpret_cast<uintptr_t>(x) & 15u) != 0)
        return false;
    const bool use_outer = (outer_mode == 2 || (outer_mode == 1 && k > 2560)) && beta == 0.0f;
    const size_t bytes_a = (size_t) n * (size_t) k;
    const size_t bytes_b = (size_t) t * (size_t) k;
    if (bytes_a > (64ull << 20) || bytes_b > (256ull << 20)) return false;
    if (!ensure_fp8_bufs(*state, bytes_a, bytes_b, use_outer ? (size_t) n : 0, use_outer ? (size_t) t : 0))
        return false;

    hipStream_t hs = (hipStream_t) stream;
    float* d_scale_a = nullptr;
    float* d_scale_b = nullptr;
    if (use_outer) {
        d_scale_a = state->fp8_sa_vec;
        d_scale_b = state->fp8_sb_vec;
        if (is_bf16) {
            fp8_row_quant_16_kernel<true><<<(unsigned) n, 256, 0, hs>>>(w, n, k, k, d_scale_a, state->fp8_a);
            fp8_row_quant_16_kernel<true><<<(unsigned) t, 256, 0, hs>>>(x, t, k, ldx_eff, d_scale_b, state->fp8_b);
        } else {
            fp8_row_quant_16_kernel<false><<<(unsigned) n, 256, 0, hs>>>(w, n, k, k, d_scale_a, state->fp8_a);
            fp8_row_quant_16_kernel<false><<<(unsigned) t, 256, 0, hs>>>(x, t, k, ldx_eff, d_scale_b, state->fp8_b);
        }
    } else {
        (void) hipMemsetAsync(state->fp8_meta, 0, 8, hs);
        d_scale_a = reinterpret_cast<float*>(state->fp8_meta + 2);
        d_scale_b = reinterpret_cast<float*>(state->fp8_meta + 3);
        const unsigned ga = (unsigned) std::min<int64_t>(512, std::max<int64_t>(1, ((n * k) >> 3) / 256));
        const unsigned gb = (unsigned) std::min<int64_t>(512, std::max<int64_t>(1, ((t * k) >> 3) / 256));
        if (is_bf16) {
            fp8_amax_16_kernel<true><<<ga, 256, 0, hs>>>(w, n, k, k, state->fp8_meta + 0);
            fp8_quant_16_kernel<true><<<ga, 256, 0, hs>>>(w, n, k, k, state->fp8_meta + 0, d_scale_a, state->fp8_a);
            fp8_amax_16_kernel<true><<<gb, 256, 0, hs>>>(x, t, k, ldx_eff, state->fp8_meta + 1);
            fp8_quant_16_kernel<true><<<gb, 256, 0, hs>>>(x, t, k, ldx_eff, state->fp8_meta + 1, d_scale_b, state->fp8_b);
        } else {
            fp8_amax_16_kernel<false><<<ga, 256, 0, hs>>>(w, n, k, k, state->fp8_meta + 0);
            fp8_quant_16_kernel<false><<<ga, 256, 0, hs>>>(w, n, k, k, state->fp8_meta + 0, d_scale_a, state->fp8_a);
            fp8_amax_16_kernel<false><<<gb, 256, 0, hs>>>(x, t, k, ldx_eff, state->fp8_meta + 1);
            fp8_quant_16_kernel<false><<<gb, 256, 0, hs>>>(x, t, k, ldx_eff, state->fp8_meta + 1, d_scale_b, state->fp8_b);
        }
    }

    hipblasLtMatmulDesc_t op = nullptr;
    hipblasLtMatrixLayout_t lA = nullptr, lB = nullptr, lC = nullptr;
    auto cleanup = [&] {
        if (op) hipblasLtMatmulDescDestroy(op);
        if (lA) hipblasLtMatrixLayoutDestroy(lA);
        if (lB) hipblasLtMatrixLayoutDestroy(lB);
        if (lC) hipblasLtMatrixLayoutDestroy(lC);
    };
    const hipblasOperation_t tA = HIPBLAS_OP_T, tB = HIPBLAS_OP_N;
    const hipDataType out_type = use_outer ? HIP_R_16BF : HIP_R_32F;
    const int ldc_eff = use_outer ? (int) (2 * ldy) : (int) ldy;
    bool ok = hipblasLtMatmulDescCreate(&op, HIPBLAS_COMPUTE_32F, HIP_R_32F) == HIPBLAS_STATUS_SUCCESS &&
              hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_TRANSA, &tA, sizeof(tA)) == HIPBLAS_STATUS_SUCCESS &&
              hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_TRANSB, &tB, sizeof(tB)) == HIPBLAS_STATUS_SUCCESS;
    if (ok && use_outer) {
        const hipblasLtMatmulMatrixScale_t sm = HIPBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F;
        ok = hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm, sizeof(sm)) == HIPBLAS_STATUS_SUCCESS &&
             hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm, sizeof(sm)) == HIPBLAS_STATUS_SUCCESS;
    }
    ok = ok &&
         hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_scale_a, sizeof(d_scale_a)) == HIPBLAS_STATUS_SUCCESS &&
         hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_scale_b, sizeof(d_scale_b)) == HIPBLAS_STATUS_SUCCESS &&
         hipblasLtMatrixLayoutCreate(&lA, HIP_R_8F_E4M3, (int) k, (int) n, (int) k) == HIPBLAS_STATUS_SUCCESS &&
         hipblasLtMatrixLayoutCreate(&lB, HIP_R_8F_E4M3, (int) k, (int) t, (int) k) == HIPBLAS_STATUS_SUCCESS &&
         hipblasLtMatrixLayoutCreate(&lC, out_type, (int) n, (int) t, ldc_eff) == HIPBLAS_STATUS_SUCCESS;
    if (!ok) {
        cleanup();
        return false;
    }

    uint32_t beta_bits = 0;
    std::memcpy(&beta_bits, &beta, sizeof(beta_bits));
    // Bucket T so slight prompt-length variations (e.g. 17970 vs 17969) hit the cached winning algo without re-tuning.
    const int t_bucket = (t >= 8192 ? 3 : t >= 2048 ? 2 : 1) + (use_outer ? 16 : 0);
    const auto key = std::make_tuple(t_bucket, (int) n, (int) k, ldy == n ? 0 : 1, beta_bits);
    auto it = state->fp8_cache.find(key);
    const float alpha = 1.0f;
    if (it != state->fp8_cache.end() && it->second.supported) {
        size_t req_ws = 0;
        if (hipblaslt_ext::matmulIsAlgoSupported(state->handle, op, &alpha, lA, lB, &beta, lC, lC,
                                                 it->second.algo, req_ws) != HIPBLAS_STATUS_SUCCESS ||
            req_ws > state->workspace_bytes) {
            it = state->fp8_cache.end();
        }
    }
    if (it == state->fp8_cache.end()) {
        HipLtCachedAlgo resolved{};
        hipblasLtMatmulPreference_t pref = nullptr;
        if (hipblasLtMatmulPreferenceCreate(&pref) == HIPBLAS_STATUS_SUCCESS) {
            hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                  &state->workspace_bytes, sizeof(state->workspace_bytes));
            hipblasLtMatmulHeuristicResult_t res[8];
            int found = 0;
            if (hipblasLtMatmulAlgoGetHeuristic(state->handle, op, lA, lB, lC, lC, pref, 8, res, &found) ==
                    HIPBLAS_STATUS_SUCCESS && found > 0) {
                if (beta == 0.0f) {
                    double best_ms = 1e9;
                    hipEvent_t e0 = nullptr, e1 = nullptr;
                    (void) hipEventCreate(&e0);
                    (void) hipEventCreate(&e1);
                    const int ncand = std::min(found, 6);
                    for (int i = 0; i < ncand; ++i) {
                        if (res[i].state != HIPBLAS_STATUS_SUCCESS || res[i].workspaceSize > state->workspace_bytes) continue;
                        if (hipblasLtMatmul(state->handle, op, &alpha, state->fp8_a, lA, state->fp8_b, lB, &beta,
                                            y, lC, y, lC, &res[i].algo, state->workspace, state->workspace_bytes, hs) !=
                            HIPBLAS_STATUS_SUCCESS)
                            continue;
                        (void) hipEventRecord(e0, hs);
                        for (int r = 0; r < 2; ++r)
                            (void) hipblasLtMatmul(state->handle, op, &alpha, state->fp8_a, lA, state->fp8_b, lB, &beta,
                                                   y, lC, y, lC, &res[i].algo, state->workspace, state->workspace_bytes, hs);
                        (void) hipEventRecord(e1, hs);
                        (void) hipEventSynchronize(e1);
                        float ms = 1e9f;
                        (void) hipEventElapsedTime(&ms, e0, e1);
                        if (ms < best_ms) {
                            best_ms = ms;
                            resolved.supported = true;
                            resolved.algo = res[i].algo;
                            resolved.workspace_bytes = res[i].workspaceSize;
                        }
                    }
                    if (e0) (void) hipEventDestroy(e0);
                    if (e1) (void) hipEventDestroy(e1);
                } else {
                    for (int i = 0; i < found; ++i) {
                        if (res[i].state == HIPBLAS_STATUS_SUCCESS && res[i].workspaceSize <= state->workspace_bytes) {
                            resolved.supported = true;
                            resolved.algo = res[i].algo;
                            resolved.workspace_bytes = res[i].workspaceSize;
                            break;
                        }
                    }
                }
            }
            hipblasLtMatmulPreferenceDestroy(pref);
        }
        state->fp8_cache[key] = resolved;
        it = state->fp8_cache.find(key);
    }
    if (!it->second.supported) {
        cleanup();
        return false;
    }
    const hipblasStatus_t st = hipblasLtMatmul(state->handle, op, &alpha, state->fp8_a, lA, state->fp8_b, lB, &beta,
                                               y, lC, y, lC, &it->second.algo, state->workspace, state->workspace_bytes, hs);
    cleanup();
    if (st == HIPBLAS_STATUS_SUCCESS) {
        if (use_outer) widen_rows_bf16_inplace<<<(unsigned) t, 256, 0, hs>>>(y, n, ldy);
        ++state->fp8_launches;
        return true;
    }
    it->second.supported = false;
    return false;
}

struct HipLtDescriptors {
    hipblasLtMatmulDesc_t op = nullptr;
    hipblasLtMatrixLayout_t a = nullptr;
    hipblasLtMatrixLayout_t b = nullptr;
    hipblasLtMatrixLayout_t c = nullptr;

    ~HipLtDescriptors() {
        if (op) hipblasLtMatmulDescDestroy(op);
        if (a) hipblasLtMatrixLayoutDestroy(a);
        if (b) hipblasLtMatrixLayoutDestroy(b);
        if (c) hipblasLtMatrixLayoutDestroy(c);
    }

    bool init(hipDataType type, int t, int n, int k, int ldy, int ldb = 0) {
        const hipblasOperation_t trans_a = HIPBLAS_OP_T;
        const hipblasOperation_t trans_b = HIPBLAS_OP_N;
        if (hipblasLtMatmulDescCreate(&op, HIPBLAS_COMPUTE_32F, HIP_R_32F) != HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a)) !=
                HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_TRANSB, &trans_b, sizeof(trans_b)) !=
                HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatrixLayoutCreate(&a, type, k, n, k) != HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatrixLayoutCreate(&b, type, k, t, ldb > k ? ldb : k) != HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatrixLayoutCreate(&c, HIP_R_32F, n, t, ldy) != HIPBLAS_STATUS_SUCCESS) {
            return false;
        }
        return true;
    }
};

// The engine package's own tuning folder (<engine folder>/tuning), for a start that did not come through the launcher (a hand-made
// config, a CLI run): without a table the prompt GEMMs fall back to plain hipBLAS and a Strix Halo reads prompts at half speed
// (340 against 690 tok/s, IQ3_S 4K).  The launcher sets STRATA_HIPBLASLT_TUNING itself; this is the same table found by the engine.
std::string own_tuning_dir() {
#if defined(_WIN32)
    char p[4096] = {};
    const DWORD n = GetModuleFileNameA(nullptr, p, (DWORD) sizeof(p));
    std::string s(p, n);
    const size_t k = s.find_last_of("\\/");
    return k == std::string::npos ? std::string() : s.substr(0, k + 1) + "tuning/";
#else
    char p[4096] = {};
    const ssize_t n = readlink("/proc/self/exe", p, sizeof(p) - 1);
    std::string s(p, n > 0 ? (size_t) n : 0);
    const size_t k = s.find_last_of('/');
    return k == std::string::npos ? std::string() : s.substr(0, k + 1) + "tuning/";
#endif
}

std::unique_ptr<HipLtState> create_hipblaslt_state(void* workspace, size_t workspace_bytes) {
    std::string path_own;
    const char* path = std::getenv("STRATA_HIPBLASLT_TUNING");
    bool from_package = false, table_forced = false;
    if (!path || !*path) {
        const char* sw = std::getenv("STRATA_HIPBLASLT_TABLE");     // the launcher's switch (strata_control/hipblaslt_tuning.py): off / on / auto
        std::string low = sw != nullptr ? sw : "";                   // trimmed and lower case, as the launcher reads it
        while (!low.empty() && std::isspace((unsigned char) low.back())) low.pop_back();
        while (!low.empty() && std::isspace((unsigned char) low.front())) low.erase(low.begin());
        for (char& ch : low) ch = (char) std::tolower((unsigned char) ch);
        const auto word = [&](std::initializer_list<const char*> ws) {
            for (const char* w : ws) if (low == w) return true;
            return false;
        };
        if (word({"off", "0", "no", "false", "none", "disable", "disabled"})) return nullptr;   // never the packaged table
        table_forced = word({"on", "1", "yes", "true", "force", "enable", "enabled"});          // any card that has a table beside the engine
        from_package = true;                                          // the file is found below, once the card and the version are known
    }

    auto state = std::make_unique<HipLtState>();
    state->workspace = workspace;
    // ROCm 10.2.0 Known Issue: hipBLASLt 1.5.0 workspace sizes > UINT32_MAX trigger 32-bit internal overflow / UB.
    state->workspace_bytes = std::min<size_t>(workspace_bytes, static_cast<size_t>(UINT32_MAX));
    if (hipblasLtCreate(&state->handle) != HIPBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "prefill gemm: hipBLASLt handle creation failed; using hipBLASEx\n");
        return nullptr;
    }

    int version = 0;
    if (hipblasLtGetVersion(state->handle, &version) != HIPBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "prefill gemm: hipBLASLt version query failed; using hipBLASEx\n");
        return nullptr;
    }
    int device = 0;
    hipDeviceProp_t properties{};
    if (hipGetDevice(&device) != hipSuccess || hipGetDeviceProperties(&properties, device) != hipSuccess) {
        std::fprintf(stderr, "prefill gemm: HIP device query failed; using hipBLASEx\n");
        return nullptr;
    }
    std::string arch(properties.gcnArchName);
    const auto suffix = arch.find(':');
    if (suffix != std::string::npos) arch.resize(suffix);
    state->is_gfx12 = strata::kernels::gfx_arch_is_gfx12(arch.c_str());

    bool cwsr_safe = true;
#if defined(__linux__)
    if (arch == "gfx1103") {
        auto read_small = [](const char* file) -> std::string {
            std::ifstream in(file);
            if (!in) return {};
            std::ostringstream os;
            os << in.rdbuf();
            return os.str();
        };
        const int cwsr_val = strata::prefill::hipblaslt::parse_cwsr_enable_value(
            read_small("/sys/module/amdgpu/parameters/cwsr_enable"));
        const bool cmd_off = strata::prefill::hipblaslt::cmdline_has_cwsr_disabled(read_small("/proc/cmdline"));
        cwsr_safe = strata::prefill::hipblaslt::gfx1103_hipblaslt_cwsr_safe(arch, true, cwsr_val, cmd_off);
    }
#endif

    if (from_package) {
        // Unset or "auto": gfx11 matrix-core parts (RX 7000 discrete RDNA3 + Strix Halo / 780M / 890M gfx1150) take a matching
        // packaged tuning table automatically unless STRATA_GFX11_DEFAULTS=0 (on RX 7900 XTX, 128K prompt +82%: 926 -> 1,687 tok/s);
        // gfx12 parts keep the opt-in STRATA_HIPBLASLT_TABLE=on rule.
        const char* off11 = std::getenv("STRATA_GFX11_DEFAULTS");
        const bool g11_auto = !(off11 != nullptr && off11[0] == '0') && strata::kernels::gfx_arch_is_gfx11_wmma(arch.c_str());
        if (!table_forced && arch != "gfx1151" && !g11_auto) {
            if (state->is_gfx12 && (pf_i8_gfx12_on() || pf_fp8_gfx12_on())) return state;
            return nullptr;
        }
        if (!table_forced && !cwsr_safe) {
            std::fprintf(stderr, "prefill gemm: gfx1103 hipBLASLt tuning table skipped because amdgpu.cwsr_enable is not 0 "
                                 "(#6132/#6574); add amdgpu.cwsr_enable=0 to kernel cmdline or set STRATA_HIPBLASLT_TABLE=on "
                                 "to force; using hipBLASEx\n");
            return nullptr;
        }
        const std::string dir = own_tuning_dir();
        if (dir.empty()) return nullptr;
        path_own = dir + arch + "-hipblaslt-" + std::to_string(version) + ".txt";
        std::FILE* f = std::fopen(path_own.c_str(), "rb");
        if (f != nullptr) {
            std::fclose(f);
        } else {
            // ROCm 10.2+ (hipBLASLt >= 100500): allow a V2 kernel-name table calibrated on >= 100500 when no exact version file exists.
            path_own.clear();
            int best_v = -1;
            const std::string prefix = arch + "-hipblaslt-";
            std::error_code ec;
            if (version >= 100500) {
                for (const auto& ent : std::filesystem::directory_iterator(dir, ec)) {
                    if (!ent.is_regular_file(ec)) continue;
                    const std::string nm = ent.path().filename().string();
                    if (nm.rfind(prefix, 0) != 0 || nm.size() <= prefix.size() + 4 || nm.substr(nm.size() - 4) != ".txt") continue;
                    const int fv = std::atoi(nm.c_str() + prefix.size());
                    if (fv < 100500 || fv <= best_v) continue;
                    strata::prefill::hipblaslt::TuningTable probe;
                    std::string perr;
                    if (probe.load(ent.path().string(), arch, version, perr) && probe.format_version() == 2) {
                        best_v = fv;
                        path_own = ent.path().string();
                    }
                }
            }
            if (path_own.empty()) return nullptr;
        }
        path = path_own.c_str();
    }
    if (!cwsr_safe) {
        std::fprintf(stderr, "prefill gemm: WARNING: loading hipBLASLt tuning table on gfx1103 while amdgpu.cwsr_enable is not 0 "
                             "(#6132/#6574); if warm-up resets the GPU, add amdgpu.cwsr_enable=0 to kernel cmdline\n");
    }
    std::string error;
    if (!state->table.load(path, arch, version, error)) {
        std::fprintf(stderr, "prefill gemm: %s; using hipBLASEx\n", error.c_str());
        return nullptr;
    }
    std::fprintf(stderr, "prefill gemm: hipBLASLt tuning enabled (%zu rows, %s, version %d)\n",
                 state->table.rows().size(), arch.c_str(), version);
    return state;
}

HipLtCachedAlgo resolve_hipblaslt_algo(HipLtState& state, strata::prefill::hipblaslt::InputType type, int t,
                                       int n, int k, int ldy, float beta) {
    uint32_t beta_bits = 0;
    static_assert(sizeof(beta_bits) == sizeof(beta));
    std::memcpy(&beta_bits, &beta, sizeof(beta));
    const HipLtCallKey key{type, t, n, k, ldy, beta_bits};
    const auto cached = state.cache.find(key);
    if (cached != state.cache.end()) return cached->second;

    HipLtCachedAlgo resolved;
    const bool verbose = std::getenv("STRATA_HIPBLASLT_VERBOSE") != nullptr;
    const auto* row = state.table.closest(type, n, k, ldy, t);
    if (!row) {
        if (verbose) {
            std::fprintf(stderr, "prefill gemm: Lt fallback; no calibration for dtype=%s T=%d N=%d K=%d ldy=%d\n",
                         type == strata::prefill::hipblaslt::InputType::bf16 ? "bf16" : "f16", t, n, k, ldy);
        }
        return state.cache.emplace(key, resolved).first->second;
    }

    HipLtDescriptors desc;
    const hipDataType input_type = type == strata::prefill::hipblaslt::InputType::bf16 ? HIP_R_16BF : HIP_R_16F;
    if (!desc.init(input_type, t, n, k, ldy)) {
        return state.cache.emplace(key, resolved).first->second;
    }

    std::vector<int> solution_ids{row->solution_id};
    std::vector<hipblasLtMatmulHeuristicResult_t> candidates;
        if (hipblaslt_ext::getAlgosFromIndex(state.handle, solution_ids, candidates) != HIPBLAS_STATUS_SUCCESS ||
        candidates.empty() || candidates.front().state != HIPBLAS_STATUS_SUCCESS ||
        hipblaslt_ext::getIndexFromAlgo(candidates.front().algo) != row->solution_id) {
        if (verbose) {
            std::fprintf(stderr, "prefill gemm: Lt fallback; solution %d unavailable for T=%d N=%d K=%d ldy=%d\n",
                         row->solution_id, t, n, k, ldy);
        }
        return state.cache.emplace(key, resolved).first->second;
    }

    auto algo = candidates.front().algo;
#if defined(HIPBLASLT_VERSION_MAJOR) && (HIPBLASLT_VERSION_MAJOR * 100000 + HIPBLASLT_VERSION_MINOR * 100 + HIPBLASLT_VERSION_PATCH >= 100500)
    if (!row->kernel_name.empty()) {
        const std::string actual_name = hipblaslt_ext::getKernelNameFromAlgo(state.handle, algo);
        if (!actual_name.empty() && actual_name != row->kernel_name) {
            if (verbose) {
                std::fprintf(stderr, "prefill gemm: Lt fallback; solution %d kernel '%s' != V2 expected '%s'\n",
                             row->solution_id, actual_name.c_str(), row->kernel_name.c_str());
            }
            return state.cache.emplace(key, resolved).first->second;
        }
    }
#endif

    const float alpha = 1.0f;
    size_t required_workspace = 0;
    if (hipblaslt_ext::matmulIsAlgoSupported(state.handle, desc.op, &alpha, desc.a, desc.b, &beta, desc.c, desc.c,
                                             algo, required_workspace) != HIPBLAS_STATUS_SUCCESS) {
        if (verbose) {
            std::fprintf(stderr, "prefill gemm: Lt fallback; solution %d rejects actual T=%d N=%d K=%d ldy=%d beta=%.9g\n",
                         row->solution_id, t, n, k, ldy, beta);
        }
        return state.cache.emplace(key, resolved).first->second;
    }

    resolved.supported = true;
    resolved.algo = algo;
    resolved.workspace_bytes = required_workspace;
    if (verbose) {
        std::fprintf(stderr,
                     "prefill gemm: Lt solution=%d dtype=%s T=%d N=%d K=%d ldy=%d beta=%.9g workspace=%zu\n",
                     row->solution_id, type == strata::prefill::hipblaslt::InputType::bf16 ? "bf16" : "f16", t, n,
                     k, ldy, beta, required_workspace);
    }
    return state.cache.emplace(key, resolved).first->second;
}

// the hipBLASLt solution index the tuning table gives this call (-1: none / unsupported)
int hipblaslt_solution_for(void* opaque_state, strata::prefill::hipblaslt::InputType type, int64_t t, int64_t n, int64_t k,
                           int64_t ldy, float beta) {
    auto* state = static_cast<HipLtState*>(opaque_state);
    if (!state || t <= 0 || n <= 0 || k <= 0 || t > INT_MAX || n > INT_MAX || k > INT_MAX || ldy > INT_MAX || ldy < n) return -1;
    const auto resolved = resolve_hipblaslt_algo(*state, type, (int) t, (int) n, (int) k, (int) ldy, beta);
    if (!resolved.supported || resolved.workspace_bytes > state->workspace_bytes) return -1;
    auto algo = resolved.algo;
    return hipblaslt_ext::getIndexFromAlgo(algo);
}

bool try_gfx12_i8(void* opaque_state, bool is_bf16, const uint16_t* x, const uint16_t* w, float* y,
                  int64_t t, int64_t n, int64_t k, int64_t ldy, float beta, void* stream, int64_t ldx = 0,
                  const I8XCacheRef* xcache = nullptr, bool out_f16 = false) {
    auto* state = static_cast<HipLtState*>(opaque_state);
    if (!state || t <= 0 || n <= 0 || k <= 0 || t > INT_MAX || n > INT_MAX || k > INT_MAX || ldy > INT_MAX || ldy < n)
        return false;
    return try_gfx12_i8_wmma(state, is_bf16, x, w, y, t, n, k, ldy, beta, stream, ldx, xcache, out_f16);
}

bool gfx12_i8_ready(void* opaque_state) {
    auto* state = static_cast<HipLtState*>(opaque_state);
    return state != nullptr && state->is_gfx12 && pf_i8_gfx12_on();
}

bool try_gfx12_hc_down_i8_silu(void* opaque_state, const int8_t* x_i8, const float* x_sc,
                               const uint8_t* w_q8_t32, const uint16_t* w_bf16, uint16_t* lo16,
                               int64_t t, int64_t n, int64_t k, bool out_f16, void* stream) {
    auto* state = static_cast<HipLtState*>(opaque_state);
    if (!state || !state->is_gfx12 || !pf_i8_gfx12_on()) return false;
    if (t <= 0 || n <= 0 || k <= 0 || (k & 255) != 0 || (n & 7) != 0) return false;
    if (!x_i8 || !x_sc || !lo16 || ((reinterpret_cast<uintptr_t>(x_i8) | reinterpret_cast<uintptr_t>(lo16)) & 15u) != 0)
        return false;
    const size_t nblk = (size_t) (k >> 8);
    const size_t bytes_a = (size_t) n * (size_t) k;
    if (bytes_a > (64ull << 20)) return false;
    if (!ensure_fp8_bufs(*state, bytes_a, 16u, (size_t) n * nblk, 16u)) return false;
    hipStream_t hs = (hipStream_t) stream;
    int8_t* dA = reinterpret_cast<int8_t*>(state->fp8_a);
    float* sA = state->fp8_sa_vec;
    if (w_q8_t32 != nullptr && strata::kernels::fused_gr_hc_soa_has(w_q8_t32) && (n & 31) == 0) {
        const size_t nwarps = (size_t) (n >> 5) * nblk;
        const unsigned ga = (unsigned) ((nwarps + 7u) >> 3);
        q8_t32_to_i8_blk256_kernel<<<ga, 256, 0, hs>>>(w_q8_t32, (int) n, (int) k, sA, dA);
    } else if (w_q8_t32 != nullptr) {
        const size_t nwarps = (size_t) n * nblk;
        const unsigned ga = (unsigned) ((nwarps + 7u) >> 3);
        q8_0_raw_to_i8_blk256_kernel<<<ga, 256, 0, hs>>>(w_q8_t32, (int) n, (int) k, sA, dA);
    } else if (w_bf16 != nullptr && (reinterpret_cast<uintptr_t>(w_bf16) & 15u) == 0) {
        const unsigned ga = (unsigned) (((size_t) n * nblk + 7u) >> 3);
        i8_blk128_quant_kernel<true, 256><<<ga, 256, 0, hs>>>(w_bf16, n, k, k, sA, dA);
    } else {
        return false;
    }
    const unsigned grid = (unsigned) (((n + 127) >> 7) * ((t + 127) >> 7));
    if (out_f16) {
        gemm_i8_blk128_wmma_g12_db<false, 4, 2><<<grid, 256, 0, hs>>>(
            dA, x_i8, sA, x_sc, reinterpret_cast<float*>(lo16), (int) n, (int) t, (int) k, (int) n, 0.0f);
    } else {
        gemm_i8_blk128_wmma_g12_db<false, 4, 1><<<grid, 256, 0, hs>>>(
            dA, x_i8, sA, x_sc, reinterpret_cast<float*>(lo16), (int) n, (int) t, (int) k, (int) n, 0.0f);
    }
    return hipGetLastError() == hipSuccess;
}

bool try_hipblaslt(void* opaque_state, strata::prefill::hipblaslt::InputType type, const uint16_t* x,
                   const uint16_t* w, float* y, int64_t t, int64_t n, int64_t k, int64_t ldy, float beta,
                   void* stream, int64_t ldx = 0, const I8XCacheRef* xcache = nullptr, bool skip_i8 = false) {
    auto* state = static_cast<HipLtState*>(opaque_state);
    if (!state || t <= 0 || n <= 0 || k <= 0 || t > INT_MAX || n > INT_MAX || k > INT_MAX || ldy > INT_MAX ||
        ldy < n) {
        return false;
    }
    if (!skip_i8 && try_gfx12_i8_wmma(state, type == strata::prefill::hipblaslt::InputType::bf16, x, w, y, t, n, k, ldy, beta,
                          stream, ldx, xcache)) {
        return true;
    }
    if (try_hipblaslt_fp8(state, type == strata::prefill::hipblaslt::InputType::bf16, x, w, y, t, n, k, ldy, beta,
                          stream, ldx)) {
        return true;
    }
    const auto resolved = resolve_hipblaslt_algo(*state, type, (int) t, (int) n, (int) k, (int) ldy, beta);
    if (!resolved.supported) {
        ++state->fallbacks;
        state->fallback_shapes.emplace(type, (int) t, (int) n, (int) k, (int) ldy);
        return false;
    }
    if (resolved.workspace_bytes > state->workspace_bytes) {
        ++state->fallbacks;
        state->fallback_shapes.emplace(type, (int) t, (int) n, (int) k, (int) ldy);
        if (std::getenv("STRATA_HIPBLASLT_VERBOSE")) {
            std::fprintf(stderr, "prefill gemm: Lt fallback; solution needs %zu workspace bytes, have %zu\n",
                         resolved.workspace_bytes, state->workspace_bytes);
        }
        return false;
    }

    HipLtDescriptors desc;
    const hipDataType input_type = type == strata::prefill::hipblaslt::InputType::bf16 ? HIP_R_16BF : HIP_R_16F;
    if (!desc.init(input_type, (int) t, (int) n, (int) k, (int) ldy, (int) ldx)) return false;
    const float alpha = 1.0f;
    const hipblasStatus_t status = hipblasLtMatmul(state->handle, desc.op, &alpha, w, desc.a, x, desc.b, &beta, y,
                                                   desc.c, y, desc.c, &resolved.algo, state->workspace,
                                                   state->workspace_bytes, (hipStream_t) stream);
    if (status == HIPBLAS_STATUS_SUCCESS) {
        ++state->lt_launches;
        return true;
    }

    std::fprintf(stderr, "prefill gemm: hipBLASLt launch failed with status %d for T=%lld N=%lld K=%lld ldy=%lld; "
                         "dropping shape and falling back to hipBLASEx\n",
                 (int) status, (long long) t, (long long) n, (long long) k, (long long) ldy);
    if (beta != 0.0f && !strata::prefill::hipblaslt::hipblaslt_prelaunch_error((int) status)) {
        std::fprintf(stderr, "prefill gemm: refusing a fallback after hipBLASLt failed with nonzero beta\n");
        std::exit(1);
    }
    auto* mutable_state = static_cast<HipLtState*>(opaque_state);
    uint32_t beta_bits = 0;
    std::memcpy(&beta_bits, &beta, sizeof(beta_bits));
    auto cached = mutable_state->cache.find(HipLtCallKey{type, (int) t, (int) n, (int) k, (int) ldy, beta_bits});
    if (cached != mutable_state->cache.end()) cached->second.supported = false;
    ++mutable_state->fallbacks;
    mutable_state->fallback_shapes.emplace(type, (int) t, (int) n, (int) k, (int) ldy);
    return false;
}
#endif

#if defined(__HIPCC__) && defined(STRATA_ROCBLAS_AVAILABLE)
// The rocBLAS solution table of f16_inplace (STRATA_ROCBLAS_TUNING: a table file, or a directory holding
// <arch>-rocblas-<version>.txt for this card and rocBLAS build; src/prefill/rocblas_tuning.hpp).  rocBLAS's own
// pick for some shapes is up to 6x slower than the best kernel it holds for them (gfx1030: tools/hip/tune_rocblas.cpp).
struct RocBlasState {
    rocblas_handle handle = nullptr;
    strata::prefill::rocblas_tuning::Table table;
    struct Pick { bool tuned = false; int solution = 0; int refusals = 0; };
    std::map<std::tuple<int, int, int, int>, Pick> cache;   // (T, N, K, ldy) -> the solution to run, or the default
    uint64_t tuned_launches = 0;
    uint64_t fallbacks = 0;

    ~RocBlasState() {
        if (std::getenv("STRATA_ROCBLAS_VERBOSE")) {
            std::fprintf(stderr, "prefill gemm: rocBLAS tuning summary tuned_launches=%llu fallbacks=%llu\n",
                         (unsigned long long) tuned_launches, (unsigned long long) fallbacks);
        }
        if (handle) rocblas_destroy_handle(handle);
    }
};

std::unique_ptr<RocBlasState> create_rocblas_state(void* stream) {
    const char* path = std::getenv("STRATA_ROCBLAS_TUNING");
    if (!path || !*path) return nullptr;
    auto state = std::make_unique<RocBlasState>();
    if (rocblas_create_handle(&state->handle) != rocblas_status_success) {
        std::fprintf(stderr, "prefill gemm: rocBLAS handle creation failed; its default kernels run\n");
        return nullptr;
    }
    rocblas_set_stream(state->handle, (hipStream_t) stream);
    char version[128] = {0};
    if (rocblas_get_version_string(version, sizeof version) != rocblas_status_success) {
        std::fprintf(stderr, "prefill gemm: rocBLAS version query failed; its default kernels run\n");
        return nullptr;
    }
    int device = 0;
    hipDeviceProp_t properties{};
    if (hipGetDevice(&device) != hipSuccess || hipGetDeviceProperties(&properties, device) != hipSuccess) {
        std::fprintf(stderr, "prefill gemm: HIP device query failed; rocBLAS's default kernels run\n");
        return nullptr;
    }
    std::string arch(properties.gcnArchName);
    if (const auto suffix = arch.find(':'); suffix != std::string::npos) arch.resize(suffix);
    std::filesystem::path file(path);
    std::error_code ec;
    if (std::filesystem::is_directory(file, ec)) {
        // the table of this card and this rocBLAS build (its version string, trailing dots dropped)
        std::string tag(version);
        while (!tag.empty() && tag.back() == '.') tag.pop_back();
        file /= arch + "-rocblas-" + tag + ".txt";
    }
    // The community-made tables (strata/core/amd_community.hpp) load only with STRATA_AMD_COMMUNITY_TUNING on (the default).
    if (!strata::amd_community::rocblas_table_allowed(arch, version)) {
        std::fprintf(stderr, "prefill gemm: the rocBLAS table for %s / %s is community-made and STRATA_AMD_COMMUNITY_TUNING=0; "
                             "rocBLAS's default kernels run\n", arch.c_str(), version);
        return nullptr;
    }
    std::string error;
    if (!state->table.load(file.string(), arch, version, error)) {
        std::fprintf(stderr, "prefill gemm: %s (%s); rocBLAS's default kernels run\n", error.c_str(),
                     file.string().c_str());
        return nullptr;
    }
    // rocBLAS loads its kernel library on the first product through a handle; a solution-index call before that
    // fails (rocblas_status_internal_error) although the index is valid.  One tiny default product opens it.
    {
        uint16_t* tiny = nullptr;
        if (hipMalloc(&tiny, 4 * 64 * 64 * 2) == hipSuccess) {
            const float one = 1.0f, zero = 0.0f;
            (void) rocblas_gemm_ex(state->handle, rocblas_operation_transpose, rocblas_operation_none, 64, 64, 64, &one,
                                   tiny, rocblas_datatype_f16_r, 64, tiny + 64 * 64, rocblas_datatype_f16_r, 64, &zero,
                                   tiny + 2 * 64 * 64, rocblas_datatype_f16_r, 128, tiny + 2 * 64 * 64,
                                   rocblas_datatype_f16_r, 128, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
            (void) hipStreamSynchronize((hipStream_t) stream);
            (void) hipFree(tiny);
        }
    }
    size_t tuned_rows = 0;
    for (const auto& row : state->table.rows()) tuned_rows += row.tuned ? 1 : 0;
    std::fprintf(stderr, "prefill gemm: rocBLAS tuning enabled (%zu rows, %zu with a solution, %s, rocBLAS %s)\n",
                 state->table.rows().size(), tuned_rows, arch.c_str(), version);
    return state;
}

// Gemm::f16_inplace's product through the table's solution for its shape.  False when the shape has no row, or the
// launch was refused (then the default kernel runs, and for that shape from now on).
bool try_rocblas_f16o(void* opaque_state, const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N,
                      int64_t K, int64_t ldy) {
    auto* state = static_cast<RocBlasState*>(opaque_state);
    if (!state || T <= 0 || N <= 0 || K <= 0 || T > INT_MAX || N > INT_MAX || K > INT_MAX || ldy > INT_MAX / 2) return false;
    const auto key = std::make_tuple((int) T, (int) N, (int) K, (int) ldy);
    auto it = state->cache.find(key);
    if (it == state->cache.end()) {
        RocBlasState::Pick pick;
        if (const auto* row = state->table.closest((int) N, (int) K, (int) ldy, (int) T); row && row->tuned) {
            pick.tuned = true;
            pick.solution = row->solution;
        }
        if (std::getenv("STRATA_ROCBLAS_VERBOSE")) {
            if (pick.tuned)
                std::fprintf(stderr, "prefill gemm: rocBLAS solution %d for T=%lld N=%lld K=%lld ldy=%lld\n",
                             pick.solution, (long long) T, (long long) N, (long long) K, (long long) ldy);
            else
                std::fprintf(stderr, "prefill gemm: rocBLAS default kernel; no row for T=%lld N=%lld K=%lld ldy=%lld\n",
                             (long long) T, (long long) N, (long long) K, (long long) ldy);
        }
        it = state->cache.emplace(key, pick).first;
    }
    if (!it->second.tuned) return false;
    const float one = 1.0f, zero = 0.0f;
    const rocblas_status status = rocblas_gemm_ex(
        state->handle, rocblas_operation_transpose, rocblas_operation_none, (int) N, (int) T, (int) K, &one, W,
        rocblas_datatype_f16_r, (int) K, X, rocblas_datatype_f16_r, (int) K, &zero, Y, rocblas_datatype_f16_r,
        (int) (2 * ldy), Y, rocblas_datatype_f16_r, (int) (2 * ldy), rocblas_datatype_f32_r,
        rocblas_gemm_algo_solution_index, it->second.solution, 0);
    if (status == rocblas_status_success) {
        ++state->tuned_launches;
        return true;
    }
    // A refusal writes nothing (the default kernel runs now).  The first one can be rocBLAS still setting up for the
    // kernel (its device workspace: seen as invalid_value once, success after); a solution refused three times is
    // dropped for this shape.
    ++state->fallbacks;
    if (++it->second.refusals >= 3) {
        std::fprintf(stderr, "prefill gemm: rocBLAS solution %d refused (status %d) for T=%lld N=%lld K=%lld ldy=%lld "
                             "three times; the default kernel runs for this shape\n", it->second.solution, (int) status,
                     (long long) T, (long long) N, (long long) K, (long long) ldy);
        it->second.tuned = false;
    } else if (std::getenv("STRATA_ROCBLAS_VERBOSE")) {
        std::fprintf(stderr, "prefill gemm: rocBLAS solution %d refused (status %d) for T=%lld N=%lld K=%lld ldy=%lld; "
                             "the default kernel this time\n", it->second.solution, (int) status, (long long) T,
                     (long long) N, (long long) K, (long long) ldy);
    }
    return false;
}
#endif

}  // namespace

bool prompt_f16() {
#if defined(__HIPCC__)
    constexpr int kMaxDev = 64;
    static std::atomic<int8_t> cached[kMaxDev] = {};   // 0 unknown, 1 off, 2 on
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= kMaxDev) { (void) hipGetLastError(); return false; }
    if (const int8_t c = cached[dev].load(std::memory_order_relaxed)) return c == 2;
    // (#835) STRATA_HIP_PROMPT_F16=1 turns it on.  It changes the prompt path's numbers (an FP16 rounding of each 16-bit GEMM's output), so a card
    // gets it unasked only where it was measured: the Radeon 780M (gfx1103, integrated, Linux) and the discrete RX 6000 cards (gfx1030 / 1031 / 1032, #5151;
    // strata::core::prompt_f16_resolve), where =0 is the way back.
    const char* e = std::getenv("STRATA_HIP_PROMPT_F16");
    hipDeviceProp_t p{};
    if (hipGetDeviceProperties(&p, dev) != hipSuccess) { (void) hipGetLastError(); p.gcnArchName[0] = 0; p.integrated = 0; }
#if defined(_WIN32)
    constexpr bool kWin = true;
#else
    constexpr bool kWin = false;
#endif
    const bool on = strata::core::prompt_f16_resolve(e, p.gcnArchName, p.integrated != 0, kWin);
    if (on && e != nullptr) std::fprintf(stderr, "strata prefill: HIP device %d%s%s - STRATA_HIP_PROMPT_F16=1: the prompt's 16-bit GEMMs run FP16 in and out "
                                 "(rocBLAS is tuned only for that on gfx103x; not bit-identical to the default)%s",
                         dev, p.gcnArchName[0] ? " " : "", p.gcnArchName, "\n");
    else if (on && std::strncmp(p.gcnArchName, "gfx103", 6) == 0)
        std::fprintf(stderr, "strata prefill: HIP device %d %s - the prompt's 16-bit GEMMs run FP16 in and out by default here (rocBLAS is tuned for that on "
                             "gfx103x; STRATA_HIP_PROMPT_F16=0 keeps the old route)%s", dev, p.gcnArchName, "\n");
    // (#5151: the start-up tip that asked gfx103x owners to set STRATA_HIP_PROMPT_F16=1 is gone: users never set variables.  On a discrete RX 6000 card the
    // FP16 route is the default now (prompt_f16_resolve): against the exact FP32 products it is no further from exact than the old route and 11-14 % faster.)
    cached[dev].store(on ? 2 : 1, std::memory_order_relaxed);
    return on;
#else
    return false;
#endif
}

// A padded X (ldx > K) no kernel took: its rows copied to a contiguous FP16 buffer of stride K.  Grown, never shrunk
// (one buffer per Gemm; a padded X only arrives from STRATA_PF_PAD's producers).  One 2-D copy: the same values, and
// the ordinary paths below then read them exactly as if the producer had written them unpadded.
const uint16_t* Gemm::unpad_x(const uint16_t* X, int64_t T, int64_t K, int64_t ldx) {
    if (X == nullptr || T <= 0 || K <= 0 || ldx <= K) return nullptr;
    const int64_t need = T * K;
    if (need > unpadded_x_elems_) {
        if (unpadded_x_ != nullptr) { cudaFree(unpadded_x_); unpadded_x_ = nullptr; unpadded_x_elems_ = 0; }
        void* p = nullptr;
        if (cudaMalloc(&p, (size_t) need * sizeof(uint16_t)) != cudaSuccess) { cudaGetLastError(); return nullptr; }
        unpadded_x_ = (uint16_t*) p;
        unpadded_x_elems_ = need;
    }
    if (cudaMemcpy2DAsync(unpadded_x_, (size_t) K * sizeof(uint16_t), X, (size_t) ldx * sizeof(uint16_t),
                          (size_t) K * sizeof(uint16_t), (size_t) T, cudaMemcpyDeviceToDevice,
                          (cudaStream_t) stream_) != cudaSuccess) {
        cudaGetLastError();
        return nullptr;
    }
    return unpadded_x_;
}

bool gemm_dequant_side() {
#if defined(__HIPCC__)
    return false;
#else
    static const bool on = [] { const char* v = std::getenv("STRATA_DEQUANT_SIDE"); return v && v[0] == '1'; }();
    return on;
#endif
}

Gemm::~Gemm() {
    for (W16Entry& e : w16_) if (e.d) (void) cudaFree(e.d);
    for (void* e : side_ready_)
        if (e) (void) cudaEventDestroy((cudaEvent_t) e);
    for (void* e : side_free_)
        if (e) (void) cudaEventDestroy((cudaEvent_t) e);
    if (side_stream_) (void) cudaStreamDestroy((cudaStream_t) side_stream_);
#if defined(STRATA_PREFILL_MMQ) && defined(__HIPCC__)
    delete static_cast<strata::prefill::mmq::Context*>(mmq_ctx_);
    if (mmq_buf_) cudaFree(mmq_buf_);
#endif
#if defined(__HIPCC__) && defined(STRATA_HIPBLASLT_AVAILABLE)
    delete static_cast<HipLtState*>(hipblaslt_state_);
#endif
#if defined(__HIPCC__) && defined(STRATA_ROCBLAS_AVAILABLE)
    delete static_cast<RocBlasState*>(rocblas_state_);
#endif
#if !defined(__HIPCC__) && defined(STRATA_CUBLASLT_MXFP8)
    delete static_cast<strata::prefill::mxfp8::State*>(mxfp8_state_);
#endif
    if (handle_) cublasDestroy((cublasHandle_t) handle_);
    if (tc_w_) cudaFree(tc_w_);
    if (tc_x_) cudaFree(tc_x_);
    if (unpadded_x_) cudaFree(unpadded_x_);
    if (!external_) {
        if (scratch_) cudaFree(scratch_);
        if (workspace_) cudaFree(workspace_);
    }
}

bool Gemm::init_external(void* stream, uint16_t* scratch, int64_t scratch_elems, void* workspace, size_t ws_bytes,
                         std::string& err) {
    cublasHandle_t h = nullptr;
    if (const cublasStatus_t s = cublasCreate(&h); s != CUBLAS_STATUS_SUCCESS) {
        err = "prefill gemm: cublasCreate: cuBLAS status " + std::to_string((int) s);
        return false;
    }
    handle_ = h;
    stream_ = stream;
    external_ = true;
    note(cublasSetStream(h, (cudaStream_t) stream), "cublasSetStream");
    workspace_ = workspace;
    ws_bytes_ = ws_bytes;
    note(cublasSetWorkspace(h, workspace_, ws_bytes), "cublasSetWorkspace");
    note(cublasSetMathMode(h, CUBLAS_DEFAULT_MATH), "cublasSetMathMode");
    scratch_ = scratch;
    scratch_elems_ = scratch_elems;
#if defined(__HIPCC__) && defined(STRATA_HIPBLASLT_AVAILABLE)
    hipblaslt_state_ = create_hipblaslt_state(workspace_, ws_bytes).release();
#endif
#if defined(__HIPCC__) && defined(STRATA_ROCBLAS_AVAILABLE)
    rocblas_state_ = create_rocblas_state(stream).release();
#endif
    return true;
}

void Gemm::rebind(uint16_t* scratch, int64_t scratch_elems, void* workspace, size_t ws_bytes) {
    scratch_ = scratch;
    scratch_elems_ = scratch_elems;
    workspace_ = workspace;
    ws_bytes_ = ws_bytes;
    cublasSetWorkspace((cublasHandle_t) handle_, workspace_, ws_bytes);
#if defined(__HIPCC__) && defined(STRATA_HIPBLASLT_AVAILABLE)
    if (hipblaslt_state_) {
        auto* state = static_cast<HipLtState*>(hipblaslt_state_);
        state->workspace = workspace_;
        state->workspace_bytes = ws_bytes;
    }
#endif
#if !defined(__HIPCC__) && defined(STRATA_CUBLASLT_MXFP8)
    if (mxfp8_state_) {
        static_cast<strata::prefill::mxfp8::State*>(mxfp8_state_)->rebind_ws(workspace_, ws_bytes);
    }
#endif
}

bool Gemm::set_dequant_side(uint16_t* scratch2, std::string& err) {
    side_scratch_ = scratch2;
    side_cur_ = 0;
    if (scratch2 == nullptr) return true;
    if (side_stream_ == nullptr) {   // once: the stream and the four events outlive every rebind
        cudaStream_t s = nullptr;
        if (const cudaError_t e = cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking); e != cudaSuccess) {
            err = std::string("prefill gemm: dequant side stream: ") + cudaGetErrorString(e);
            side_scratch_ = nullptr;
            return false;
        }
        side_stream_ = s;
        for (int i = 0; i < 2; ++i) {
            cudaEvent_t r = nullptr, f = nullptr;
            const bool made = cudaEventCreateWithFlags(&r, cudaEventDisableTiming) == cudaSuccess &&
                              cudaEventCreateWithFlags(&f, cudaEventDisableTiming) == cudaSuccess;
            side_ready_[i] = r;   // kept even on a failure: the destructor frees what was made
            side_free_[i] = f;
            if (!made) {
                err = "prefill gemm: dequant side events";
                side_scratch_ = nullptr;
                return false;
            }
        }
    }
    // both scratches are free once what the compute stream holds now is done (a rebind follows a stream sync, so
    // this is belt and braces; a wait on an event never recorded would pass anyway)
    for (int i = 0; i < 2; ++i)
        (void) cudaEventRecord((cudaEvent_t) side_free_[i], (cudaStream_t) stream_);
    return true;
}

bool Gemm::init(void* stream, int64_t scratch_elems, std::string& err) {
    // #240: every failure names the call and the real status, so "no VRAM" can be told from a broken install
    cublasHandle_t h = nullptr;
    if (const cublasStatus_t s = cublasCreate(&h); s != CUBLAS_STATUS_SUCCESS) {
        err = "prefill gemm: cublasCreate: cuBLAS status " + std::to_string((int) s);
        return false;
    }
    handle_ = h;
    stream_ = stream;
    note(cublasSetStream(h, (cudaStream_t) stream), "cublasSetStream");
    // A fixed workspace so the handle never allocates on the way (and graphs could capture it later).
    const size_t ws = 32u << 20;
    if (const cudaError_t e = cudaMalloc(&workspace_, ws); e != cudaSuccess) {
        err = std::string("prefill gemm: workspace of 32 MiB: ") + cudaGetErrorString(e);
        return false;
    }
    ws_bytes_ = ws;
    note(cublasSetWorkspace(h, workspace_, ws), "cublasSetWorkspace");
    note(cublasSetMathMode(h, CUBLAS_DEFAULT_MATH), "cublasSetMathMode");
#if defined(__HIPCC__) && defined(STRATA_HIPBLASLT_AVAILABLE)
    hipblaslt_state_ = create_hipblaslt_state(workspace_, ws).release();
#endif
#if defined(__HIPCC__) && defined(STRATA_ROCBLAS_AVAILABLE)
    rocblas_state_ = create_rocblas_state(stream).release();
#endif
    if (scratch_elems > 0) {
        if (const cudaError_t e = cudaMalloc((void**) &scratch_, (size_t) scratch_elems * 2); e != cudaSuccess) {
            err = "prefill gemm: dequant scratch of " + std::to_string(scratch_elems * 2 >> 20) + " MiB: " +
                  cudaGetErrorString(e);
            return false;
        }
    }
    scratch_elems_ = scratch_elems;
    return true;
}

#if !defined(__HIPCC__)
// ---- below sm_80: BF16 GEMMs without BF16 tensor cores (PR #655, #540, #395) ----------------------------------------
// Turing and Volta have no BF16 tensor cores: cublasGemmEx on CUDA_R_16BF inputs falls back to a SIMT fp32 kernel
// (magma_sgemmEx), a fifth of a 4K prompt on an RTX 2080 Ti (#655) and ~10% of a V100's prompt (#540).  BF16 -> FP16
// is exact for every value inside FP16's normal range (the 7-bit mantissa fits in 10 bits); weights and normalized
// activations sit there.  With the FP16 path, the weight is converted once per call and the activations in row
// slices, into the instance's own buffers, and the product runs as the FP16 GEMM (fp32 accumulate) on the tensor
// cores.  Finite values beyond FP16's range are clamped to +-65504 (#540) instead of becoming Inf.  A beta = 1
// product (STRATA_PREFILL_BF16X2's remainder, ~2^-9 of the original, deep in FP16's subnormal band) keeps cuBLAS.
//   Default: on for compute capability 7.0 - 7.4 (Volta: only the experimental STRATA_EXPERIMENTAL_SM60 build runs
//   there), OFF for 7.5 (RTX 20 in the ready-made engine: the sums round differently, so it is opt-in until it has
//   been gated).  STRATA_BF16_TC=1 / =0 turns it on / off on any 7.x card (=2, a test mode: on any card).
// Pascal (6.x) has no tensor cores and cuBLAS has no BF16 GEMM for it (#395, measured NOT_SUPPORTED on a P40): both
// operands are widened to fp32 by an exact shift and the product is cublasSgemm with the same fp32 accumulator.
namespace {
__global__ void bf16_to_f16_kernel(const uint16_t* __restrict__ in, __half* __restrict__ out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float f = __uint_as_float((uint32_t) in[i] << 16);
        if (f > 65504.0f && !isinf(f)) f = 65504.0f;
        else if (f < -65504.0f && !isinf(f)) f = -65504.0f;
        out[i] = __float2half_rn(f);
    }
}
void bf16_to_f16(const uint16_t* in, uint16_t* out, int64_t n, cudaStream_t st) {
    if (n <= 0) return;
    bf16_to_f16_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, st>>>(in, reinterpret_cast<__half*>(out), n);
}
#if defined(STRATA_EXPERIMENTAL_SM60)   // Pascal runs only the experimental build
__global__ void bf16_to_f32_kernel(const uint16_t* __restrict__ in, float* __restrict__ out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __uint_as_float((uint32_t) in[i] << 16);
}
void bf16_to_f32(const uint16_t* in, float* out, int64_t n, cudaStream_t st) {
    if (n <= 0) return;
    bf16_to_f32_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, st>>>(in, out, n);
}
#endif
// The current device's compute capability as 10 * major + minor, per device (a layer split can mix cards); 0: not
// known, read as "not an old card" so a failed query keeps the cuBLAS BF16 call.
int current_cc() {
    static std::atomic<int> cc[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return 0; }
    int v = cc[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        int major = 0, minor = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
            cudaGetLastError();
            return 0;
        }
        v = strata::cc_of(major, minor);
        cc[dev].store(v, std::memory_order_relaxed);
    }
    return v;
}
// 0: cuBLAS's BF16 GEMM, 1: through FP16 (tensor cores), 2: through FP32 (Pascal)
int bf16_path() {
    static const int forced = [] {
        const char* v = std::getenv("STRATA_BF16_TC");
        return v != nullptr && v[0] != '\0' ? std::atoi(v) : -1;
    }();
    const int cc = current_cc();
    if (forced == 2 && cc > 0) return 1;   // a test mode: the FP16 path on any card (gemm_bf16_parity on sm_80+)
    if (cc <= 0 || cc >= 80) return 0;
    if (cc < 70) return 2;
    if (forced >= 0) return forced != 0 ? 1 : 0;
    return cc < 75 ? 1 : 0;
}
bool grow(uint16_t*& p, int64_t& have, int64_t want) {   // `have`, `want`: 2-byte elements
    if (have >= want) return true;
    if (p) cudaFree(p);
    p = nullptr;
    have = 0;
    if (cudaMalloc((void**) &p, (size_t) want * 2) != cudaSuccess) { cudaGetLastError(); p = nullptr; return false; }
    have = want;
    return true;
}
constexpr int64_t kXSliceElems = 16ll << 20;   // 32 MiB of FP16 activations per slice (64 MiB as fp32)

#if defined(STRATA_EXPERIMENTAL_SM60)
// ---- Pascal, opt-in (STRATA_DENSE_F32=1): the dense projections' FP16-operand GEMMs as cublasSgemm ----------------
// Measured on a Tesla P40 (sm_61) with cuBLAS 12.4.5.8 (bench/results/2026-10-12-p40-sm61-kernels).  For FP16
// operands with FP32 sums cuBLAS has two Maxwell kernels there, maxwell_sgemm_fp16_64x64 and _32x128, and picks the
// slow one for most chunk sizes: the 10240 x 2560 qkv projection runs at 7.6 TFLOPS for T 7030-7040 and at 4.3 from
// T 7041 (49 -> 85 ms), and at 4.3-4.6 for two thirds of the T between 256 and 8192; the 12288-row query projection
// likewise.  A 7K-token prompt reads in 16.3 or 19.5 s by its token count.  cublasSgemm on FP32 copies
// (maxwell_sgemm_128x64) runs at 8.4-9.8 TFLOPS for every T from 512 (6.7+ from 256).  The copies are exact
// (FP16 -> FP32), and for the shapes and sizes taken here the two kernels add every output's products in the same
// order: the result is bitwise the cuBLAS FP16 call's (gemm_f32_parity: 5,201 chunk sizes on a P40 with cuBLAS 12.4, a
// measurement of this library, not a guarantee of cuBLAS's; below the sizes taken here - T under
// ~144 at 6144+ rows, under ~408 at 2560 rows - cuBLAS switches one of them to another kernel family and the bits
// differ, so those keep the FP16 call).  The weight goes through the BF16 path's conversion buffer (126 MiB for the
// largest, 21 MiB more than that path's own), the activations through its slices.
// Opt-in, and on Pascal (compute capability 6.x) only: the equality belongs to the cuBLAS build, so run
// gemm_f32_parity with yours before turning it on; newer cards have tensor cores for the FP16 call.
__global__ void f16_to_f32_kernel(const uint16_t* __restrict__ in, float* __restrict__ out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __half2float(__ushort_as_half(in[i]));
}
void f16_to_f32(const uint16_t* in, float* out, int64_t n, cudaStream_t st) {
    if (n <= 0) return;
    f16_to_f32_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, st>>>(in, out, n);
}
int g_dense_f32 = -1;   // gemm_set_dense_f32 (the parity test: 0 / 1 on any card); -1 = STRATA_DENSE_F32
bool dense_f32_on() {
    static const bool env = [] {
        const char* v = std::getenv("STRATA_DENSE_F32");
        return v != nullptr && std::atoi(v) != 0;
    }();
    if (g_dense_f32 >= 0) return g_dense_f32 != 0;
    if (!env) return false;
    const int cc = current_cc();
    return cc >= 60 && cc < 70;
}
// The smallest T taken for a weight of N rows and K columns (0: never): the measured shapes only - the 2560-column
// qkv (10240 rows), query (12288) and gate (6144) projections and the 2560-row output projections (6144 and 4096
// columns), each from a T where the FP32 route (its conversions included) is the faster one or within ~7% of the FP16
// call (the gate projection below ~1300 tokens, the 4096-column output projection near 4096) and well above the T
// where the two stop agreeing bitwise.  Every other shape (a row slice of a weight too) keeps the FP16 call.
int64_t dense_f32_min_t(int64_t N, int64_t K) {
    if (K == 2560 && (N == 10240 || N == 12288)) return 256;
    if (K == 2560 && N == 6144) return 512;
    if (N == 2560 && (K == 6144 || K == 4096)) return 4096;
    return 0;
}
#endif
}  // namespace
#endif
#if !defined(__HIPCC__) && defined(STRATA_EXPERIMENTAL_SM60)
void gemm_set_dense_f32(int mode) { g_dense_f32 = mode; }
#else
void gemm_set_dense_f32(int) {}
#endif
bool Gemm::bf16_hcd_exact(const uint16_t* X, int64_t ldx, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K) {
#if defined(__HIPCC__) && defined(STRATA_HIPBLASLT_AVAILABLE)
    static std::atomic<bool> told{false};
    if (!hipblaslt_state_ || N != 320 || K != 10240 || T < 1) {
        if (N == 320 && K == 10240 && !told.exchange(true))
            std::fprintf(stderr, "strata: STRATA_HCD_EXACT: no hipBLASLt tuning table is loaded, so the exact kernel has nothing to match: "
                                 "the hyper-connection down projection stays on hipBLAS\n");
        return false;
    }
    // The kernel copies hipBLASLt solution 1176 / 1177's summation order, which is only true of the library build the
    // table was calibrated with: take it only when the table makes hipBLASLt pick one of those two for this T.
    const int id = hipblaslt_solution_for(hipblaslt_state_, strata::prefill::hipblaslt::InputType::bf16, T, N, K, N, 0.0f);
    if (id != 1176 && id != 1177) {
        if (T >= 4096 && !told.exchange(true))   // (a short chunk may legitimately get another solution: not worth a line)
            std::fprintf(stderr, "strata: STRATA_HCD_EXACT: the tuning table gives the hyper-connection down projection (N 320, K 10240) "
                                 "solution %d at T %lld, not 1176 / 1177: hipBLASLt runs it (a changed table or library; "
                                 "tools/hip/gfx1151-hipblaslt-100401.txt is the one measured)\n",
                         id, (long long) T);
        return false;
    }
    return strata_pf_hcdown_exact_bf16(X, ldx, W, Y, T, N, K, stream_);
#else
    (void) X; (void) ldx; (void) W; (void) Y; (void) T; (void) N; (void) K;
    return false;
#endif
}

#if defined(__HIPCC__)
// ---- RDNA2 (gfx103x): the prompt path's GEMMs as FP32 SGEMMs ------------------------------------------------------
// The GEMMs here take 16-bit inputs (FP16 or BF16) and write FP32 (rocBLAS's "HS" / "BS" types).  The rocBLAS the engine
// ships has tuned gfx1030 kernels for FP16 -> FP16 ("HH"), int8 and FP32 -> FP32 ("SS") only: every 16-bit-input,
// FP32-output GEMM runs a "fallback" kernel at ~5 TFLOPS.  Measured on an RX 6800 (ROCm 10.2.0a20260930) with the
// engine's exact calls (opA = T, opB = N, fp32 compute): at the Coder's prompt shapes the FP16 GEMMs of one fresh
// 12K-token prompt take 14.1 s, the same GEMMs as SGEMM on widened copies 4.7 s including the widening (e.g.
// N 10240 x T 8192 x K 2560: 86.7 -> 27.7 ms); the BF16 hyper-connection GEMMs 10.9 -> 7.5 ms (N 320, K 10240).
// Widening FP16 / BF16 to FP32 is exact and SGEMM accumulates in FP32 like the native call, so the products are the
// same up to summation order.  The weight is widened once per call, the activations in slices of up to 128 MiB of
// FP32 (an 8,192-token chunk at K = 2560 is one slice).  Small N (< 64: routers, gates) keeps the native call:
// there the widening costs more than the GEMM gains.  If the FP32 buffers cannot be allocated, the native call runs.
//   OPT-IN here: STRATA_RDNA2_SGEMM=1 turns it on for gfx103x devices (other cards keep the native call, also in a
//   mixed layer split); =all turns it on for every AMD card (A/B arms, tests); unset or 0 is the native path.  The
//   author ran it as the gfx103x default (RX 6800 343 -> 534 tok/s); it is not bit-identical to the native call.
namespace {
__global__ void rdna2_bf16_to_f32_kernel(const uint16_t* __restrict__ in, float* __restrict__ out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __uint_as_float((uint32_t) in[i] << 16);
}
__global__ void rdna2_f16_to_f32_kernel(const __half* __restrict__ in, float* __restrict__ out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __half2float(in[i]);
}
void rdna2_widen(const uint16_t* in, float* out, int64_t n, bool bf16, cudaStream_t st) {
    if (n <= 0) return;
    const unsigned blocks = (unsigned) ((n + 255) / 256);
    if (bf16) rdna2_bf16_to_f32_kernel<<<blocks, 256, 0, st>>>(in, out, n);
    else rdna2_f16_to_f32_kernel<<<blocks, 256, 0, st>>>(reinterpret_cast<const __half*>(in), out, n);
}
// whether this GEMM runs as an SGEMM (see above)
bool rdna2_sgemm_on(int64_t N) {
    static const int mode = [] {   // 0 off (unset), 1 gfx103x devices, 2 every AMD device
        const char* v = std::getenv("STRATA_RDNA2_SGEMM");
        if (v == nullptr || v[0] == '\0') return 0;
        if (std::strcmp(v, "all") == 0) return 2;
        return std::atoi(v) > 0 ? 1 : 0;
    }();
    if (mode == 0 || N < 64) return false;
    if (mode == 2) return true;
    static std::atomic<int> arch[64] = {};   // per device: 0 not known, 1 gfx103x, 2 another architecture
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 64) { (void) hipGetLastError(); return false; }
    int v = arch[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, dev) != hipSuccess) { (void) hipGetLastError(); return false; }
        v = std::strncmp(prop.gcnArchName, "gfx103", 6) == 0 ? 1 : 2;
        arch[dev].store(v, std::memory_order_relaxed);
    }
    return v == 1;
}
// `have`, `want`: FP32 elements (the buffers are the instance's 2-byte tc_ buffers, sized in 2-byte elements)
bool rdna2_grow(uint16_t*& p, int64_t& have_u16, int64_t want_f32) {
    const int64_t want = 2 * want_f32;
    if (have_u16 >= want) return true;
    if (p) cudaFree(p);
    p = nullptr;
    have_u16 = 0;
    if (cudaMalloc((void**) &p, (size_t) want * 2) != cudaSuccess) { (void) cudaGetLastError(); p = nullptr; return false; }
    have_u16 = want;
    return true;
}
constexpr int64_t kRdna2SliceF32 = 32ll << 20;   // 128 MiB of FP32 activations per slice
}  // namespace

// Y^T[N, T] (+)= W[N, K] . X^T[K, T] as SGEMMs on FP32 copies; false: not this card / shape, or no buffers (the caller
// runs its native GEMM, nothing was written)
bool Gemm::rdna2_sgemm(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                       float beta, bool bf16) {
    if (K <= 0 || !rdna2_sgemm_on(N)) return false;
    const int64_t rows = std::max<int64_t>(1, std::min<int64_t>(T, kRdna2SliceF32 / K));
    // growing frees a buffer an earlier GEMM on this stream may still read (as the sm_60 FP32 route does)
    if (tc_w_elems_ < 2 * N * K || tc_x_elems_ < 2 * rows * K) (void) hipStreamSynchronize((hipStream_t) stream_);
    if (!rdna2_grow(tc_w_, tc_w_elems_, N * K) || !rdna2_grow(tc_x_, tc_x_elems_, rows * K)) return false;
    float* const wf = reinterpret_cast<float*>(tc_w_);
    float* const xf = reinterpret_cast<float*>(tc_x_);
    const float alpha = 1.0f;
    rdna2_widen(W, wf, N * K, bf16, (cudaStream_t) stream_);
    for (int64_t t0 = 0; t0 < T; t0 += rows) {
        const int64_t n = std::min<int64_t>(rows, T - t0);
        rdna2_widen(X + t0 * K, xf, n * K, bf16, (cudaStream_t) stream_);
        // every slice is a disjoint block of Y, so each gets the caller's beta
        ck(hipblasSgemm((hipblasHandle_t) handle_, HIPBLAS_OP_T, HIPBLAS_OP_N, (int) N, (int) n, (int) K, &alpha, wf,
                        (int) K, xf, (int) K, &beta, Y + t0 * ldy, (int) ldy),
           "hipblasSgemm (RDNA2)");
    }
    return true;
}
#endif

bool Gemm::bf16_converts_x() const {
#if defined(__HIPCC__) || defined(STRATA_EXPERIMENTAL_SM60)
    return false;
#else
    return bf16_path() == 1;
#endif
}
__global__ void f16_to_bf16_kernel(const __half* __restrict__ in, uint16_t* __restrict__ out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = (uint16_t) (__float_as_uint(__half2float(in[i])) >> 16);   // exact: the value was a BF16
}
// sasasin (diagnostic, STRATA_GEMM_SHAPES=1): each new (kind, T, N, K, ldy, beta) of the prompt GEMMs said once
static void gemm_shape_note(const char* kind, int64_t T, int64_t N, int64_t K, int64_t ldy, float beta) {
    static const bool on = [] { const char* v = std::getenv("STRATA_GEMM_SHAPES"); return v && v[0] == '1'; }();
    if (!on) return;
    static std::mutex mu;
    static std::set<std::tuple<std::string, int64_t, int64_t, int64_t, int64_t, float>> seen;
    std::lock_guard<std::mutex> lk(mu);
    if (seen.insert({kind, T, N, K, ldy, beta}).second)
        std::fprintf(stderr, "gemm shape: %s T %lld N %lld K %lld ldy %lld beta %g\n", kind, (long long) T, (long long) N,
                     (long long) K, (long long) ldy, beta);
}
void Gemm::bf16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                float beta, int64_t ldx, bool x_f16) {
    if (T <= 0 || N <= 0) return;
    if (ldy <= 0) ldy = N;
    if (ldx <= K) ldx = 0;
    gemm_shape_note(x_f16 ? "bf16(x f16)" : "bf16", T, N, K, ldy, beta);
#if defined(__HIPCC__) && defined(STRATA_HIPBLASLT_AVAILABLE)
    const I8XCacheRef xc{reuse_x_ptr_, &reuse_x_valid_, &reuse_x_bf16_, &reuse_x_t_, &reuse_x_k_, &reuse_x_ldx_, &reuse_x_blk_};
    if (!x_f16 && !f16_io_ && try_gfx12_i8(hipblaslt_state_, true, X, W, Y, T, N, K, ldy, beta, stream_, ldx, &xc)) return;
#endif
#ifdef STRATA_USE_HIP
    if (ldx == 0 && !x_f16 && !f16_io_ && strata_pf_gemm_small(X, W, Y, T, N, K, ldy, beta, true, stream_)) return;   // sasasin: opt-in, gfx12
#endif
#ifdef STRATA_USE_HIP
    // #313 (opt-in STRATA_WMMA_GEMM=1; STRATA_WMMA_BF16=0 excludes bf16): RDNA3 / RDNA3.5 WMMA dense GEMM, before
    // hipBLASLt; it returns false for shapes it does not take (and off gfx11) and this falls through
    static const bool wmma_on = [] { const char* v = std::getenv("STRATA_WMMA_GEMM"); return v && v[0] != 0 && v[0] != '0'; }();
    static const bool bf16_on = [] { const char* v = std::getenv("STRATA_WMMA_BF16"); return !v || (v[0] != 0 && v[0] != '0'); }();
    if (wmma_on && bf16_on && ldx == 0 && T >= 16 && (beta == 0.0f || beta == 1.0f) &&
        strata_wmma_gemm_bf16(X, W, Y, T, N, K, ldy, beta, stream_)) {
        return;
    }
#endif
#if defined(__HIPCC__)
    if (f16_io_) {   // X is the FP16 image (set_act_f16); W goes through the dequantization scratch as FP16
        // the only accumulating BF16 product is the BF16X2 low part, which bf16x2_mode() turns off with this path
        if (beta != 0.0f) { std::fprintf(stderr, "prefill gemm: an accumulating BF16 GEMM on the FP16 prompt path\n"); std::exit(1); }
        const int64_t rows = std::min<int64_t>(N, scratch_elems_ / K);
        if (rows <= 0) { std::fprintf(stderr, "prefill gemm: scratch too small for K=%lld\n", (long long) K); std::exit(1); }
        for (int64_t r0 = 0; r0 < N; r0 += rows) {
            const int64_t n = std::min(rows, N - r0);
            bf16_to_f16_rows<<<1024, 256, 0, (cudaStream_t) stream_>>>(W + r0 * K, (__half*) scratch_, n * K);
            f16_inplace(X, scratch_, Y + r0, T, n, K, ldy);
        }
        return;
    }
#endif
    const float alpha = 1.0f;
#if defined(__HIPCC__) && defined(STRATA_HIPBLASLT_AVAILABLE)
    if (try_hipblaslt(hipblaslt_state_, strata::prefill::hipblaslt::InputType::bf16, X, W, Y, T, N, K, ldy,
                      beta, stream_, ldx, &xc, i8_skip_)) {
        STRATA_ABSORB_HIPBLAS_STICKY("hipBLASLt bf16");
        return;
    }
#endif
#if defined(__HIPCC__)
    // a padded X (STRATA_PF_PAD, ldx > K) keeps the native call: the widening copies contiguous rows
    if (ldx == 0 && rdna2_sgemm(X, W, Y, T, N, K, ldy, beta, true)) return;
#endif
#if !defined(__HIPCC__)
#if defined(STRATA_EXPERIMENTAL_SM60)
    constexpr bool kPascalPath = true;
#else
    constexpr bool kPascalPath = false;
#endif
    if (const int path = K > 0 ? bf16_path() : 0; (path == 1 && N > 1 && beta == 0.0f) || (path == 2 && kPascalPath)) {
        // FP16 (path 1) or FP32 (path 2, Pascal) copies of the weight and of X, converted in tiles.  Issue #1757: when
        // the buffers did not fit in the VRAM that was left (a stage of a layer split keeps ~100 MiB), this fell through
        // to the raw BF16 cuBLAS call, which a Pascal card answers with CUBLAS_STATUS_INTERNAL_ERROR (14).  Now the
        // weight is converted in tiles of N rows (the whole weight when it fits, as before) and X in slices; a card with
        // no room even for a tile says so.  A single output row stays cuBLAS's GEMV for path 1 (faster than the
        // conversions).  Every tile is a disjoint block of Y, so each gets the caller's beta.
        const int mult = path == 2 ? 2 : 1;   // 2-byte elements per converted value
        int64_t w_rows = N;
        int64_t x_rows = std::max<int64_t>(1, std::min<int64_t>(T, kXSliceElems / K));
        bool fit = false;
        for (;;) {
            if (grow(tc_w_, tc_w_elems_, mult * w_rows * K) && grow(tc_x_, tc_x_elems_, mult * x_rows * K)) { fit = true; break; }
            if (w_rows <= 64 && x_rows <= 64) break;
            w_rows = std::max<int64_t>(std::min<int64_t>(w_rows, 64), w_rows / 2);
            x_rows = std::max<int64_t>(std::min<int64_t>(x_rows, 64), x_rows / 2);
        }
        if (!fit && path == 2) {   // Pascal has no BF16 cuBLAS call to fall back to; Volta keeps its raw one below
            std::fprintf(stderr, "prefill gemm: no GPU memory left for the %s conversion buffers of a %lld x %lld BF16 weight "
                                 "(Pascal cards run the BF16 products through them); free VRAM on this card: raise "
                                 "--vram-reserve-mib, lower --max-context or --kv-resident, or give it fewer layers\n",
                         "FP32", (long long) N, (long long) K);
            std::exit(1);
        }
        if (fit) {
            for (int64_t n0 = 0; n0 < N; n0 += w_rows) {
                const int64_t nn = std::min<int64_t>(w_rows, N - n0);
                if (path == 2) {
#if defined(STRATA_EXPERIMENTAL_SM60)
                    float* const wf = reinterpret_cast<float*>(tc_w_);
                    float* const xf = reinterpret_cast<float*>(tc_x_);
                    bf16_to_f32(W + n0 * K, wf, nn * K, (cudaStream_t) stream_);
                    for (int64_t t0 = 0; t0 < T; t0 += x_rows) {
                        const int64_t n = std::min<int64_t>(x_rows, T - t0);
                        bf16_to_f32(X + t0 * K, xf, n * K, (cudaStream_t) stream_);
                        ck(cublasSgemm((cublasHandle_t) handle_, CUBLAS_OP_T, CUBLAS_OP_N, (int) nn, (int) n, (int) K, &alpha,
                                       wf, (int) K, xf, (int) K, &beta, Y + t0 * ldy + n0, (int) ldy),
                           "cublasSgemm (bf16 on Pascal)");
                    }
#endif
                } else {
                    bf16_to_f16(W + n0 * K, tc_w_, nn * K, (cudaStream_t) stream_);
                    for (int64_t t0 = 0; t0 < T; t0 += x_rows) {
                        const int64_t n = std::min<int64_t>(x_rows, T - t0);
                        if (x_f16) {   // already the converted values (the same slices: the same GEMMs)
                            f16(X + t0 * K, tc_w_, Y + t0 * ldy + n0, n, nn, K, ldy, beta);
                        } else {
                            bf16_to_f16(X + t0 * K, tc_x_, n * K, (cudaStream_t) stream_);
                            f16(tc_x_, tc_w_, Y + t0 * ldy + n0, n, nn, K, ldy, beta);
                        }
                    }
                }
            }
            return;
        }
    }
#endif
#if !defined(__HIPCC__)
    if (x_f16) {   // not the tensor-core path after all (one output row, or no room): X back to BF16, a slice at a time
        const int64_t x_rows = std::max<int64_t>(1, std::min<int64_t>(T, kXSliceElems / K));
        if (!grow(tc_x_, tc_x_elems_, x_rows * K)) {
            std::fprintf(stderr, "prefill gemm: no GPU memory for converting an FP16 image back to BF16\n");
            std::exit(1);
        }
        for (int64_t t0 = 0; t0 < T; t0 += x_rows) {
            const int64_t n = std::min<int64_t>(x_rows, T - t0);
            f16_to_bf16_kernel<<<(unsigned) ((n * K + 255) / 256), 256, 0, (cudaStream_t) stream_>>>(
                reinterpret_cast<const __half*>(X + t0 * K), tc_x_, n * K);
            bf16(tc_x_, W, Y + t0 * ldy, n, N, K, ldy, beta, 0, false);
        }
        return;
    }
#endif
#if !defined(__HIPCC__) && defined(STRATA_CUBLASLT_MXFP8)
    if ((ldx == 0 || ldx == K) && T >= 128 && N >= 128 && K >= 128 && (N & 15) == 0 && (K & 31) == 0 &&
        strata::prefill::mxfp8::enabled()) {
        auto* ms = static_cast<strata::prefill::mxfp8::State*>(mxfp8_state_);
        if (ms == nullptr) {
            ms = new strata::prefill::mxfp8::State();
            mxfp8_state_ = ms;
        }
        const void* w_key = mxfp8_nocache_ ? nullptr : (const void*) W;
        if (ms->init(workspace_, ws_bytes_) &&
            ms->run_16(X, !x_f16, w_key, -2, W, true, Y, T, N, K, ldy, beta, (cudaStream_t) stream_, nullptr, nullptr,
                       nullptr)) {
            const int64_t T_al = T & ~15ll;
            const int64_t T_rem = T - T_al;
            if (T_rem > 0) {
                const int64_t ldy_eff = ldy > 0 ? ldy : N;
                bf16(X + T_al * K, W, Y + T_al * ldy_eff, T_rem, N, K, ldy, beta, ldx, x_f16);
            }
            return;
        }
    }
#endif
    // Column-major view: Y^T[N, T] = W[N, K] (stored K x N col-major, transposed) . X^T[K, T].
    ck(cublasGemmEx((cublasHandle_t) handle_, CUBLAS_OP_T, CUBLAS_OP_N, (int) N, (int) T, (int) K, &alpha, W,
                    CUDA_R_16BF, (int) K, X, CUDA_R_16BF, (int) (ldx ? ldx : K), &beta, Y, CUDA_R_32F, (int) ldy,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
       "cublasGemmEx");
    STRATA_ABSORB_HIPBLAS_STICKY("cublasGemmEx");
}

void Gemm::f16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
               float beta) {
    if (T <= 0 || N <= 0) return;
    if (ldy <= 0) ldy = N;
    gemm_shape_note("f16", T, N, K, ldy, beta);
#if defined(__HIPCC__) && defined(STRATA_HIPBLASLT_AVAILABLE)
    const I8XCacheRef xc{reuse_x_ptr_, &reuse_x_valid_, &reuse_x_bf16_, &reuse_x_t_, &reuse_x_k_, &reuse_x_ldx_, &reuse_x_blk_};
    if (!f16_io_ && try_gfx12_i8(hipblaslt_state_, false, X, W, Y, T, N, K, ldy, beta, stream_, 0, &xc)) return;
#endif
#ifdef STRATA_USE_HIP
    if (strata_pf_gemm_small(X, W, Y, T, N, K, ldy, beta, false, stream_)) return;   // sasasin: opt-in, gfx12
#endif
#ifdef STRATA_USE_HIP
    // #313 (opt-in STRATA_WMMA_GEMM=1): RDNA3 / RDNA3.5 WMMA dense GEMM, before hipBLASLt (falls through when false)
    static const bool wmma_on = [] { const char* v = std::getenv("STRATA_WMMA_GEMM"); return v && v[0] != 0 && v[0] != '0'; }();
    static const bool pf_on = [] { const char* v = std::getenv("STRATA_PF_GEMM"); return v && v[0] == '1'; }();
    static const int64_t pf_min_t = [] { const char* v = std::getenv("STRATA_PF_SWITCH_MIN_T"); return v ? (int64_t) std::atoll(v) : (int64_t) 0; }();
    if (pf_on && T >= pf_min_t && strata_pf_gemm_f16(X, W, Y, T, N, K, ldy, beta, stream_)) return;   // S23: opt-in
    if (wmma_on && T >= 16 && (beta == 0.0f || beta == 1.0f) &&
        strata_wmma_gemm_f16(X, W, Y, T, N, K, ldy, beta, stream_)) {
        return;
    }
#endif
#if defined(__HIPCC__)
    if (f16_io_ && beta == 0.0f) { f16_inplace(X, W, Y, T, N, K, ldy); return; }
#endif
    const float alpha = 1.0f;
#if defined(__HIPCC__) && defined(STRATA_HIPBLASLT_AVAILABLE)
    if (try_hipblaslt(hipblaslt_state_, strata::prefill::hipblaslt::InputType::f16, X, W, Y, T, N, K, ldy,
                      beta, stream_, 0, &xc)) {
        STRATA_ABSORB_HIPBLAS_STICKY("hipBLASLt f16");
        return;
    }
#endif
#if !defined(__HIPCC__) && defined(STRATA_EXPERIMENTAL_SM60)
    // Pascal, STRATA_DENSE_F32=1: cublasSgemm on FP32 copies (dense_f32_on above: where it is bitwise the FP16 call)
    if (const int64_t min_t = beta == 0.0f ? dense_f32_min_t(N, K) : 0; min_t > 0 && T >= min_t && dense_f32_on()) {
        const int64_t n_sl = (T * K + kXSliceElems - 1) / kXSliceElems;   // even slices of at most 64 MiB as fp32
        const int64_t x_rows = (T + n_sl - 1) / n_sl;
        // grow() frees a buffer an earlier GEMM on this stream may still read
        if (tc_w_elems_ < 2 * N * K || tc_x_elems_ < 2 * x_rows * K) cudaStreamSynchronize((cudaStream_t) stream_);
        if (grow(tc_w_, tc_w_elems_, 2 * N * K) && grow(tc_x_, tc_x_elems_, 2 * x_rows * K)) {
            static bool said = false;
            if (!said) {
                said = true;
                std::fprintf(stderr, "prefill gemm: the dense projections' FP16 GEMMs run as cublasSgemm on FP32 copies "
                                     "(STRATA_DENSE_F32=1; gemm_f32_parity checks the bits against this cuBLAS)\n");
            }
            float* const wf = reinterpret_cast<float*>(tc_w_);
            float* const xf = reinterpret_cast<float*>(tc_x_);
            f16_to_f32(W, wf, N * K, (cudaStream_t) stream_);
            for (int64_t t0 = 0; t0 < T; t0 += x_rows) {
                const int64_t n = std::min<int64_t>(x_rows, T - t0);
                f16_to_f32(X + t0 * K, xf, n * K, (cudaStream_t) stream_);
                ck(cublasSgemm((cublasHandle_t) handle_, CUBLAS_OP_T, CUBLAS_OP_N, (int) N, (int) n, (int) K, &alpha, wf, (int) K,
                               xf, (int) K, &beta, Y + t0 * ldy, (int) ldy),
                   "cublasSgemm (FP16 operands, STRATA_DENSE_F32)");
            }
            return;
        }
        cudaGetLastError();   // no room for the copies: the FP16 call below
    }
#endif
#if defined(__HIPCC__)
    if (rdna2_sgemm(X, W, Y, T, N, K, ldy, beta, false)) return;
#endif
#if !defined(__HIPCC__)
    const auto f16_gemm = [&](cublasGemmAlgo_t algo) {
        return cublasGemmEx((cublasHandle_t) handle_, CUBLAS_OP_T, CUBLAS_OP_N, (int) N, (int) T, (int) K, &alpha,
                            W, CUDA_R_16F, (int) K, X, CUDA_R_16F, (int) K, &beta, Y, CUDA_R_32F, (int) ldy,
                            CUBLAS_COMPUTE_32F, algo);
    };
    // Issue #1650: with a second CUDA device initialized in the process, cuBLAS 12 answers the default algorithm of a
    // few shapes - narrow ones, and the set moves with K - with CUBLAS_STATUS_INTERNAL_ERROR; a fixed algorithm keeps
    // a kernel that state does not break.  Only the shapes that fail are moved (the failing call itself is harmless);
    // the wide shapes, for which the fixed algorithms are markedly slower, stay on the default.
    const int64_t shape = ((int64_t) K << 32) | (uint32_t) N;
    cublasGemmAlgo_t algo = CUBLAS_GEMM_DEFAULT;
    for (int i = 0; i < f16_algo_n_; ++i)
        if (f16_algo_shape_[i] == shape) { algo = CUBLAS_GEMM_ALGO2; break; }
    cublasStatus_t st = f16_gemm(algo);
    if (st == CUBLAS_STATUS_INTERNAL_ERROR && algo == CUBLAS_GEMM_DEFAULT) {
        if (f16_algo_n_ < kF16AlgoSlots) f16_algo_shape_[f16_algo_n_++] = shape;
        st = f16_gemm(CUBLAS_GEMM_ALGO2);
    }
    ck(st, "cublasGemmEx f16");
#else
    ck(cublasGemmEx((cublasHandle_t) handle_, CUBLAS_OP_T, CUBLAS_OP_N, (int) N, (int) T, (int) K, &alpha, W,
                    CUDA_R_16F, (int) K, X, CUDA_R_16F, (int) K, &beta, Y, CUDA_R_32F, (int) ldy,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
       "cublasGemmEx f16");
#endif
    STRATA_ABSORB_HIPBLAS_STICKY("cublasGemmEx f16");
}

#if defined(STRATA_PREFILL_MMQ) && defined(__HIPCC__)
bool Gemm::native_mmq(const uint16_t* X, int type, const void* W, float* Y, int64_t T, int64_t N, int64_t K,
                      int64_t ldy) {
    namespace mmq = strata::prefill::mmq;
    constexpr int64_t kRows = 1024, kMaxK = 8192;
    static const bool enabled = [] {
        const char* e = std::getenv("STRATA_DENSE_MMQ");
        return e && e[0] == '1';
    }();
    if (!enabled || mmq_failed_ || !mmq::built() || !mmq::fits(type, N)) return false;
    // K must be a multiple of 256: llama.cpp's MMQ loads the weights in 256-value K chunks, and the
    // chunk past a partial row reads past the row (the next row's bytes - or, for the last weight
    // row, bytes past the tensor, which no caller guarantees to be zeros). The MoE path is safe
    // because its gather buffers carry a zeroed tail; a dense tensor is passed as-is, so a K that
    // is not a full chunk multiple (e.g. the 640-value shared-expert down: 20 blocks of 32) stays on
    // the dequantize + cuBLAS path.
    if (K > kMaxK || K % 256 != 0) return false;
    int64_t R = scratch_elems_ / (2 * K);   // FP32 activations for a chunk fit in the FP16 dequant scratch
    if (R > kRows) R = kRows;
    if (R > T) R = T;
    if (R < 1) return false;
    if (ldy <= 0) ldy = N;

    const auto up = [](size_t v) { return (v + 255) & ~(size_t) 255; };
    // The row table is read past its end by llama.cpp's MMQ (mul_mat_q: a whole J-column tile from the start of each tile, J up to 128; the stream-k fixup:
    // up to roundup(max_rows, J) from the expert's first row): kRows + the margin of mmq_ids_margin.hpp (max_rows <= kRows), the identity written over all of it.
    // Exact, with only the 256 bytes of the bounds after it, a tile of 112 columns on a full chunk read 384 bytes past the table, 128 past the allocation.
    const size_t ids_rows = (size_t) mmq::mmq_ids_table_rows((uint64_t) kRows, (uint64_t) kRows);
    const size_t ident_off = up(mmq::q8_bytes(kRows, kMaxK));
    const size_t bounds_off = ident_off + up(ids_rows * 4);
    if (!mmq_buf_) {
        if (cudaMalloc(&mmq_buf_, bounds_off + 256) != cudaSuccess) {
            cudaGetLastError();
            mmq_failed_ = true;
            return false;
        }
        mmq_ctx_ = new mmq::Context();
        mmq::iota((int32_t*) ((uint8_t*) mmq_buf_ + ident_off), (int64_t) ids_rows, stream_);
        std::fprintf(stderr, "prefill gemm: dense MMQ on (STRATA_DENSE_MMQ=1)\n");
    }
    void* xq = mmq_buf_;
    const int32_t* ident = (const int32_t*) ((uint8_t*) mmq_buf_ + ident_off);
    int32_t* bounds = (int32_t*) ((uint8_t*) mmq_buf_ + bounds_off);
    float* xf = (float*) scratch_;
    auto* ctx = static_cast<mmq::Context*>(mmq_ctx_);

    for (int64_t r0 = 0; r0 < T; r0 += R) {
        const int64_t rows = (T - r0 < R) ? T - r0 : R;
        mmq::f16_to_f32(X + r0 * K, xf, rows * K, stream_);
        mmq::quantize(xf, nullptr, xq, type, K, K, rows, stream_);
        mmq::set_bounds(bounds, (int32_t) rows, stream_);
        mmq::Product p;
        p.w = W;
        p.type = type;
        p.w_rows = N;
        p.w_cols = K;
        p.expert_bytes = mmq::matrix_bytes(type, N, K);
        p.n = 1;
        p.xq = xq;
        p.bounds = bounds;
        p.ids = ident;
        p.total_rows = rows;
        p.max_rows = rows;
        p.dst = Y + r0 * ldy;
        p.ld_dst = ldy;
        ctx->run(p, stream_);
    }
    return true;
}
#endif
void Gemm::f16_inplace(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy) {
#if defined(__HIPCC__)
    const float one = 1.0f, zero = 0.0f;
    bool done = false;
#if defined(STRATA_ROCBLAS_AVAILABLE)
    done = try_rocblas_f16o(rocblas_state_, X, W, Y, T, N, K, ldy);   // the table's kernel for this shape, if any
#endif
    if (!done) {
        ck(cublasGemmEx((cublasHandle_t) handle_, CUBLAS_OP_T, CUBLAS_OP_N, (int) N, (int) T, (int) K, &one, W,
                        CUDA_R_16F, (int) K, X, CUDA_R_16F, (int) K, &zero, Y, CUDA_R_16F, (int) (2 * ldy),
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
           "cublasGemmEx f16 out");
    }
    static const bool dbg_nan = std::getenv("STRATA_DBG_NAN") != nullptr;
    widen_rows_f16<<<(unsigned) T, 256, 0, (cudaStream_t) stream_>>>(Y, N, ldy, dbg_nan ? 1 : 0);
    if (dbg_nan) {   // debug only: a sync per GEMM
        unsigned long long bad = 0, zero_count = 0;
        (void) hipStreamSynchronize((hipStream_t) stream_);
        if (hipMemcpyFromSymbol(&bad, HIP_SYMBOL(g_f16_nonfinite), sizeof bad) == hipSuccess && bad != 0) {
            std::fprintf(stderr, "strata prefill: STRATA_DBG_NAN: %llu non-finite FP16 GEMM outputs (T=%lld N=%lld K=%lld; FP16 ends at 65504)%s",
                         bad, (long long) T, (long long) N, (long long) K, "\n");
            (void) hipMemcpyToSymbol(HIP_SYMBOL(g_f16_nonfinite), &zero_count, sizeof zero_count);
        }
    }
#else
    (void) X; (void) W; (void) Y; (void) T; (void) N; (void) K; (void) ldy;
#endif
}

void Gemm::native(const uint16_t* X, int ggml_type, const void* W_blocks, float* Y, int64_t T, int64_t N, int64_t K,
                  int64_t ldy, float beta, int64_t ldx) {
    {
        char kind[40];
        std::snprintf(kind, sizeof kind, "native type %d ldx %lld", ggml_type, (long long) ldx);
        gemm_shape_note(kind, T, N, K, ldy > 0 ? ldy : N, beta);
    }
#ifdef STRATA_USE_HIP
    // S23 (opt-in STRATA_PF_PAD=1, with STRATA_PF_GEMM=1 on chunks of STRATA_PF_SWITCH_MIN_T+ tokens): the weight
    // dequantized into the scratch with row stride K + 64 halves, so no 4 KB-multiple stride camps on the memory
    // channels (gemm_probe8: K 6144 19 -> 29 TFLOPS from W alone, 35 with X padded too).  Bitwise the same products.
    static const bool pad_on = [] { const char* v = std::getenv("STRATA_PF_PAD"); return v && v[0] == '1'; }();
    static const bool pf_on = [] { const char* v = std::getenv("STRATA_PF_GEMM"); return v && v[0] == '1'; }();
    static const int64_t pf_min_t = [] { const char* v = std::getenv("STRATA_PF_SWITCH_MIN_T"); return v ? (int64_t) std::atoll(v) : (int64_t) 0; }();
    // (strata_pf_padded_gemm_available(): the CURRENT device runs the padded gfx11 product.  On a gfx1151 + gfx1201 split the process-wide switch
    // is on for both stages; the gfx12 stage would dequantize the weight padded, find no product, and do it again unpadded below.)
    if (pad_on && pf_on && T >= pf_min_t && T >= 64 && N >= 512 && K % 32 == 0 && N * (K + 64) <= scratch_elems_ &&
        strata_pf_padded_gemm_available()) {
        const int64_t ldw = K + 64;
        if (strata::kernels::dequant_f16_ld(ggml_type, W_blocks, 0, N, K, ldw, scratch_, stream_) &&
            strata_pf_gemm_f16_ld(X, ldx > 0 ? ldx : K, scratch_, ldw, Y, T, N, K, ldy, beta, stream_)) {
            return;
        }
    }
#endif
    if (ldx > 0 && ldx != K) {
#ifdef STRATA_USE_HIP
        // X arrived padded but the weight cannot be (an i-quant without a strided dequant, or the scratch is too
        // small for N x (K + 64)): the weight unpadded, X read at its stride - the same products, the same bits
        const int64_t rows = scratch_elems_ / K;
        bool ok = rows > 0 && strata_pf_padded_gemm_available();
        if (ldy <= 0) ldy = N;
        for (int64_t r0 = 0; ok && r0 < N; r0 += rows) {
            const int64_t n = (N - r0 < rows) ? N - r0 : rows;
            strata::kernels::dequant_f16(ggml_type, W_blocks, r0, n, K, scratch_, stream_);
            ok = strata_pf_gemm_f16_ld(X, ldx, scratch_, K, Y + r0, T, n, K, ldy, beta, stream_);
        }
        if (ok) return;
#endif
        // Nothing took a padded X: the padded product is the gfx11 matrix cores' (STRATA_PF_PAD asks
        // strata_pf_padded_gemm_available() before padding now, so this is a stale producer or another card's
        // activation).  Copy the rows unpadded and run the ordinary paths - the same products, the same bits - rather
        // than ending the engine.
        const uint16_t* Xu = unpad_x(X, T, K, ldx);
        if (Xu != nullptr) {
            native(Xu, ggml_type, W_blocks, Y, T, N, K, ldy, beta, 0);
            return;
        }
        std::fprintf(stderr, "prefill gemm: a padded X (ldx %lld, K %lld) has no path on this card and could not be "
                             "copied unpadded (no device memory)\n", (long long) ldx, (long long) K);
        std::exit(1);
    }
#if defined(STRATA_PREFILL_MMQ) && defined(__HIPCC__)
    if (beta == 0.0f && (ldx == 0 || ldx == K) && native_mmq(X, ggml_type, W_blocks, Y, T, N, K, ldy)) return;
#endif
#if !defined(__HIPCC__)
    if (ggml_type == 40 && (ldx == 0 || ldx == K) &&
        strata::prefill::dense_fp4_tc::gemm_f16_nvfp4(X, W_blocks, Y, T, N, K, ldy, beta, stream_)) {
        return;
    }
#endif
#if !defined(__HIPCC__) && defined(STRATA_CUBLASLT_MXFP8)
    if ((ldx == 0 || ldx == K) && T >= 128 && N >= 128 && K >= 128 && (N & 15) == 0 && (K & 31) == 0 &&
        N * K <= scratch_elems_ && strata::prefill::mxfp8::enabled()) {
        auto* ms = static_cast<strata::prefill::mxfp8::State*>(mxfp8_state_);
        if (ms == nullptr) {
            ms = new strata::prefill::mxfp8::State();
            mxfp8_state_ = ms;
        }
        struct DeqCtx {
            int type;
            const void* w;
            int64_t n, k;
            void* st;
            void* side_ready;
            void* side_free;
            bool used_scratch = false;
        } dctx{ggml_type, W_blocks, N, K, stream_, side_scratch_ ? side_ready_[0] : nullptr,
               side_scratch_ ? side_free_[0] : nullptr, false};
        auto deq_fn = [](void* p, uint16_t* dst) -> bool {
            auto* c = static_cast<DeqCtx*>(p);
            if (c->side_ready) (void) cudaStreamWaitEvent((cudaStream_t) c->st, (cudaEvent_t) c->side_ready, 0);
            strata::kernels::dequant_f16(c->type, c->w, 0, c->n, c->k, dst, c->st);
            c->used_scratch = true;
            return true;
        };
        if (ms->init(workspace_, ws_bytes_) &&
            ms->run_16(X, false, W_blocks, ggml_type, nullptr, false, Y, T, N, K, ldy, beta, (cudaStream_t) stream_,
                       deq_fn, &dctx, scratch_)) {
            if (dctx.used_scratch && dctx.side_free)
                (void) cudaEventRecord((cudaEvent_t) dctx.side_free, (cudaStream_t) stream_);
            const int64_t T_al = T & ~15ll;
            const int64_t T_rem = T - T_al;
            if (T_rem > 0) {
                const int64_t ldy_eff = ldy > 0 ? ldy : N;
                native(X + T_al * K, ggml_type, W_blocks, Y + T_al * ldy_eff, T_rem, N, K, ldy, beta, ldx);
            }
            return;
        }
        if (dctx.used_scratch && dctx.side_free)
            (void) cudaEventRecord((cudaEvent_t) dctx.side_free, (cudaStream_t) stream_);
    }
#endif
#ifndef STRATA_USE_HIP
    // The FP16 weight kept on the device after its first dequant.  NOT bit-exact against the uncached sliced form on every
    // card (see the default below): off unless STRATA_PF_W16_CACHE_MIB is set.  When on it is sized by the card, never by the user.  It takes only VRAM nobody else holds: a weight is
    // cached while the card keeps kW16AutoReserve free afterwards (the MTP prompt capture, the batch windows and a long
    // prompt's buffers are allocated later, out of that room; a replica with 309 MiB free ran out of memory at 14K tokens),
    // so a card whose expert cache fills it caches nothing and a card with room (all experts resident) caches what the
    // prompt path uses (~6 GB for Qwen3.8).  STRATA_PF_W16_CACHE_MIB=N is an explicit budget (2 GiB kept free, as before),
    // =0 turns it off.
    if (w16_budget_ < 0) {
        const char* v = std::getenv("STRATA_PF_W16_CACHE_MIB");
        if (v != nullptr && std::strcmp(v, "auto") == 0) {
            // STRATA_PF_W16_CACHE_MIB=auto (tester switch, round0212 item 7): the automatic sizing - weights are cached while the card
            // keeps kW16AutoReserve free afterwards, so a card whose expert cache fills it caches nothing.  Not bit-exact (see below),
            // so it is not the default until the owner says yes.
            w16_budget_ = 16ll << 30;
            w16_reserve_ = kW16AutoReserve;
        } else if (v != nullptr) {
            w16_budget_ = (int64_t) std::atoll(v) * (1ll << 20);
            w16_reserve_ = 2ll << 30;
        } else {
            // INT3 turned the default off (11-01) because gemm_dequant_side_parity failed with it on sm_86 / sm_120 / sm_121.  That test builds its Gemm
            // with a 10.5 M-element scratch, smaller than four of its weights, so uncached those take the sliced path (several GEMMs) and cached they
            // take one full-N GEMM: not the engine.  The engine's scratch is GEMM_SCRATCH = 32 M elements and every dense projection of Qwen3.8
            // (largest attn_q, 31.5 M) fits it, so cached and uncached are the same GEMM on the same FP16 values (gemm_w16_parity: the engine's scratch,
            // shapes and types, bitwise).  Round0212 item 7: on when the engine says so (set_w16_auto_default: Linux CUDA with batch slots), else off
            // as in v0.2.9.  It takes only VRAM beyond kW16AutoReserve, so a card whose expert cache fills it caches nothing.  =0 turns it off.
            w16_budget_ = w16_auto_default_().load() ? (16ll << 30) : 0;
            w16_reserve_ = kW16AutoReserve;
        }
    }
    if (w16_budget_ > 0 && !side_scratch_) {
        const int64_t bytes = N * K * 2;
        uint16_t* cw = nullptr;
        for (const W16Entry& e : w16_)
            if (e.p == W_blocks && e.type == ggml_type && e.n == N && e.k == K) { cw = e.d; break; }
        if (cw == nullptr && w16_used_ + bytes <= w16_budget_) {
            size_t fb = 0, tb = 0;
            if (cudaMemGetInfo(&fb, &tb) == cudaSuccess && fb > (size_t) bytes + (size_t) w16_reserve_ &&
                cudaMalloc((void**) &cw, (size_t) bytes) == cudaSuccess) {
                strata::kernels::dequant_f16(ggml_type, W_blocks, 0, N, K, cw, stream_);
                w16_.push_back({W_blocks, ggml_type, N, K, cw});
                w16_used_ += bytes;
            } else {
                (void) cudaGetLastError();
                cw = nullptr;
                if (w16_budget_ > 0 && !w16_logged_) {
                    w16_logged_ = true;
                    std::fprintf(stderr, "strata prefill: FP16 weight cache %lld MiB (the card keeps %lld MiB free; STRATA_PF_W16_CACHE_MIB=0 turns it off)\n",
                                 (long long) (w16_used_ >> 20), (long long) (w16_reserve_ >> 20));
                }
                w16_budget_ = w16_used_ > 0 ? w16_used_ : 0;   // out of room: stop trying
            }
        }
        if (cw != nullptr) {
            f16(X, cw, Y, T, N, K, ldy, beta);
            return;
        }
    }
#endif
    if (N * K > scratch_elems_) {
        // Too large for the scratch at once: in row slices.
        const int64_t rows = scratch_elems_ / K;
        if (rows <= 0) { std::fprintf(stderr, "prefill gemm: scratch too small for K=%lld\n", (long long) K); std::exit(1); }
        if (ldy <= 0) ldy = N;
        for (int64_t r0 = 0; r0 < N; r0 += rows) {
            const int64_t n = (N - r0 < rows) ? N - r0 : rows;
            strata::kernels::dequant_f16(ggml_type, W_blocks, r0, n, K, scratch_, stream_);
            f16(X, scratch_, Y + r0, T, n, K, ldy, beta);
        }
        // the side stream's next dequant into scratch_ waits for these slices' reads and writes of it
        if (side_scratch_) (void) cudaEventRecord((cudaEvent_t) side_free_[0], (cudaStream_t) stream_);
        return;
    }
    if (side_scratch_) {
        // STRATA_DEQUANT_SIDE: the dequant on the side stream, into the scratch the compute stream read last but one.
        // free[cur] -> dequant -> ready[cur] -> GEMM -> free[cur] orders the dequant after the GEMM that last read
        // this scratch and the GEMM after the dequant that filled it, so every read and write of a scratch is where
        // the serial form had it - the same kernels, the same bits - and the dequant runs while the kernels queued
        // ahead of this GEMM do.
        uint16_t* const s = side_cur_ == 0 ? scratch_ : side_scratch_;
        (void) cudaStreamWaitEvent((cudaStream_t) side_stream_, (cudaEvent_t) side_free_[side_cur_], 0);
        strata::kernels::dequant_f16(ggml_type, W_blocks, 0, N, K, s, side_stream_);
        (void) cudaEventRecord((cudaEvent_t) side_ready_[side_cur_], (cudaStream_t) side_stream_);
        (void) cudaStreamWaitEvent((cudaStream_t) stream_, (cudaEvent_t) side_ready_[side_cur_], 0);
        f16(X, s, Y, T, N, K, ldy, beta);
        (void) cudaEventRecord((cudaEvent_t) side_free_[side_cur_], (cudaStream_t) stream_);
        side_cur_ ^= 1;
        return;
    }
    strata::kernels::dequant_f16(ggml_type, W_blocks, 0, N, K, scratch_, stream_);
    f16(X, scratch_, Y, T, N, K, ldy, beta);
}

bool Gemm::try_native_f16out(const uint16_t* X, int ggml_type, const void* W_blocks, uint16_t* Y_f16, int64_t T,
                             int64_t N, int64_t K, int64_t ldy, int64_t ldx) {
#if defined(__HIPCC__) && defined(STRATA_HIPBLASLT_AVAILABLE)
    if (hipblaslt_state_ == nullptr || !pf_i8_gfx12_on() || f16_io_ || side_scratch_ != nullptr) return false;
    if (T < 512 || N < 640 || K < 1024 || K > 2560 || (K & 63) != 0 || N * K > scratch_elems_) return false;
    if (ldx > 0 && ldx != K) return false;
    const int64_t ldy_eff = ldy > 0 ? ldy : N;
    if (ldy_eff < N || (reinterpret_cast<uintptr_t>(Y_f16) & 15u) != 0) return false;
    strata::kernels::dequant_f16(ggml_type, W_blocks, 0, N, K, scratch_, stream_);
    const I8XCacheRef xc{reuse_x_ptr_, &reuse_x_valid_, &reuse_x_bf16_, &reuse_x_t_, &reuse_x_k_, &reuse_x_ldx_, &reuse_x_blk_};
    return try_gfx12_i8(hipblaslt_state_, false, X, scratch_, reinterpret_cast<float*>(Y_f16), T, N, K, ldy_eff, 0.0f,
                        stream_, 0, &xc, /*out_f16=*/true);
#else
    (void) X; (void) ggml_type; (void) W_blocks; (void) Y_f16; (void) T; (void) N; (void) K; (void) ldy; (void) ldx;
    return false;
#endif
}

bool Gemm::has_gfx12_i8() const {
#if defined(__HIPCC__) && defined(STRATA_HIPBLASLT_AVAILABLE)
    return gfx12_i8_ready(hipblaslt_state_);
#else
    return false;
#endif
}

bool Gemm::try_hc_down_i8_silu(const int8_t* x_i8, const float* x_sc, const uint8_t* w_q8_t32, const uint16_t* w_bf16,
                               uint16_t* lo16, int64_t T, int64_t N, int64_t K, bool out_f16, void* stream) {
#if defined(__HIPCC__) && defined(STRATA_HIPBLASLT_AVAILABLE)
    return try_gfx12_hc_down_i8_silu(hipblaslt_state_, x_i8, x_sc, w_q8_t32, w_bf16, lo16, T, N, K, out_f16,
                                     stream ? stream : stream_);
#else
    (void) x_i8; (void) x_sc; (void) w_q8_t32; (void) w_bf16; (void) lo16;
    (void) T; (void) N; (void) K; (void) out_f16; (void) stream;
    return false;
#endif
}

}  // namespace strata::prefill

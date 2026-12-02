// The HC down projection's weight reads alone (no model): 320 rows x 10240 Q8_0 values (3.48 MB), read the way
// gr_down_q8_fast_kernel<T, 4> reads them (block (rg, kc) of 256 threads, a warp 4 rows of a 640-column chunk; lane
// (sub, bl) at step s takes block 4 s + bl's fp16 scale and the 4 values at 4 sub: a 2-byte and a 4-byte load), against
// the same values with the scales split from the codes (codes: 4 bytes a lane, 128 contiguous bytes a warp instruction;
// scales: one 2-byte load a step), and a plain dwordx4 read of the same bytes.  32 copies rotate so every read is cold
// (the 64 MB Infinity Cache).  Prints us a read and GB/s.
//     hipcc -O3 --offload-arch=gfx1201 hcload.hip -o hcload && ./hcload
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <cstdint>
#include <vector>
#include <cstdlib>

constexpr int LR = 320, D = 10240, KC = 640, NKC = D / KC, Q8B = 34, RPW = 4, WARPS = 8, SPB = KC / 128;
constexpr size_t ROWB = (size_t) D / 32 * Q8B;          // 10880 bytes a row
constexpr size_t BYTES = (size_t) LR * ROWB;            // 3.48 MB

__device__ __forceinline__ uint32_t ld16(const uint8_t* p) { return *(const uint16_t*) p; }
__device__ __forceinline__ uint32_t ld32(const uint8_t* p) { uint32_t v; __builtin_memcpy(&v, p, 4); return v; }

// (a) the engine's pattern
__global__ void __launch_bounds__(256) k_q8(const uint8_t* __restrict__ w, float* out) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, sub = lane & 7, bl = lane >> 3;
    const int rg = blockIdx.x, kc = blockIdx.y, row0 = (rg * WARPS + warp) * RPW;
    float acc = 0.f;
    uint32_t q[RPW][SPB]; float d[RPW][SPB];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        const uint8_t* row = w + (size_t) (row0 + r) * ROWB + (size_t) kc * (KC / 32) * Q8B;
#pragma unroll
        for (int s = 0; s < SPB; ++s) {
            const uint8_t* blk = row + (4 * s + bl) * Q8B;
            d[r][s] = __half2float(__ushort_as_half((unsigned short) ld16(blk)));
            q[r][s] = ld32(blk + 2 + 4 * sub);
        }
    }
#pragma unroll
    for (int r = 0; r < RPW; ++r)
#pragma unroll
        for (int s = 0; s < SPB; ++s) acc += d[r][s] * (float) (int8_t) q[r][s] + (float) (int8_t) (q[r][s] >> 8);
    if (acc == 12345.f) out[0] = acc;
}
// (b) split: codes [row][D] int8, scales [row][D/32] fp16
__global__ void __launch_bounds__(256) k_split(const uint8_t* __restrict__ qs, const uint16_t* __restrict__ sc, float* out) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, bl = lane >> 3;
    const int rg = blockIdx.x, kc = blockIdx.y, row0 = (rg * WARPS + warp) * RPW;
    float acc = 0.f;
    uint32_t q[RPW][SPB]; float d[RPW][SPB];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        const uint32_t* row = reinterpret_cast<const uint32_t*>(qs + (size_t) (row0 + r) * D + (size_t) kc * KC);
        const uint16_t* srow = sc + (size_t) (row0 + r) * (D / 32) + kc * (KC / 32);
#pragma unroll
        for (int s = 0; s < SPB; ++s) {
            q[r][s] = row[32 * s + lane];                   // values 128 s + 4 lane = block 4 s + bl, offset 4 sub
            d[r][s] = __half2float(__ushort_as_half(srow[4 * s + bl]));
        }
    }
#pragma unroll
    for (int r = 0; r < RPW; ++r)
#pragma unroll
        for (int s = 0; s < SPB; ++s) acc += d[r][s] * (float) (int8_t) q[r][s] + (float) (int8_t) (q[r][s] >> 8);
    if (acc == 12345.f) out[0] = acc;
}
// (c) split, the scales of a row chunk (20) read once by lanes 0..19 and moved by a shuffle
__global__ void __launch_bounds__(256) k_split2(const uint8_t* __restrict__ qs, const uint16_t* __restrict__ sc, float* out) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, bl = lane >> 3;
    const int rg = blockIdx.x, kc = blockIdx.y, row0 = (rg * WARPS + warp) * RPW;
    float acc = 0.f;
    uint32_t q[RPW][SPB]; uint32_t sr[RPW];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        const uint32_t* row = reinterpret_cast<const uint32_t*>(qs + (size_t) (row0 + r) * D + (size_t) kc * KC);
        const uint16_t* srow = sc + (size_t) (row0 + r) * (D / 32) + kc * (KC / 32);
#pragma unroll
        for (int s = 0; s < SPB; ++s) q[r][s] = row[32 * s + lane];
        sr[r] = lane < KC / 32 ? srow[lane] : 0u;
    }
#pragma unroll
    for (int r = 0; r < RPW; ++r)
#pragma unroll
        for (int s = 0; s < SPB; ++s) {
            const float d = __half2float(__ushort_as_half((unsigned short) __shfl(sr[r], 4 * s + bl)));
            acc += d * (float) (int8_t) q[r][s] + (float) (int8_t) (q[r][s] >> 8);
        }
    if (acc == 12345.f) out[0] = acc;
}
// (d) plain dwordx4 over the same bytes, 176 x 256 threads
__global__ void __launch_bounds__(256) k_flat(const uint4* __restrict__ w, size_t n, float* out) {
    uint32_t a = 0;
    for (size_t i = (size_t) blockIdx.x * 256 + threadIdx.x; i < n; i += (size_t) gridDim.x * 256) { const uint4 v = w[i]; a ^= v.x ^ v.y ^ v.z ^ v.w; }
    if (a == 12345u) out[0] = (float) a;
}

int main(int argc, char** argv) {
    const int SETS = argc > 1 ? std::atoi(argv[1]) : 32, IT = 5000;   // 1: in the L2, 8: in the Infinity Cache, 32: cold
    std::vector<uint8_t> h(BYTES);
    for (size_t i = 0; i < BYTES; ++i) h[i] = (uint8_t) (i * 2654435761u >> 13);
    std::vector<uint8_t*> w(SETS), qs(SETS); std::vector<uint16_t*> sc(SETS);
    for (int i = 0; i < SETS; ++i) {
        hipMalloc(&w[i], BYTES); hipMemcpy(w[i], h.data(), BYTES, hipMemcpyHostToDevice);
        hipMalloc(&qs[i], (size_t) LR * D); hipMemset(qs[i], 1, (size_t) LR * D);
        hipMalloc(&sc[i], (size_t) LR * D / 32 * 2); hipMemset(sc[i], 0x3c, (size_t) LR * D / 32 * 2);
    }
    float* out; hipMalloc(&out, 4);
    hipEvent_t e0, e1; hipEventCreate(&e0); hipEventCreate(&e1);
    auto time = [&](const char* name, auto launch) {
        for (int i = 0; i < 20; ++i) launch(i % SETS);
        hipEventRecord(e0);
        for (int i = 0; i < IT; ++i) launch(i % SETS);
        hipEventRecord(e1); hipEventSynchronize(e1);
        float ms; hipEventElapsedTime(&ms, e0, e1);
        const double us = 1e3 * ms / IT;
        std::printf("%-34s %6.2f us  %6.1f GB/s\n", name, us, BYTES / us / 1e3);
    };
    const dim3 g(LR / (WARPS * RPW), NKC);
    time("engine pattern (2 + 4 byte loads)", [&](int i) { k_q8<<<g, 256>>>(w[i], out); });
    time("split codes, scale load a step", [&](int i) { k_split<<<g, 256>>>(qs[i], sc[i], out); });
    time("split codes, scales by shuffle", [&](int i) { k_split2<<<g, 256>>>(qs[i], sc[i], out); });
    time("flat dwordx4 (176 x 256)", [&](int i) { k_flat<<<176, 256>>>((const uint4*) w[i], BYTES / 16, out); });
    time("flat dwordx4 (512 x 256)", [&](int i) { k_flat<<<512, 256>>>((const uint4*) w[i], BYTES / 16, out); });
    time("empty-ish (flat over 16 bytes)", [&](int i) { k_flat<<<1, 256>>>((const uint4*) w[i], 1, out); });
    return 0;
}

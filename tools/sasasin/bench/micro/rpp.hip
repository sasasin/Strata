#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cfloat>
#include <vector>
#include <random>
#include <cstring>
#include <cmath>
#define __shfl_xor_sync(m,v,o,w) __shfl_xor(v,o,w)
#define __shfl_up_sync(m,v,d) __shfl_up(v,d)
#define __syncwarp() __builtin_amdgcn_wave_barrier()
__device__ __forceinline__ float warp_sum(float value) { for (int mask = 16; mask; mask >>= 1) value += __shfl_xor(value, mask, 32); return value; }
__device__ __forceinline__ float warp_max(float value) { for (int mask = 16; mask; mask >>= 1) value = fmaxf(value, __shfl_xor(value, mask, 32)); return value; }
template <bool PLAN, int V>
__launch_bounds__(256, 1)
__global__ void rpp(const float* __restrict__ logits, int32_t* __restrict__ ids_all,
                                   float* __restrict__ weights_all, int n_tok,
                                   const int32_t* __restrict__ res, int n_expert, const uint8_t* cache_base,
                                   const unsigned long long* slot_off, long long blob, int32_t* __restrict__ pl, long long capx,
                                   const float* __restrict__ x, int nx, float* x_out, int32_t* ids_out, uint32_t* seq) {
    const int tk = (int) threadIdx.y;
    if ((V & 64) && tk < n_tok) {   // --- the same routing: the 10th key by a ballot radix select, then the ranks
        const float* logits_t = logits + (size_t) tk * 512;
        int32_t* ids = ids_all + (size_t) tk * 10;
        float* weights = weights_all + (size_t) tk * 10;
        const int lane = threadIdx.x;
        float values[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) values[i] = logits_t[lane + i * 32];
        __syncwarp();
        float maximum = -INFINITY;
#pragma unroll
        for (int i = 0; i < 16; ++i) maximum = max(maximum, values[i]);
        maximum = warp_max(maximum);
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            values[i] = expf(values[i] - maximum);
            sum += values[i];
        }
        const float reciprocal = 1.0f / warp_sum(sum);
        uint32_t key[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            values[i] *= reciprocal;
            if (__isnanf(values[i])) values[i] = -FLT_MAX;
            const uint32_t u = values[i] == 0.0f ? 0u : __float_as_uint(values[i]);
            key[i] = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
        }
        uint32_t p = 0;
        for (int b = 31; b >= 0; --b) {
            const uint32_t cand = p | (1u << b);
            int cnt = 0;
#pragma unroll
            for (int i = 0; i < 16; ++i) cnt += __popc((uint32_t) __ballot(key[i] >= cand));
            if (cnt >= 10) p = cand;
        }
        __shared__ uint32_t s_key[8][10];
        __shared__ int32_t s_id[8][10];
        __shared__ float s_val[8][10];
        const uint32_t lt = (1u << lane) - 1u;
        int base = 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const uint32_t m = (uint32_t) __ballot(key[i] > p);
            if (key[i] > p) { const int at = base + __popc(m & lt); s_key[tk][at] = key[i]; s_id[tk][at] = lane + 32 * i; s_val[tk][at] = values[i]; }
            base += __popc(m);
        }
        int need = 10 - base;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            uint32_t m = (uint32_t) __ballot(key[i] == p);
            const int take = min(need, __popc(m));
            const bool mine = key[i] == p && __popc(m & lt) < take;
            if (mine) { const int at = base + __popc(m & lt); s_key[tk][at] = key[i]; s_id[tk][at] = lane + 32 * i; s_val[tk][at] = values[i]; }
            base += take; need -= take;
        }
        __syncwarp();
        __shared__ int32_t r_id[8][10];
        __shared__ float r_val[8][10];
        if (lane < 10) {
            const uint32_t k0 = s_key[tk][lane]; const int i0 = s_id[tk][lane];
            int rank = 0;
            for (int j = 0; j < 10; ++j) { const uint32_t kj = s_key[tk][j]; const int ij = s_id[tk][j]; rank += (kj > k0) || (kj == k0 && ij < i0); }
            r_id[tk][rank] = i0; r_val[tk][rank] = s_val[tk][lane];
        }
        __syncwarp();
        float selected_sum = 0.0f;
        for (int r = 0; r < 10; ++r) if ((r_id[tk][r] & 31) == lane) selected_sum += r_val[tk][r];
        if (lane < 10) ids[lane] = r_id[tk][lane];
        const float selected = lane < 10 ? r_val[tk][lane] : 0.0f;
        selected_sum = max(warp_sum(selected_sum), 6.103515625e-5f);
        const float inverse_selected_sum = 1.0f / selected_sum;
        if (lane < 10) weights[lane] = selected * inverse_selected_sum;
    }
    if ((V & 1) == 0 && (V & 64) == 0 && tk < n_tok) {   // --- route_multi
        const float* logits_t = logits + (size_t) tk * 512;
        int32_t* ids = ids_all + (size_t) tk * 10;
        float* weights = weights_all + (size_t) tk * 10;
        const int lane = threadIdx.x;
        float values[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) values[i] = logits_t[lane + i * 32];
        __syncwarp();
        float maximum = -INFINITY;
#pragma unroll
        for (int i = 0; i < 16; ++i) maximum = max(maximum, values[i]);
        maximum = warp_max(maximum);
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            values[i] = expf(values[i] - maximum);
            sum += values[i];
        }
        const float reciprocal = 1.0f / warp_sum(sum);
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            values[i] *= reciprocal;
            if (__isnanf(values[i])) values[i] = -FLT_MAX;
        }
        float selected = 0.0f, selected_sum = 0.0f;
        for (int rank = 0; rank < 10; ++rank) {
            float best = values[0];
            int expert = lane;
#pragma unroll
            for (int i = 1; i < 16; ++i) {
                if (values[i] > best) { best = values[i]; expert = lane + i * 32; }
            }
#pragma unroll
            for (int mask = 16; mask; mask >>= 1) {
                const float other = __shfl_xor_sync(0xffffffffu, best, mask, 32);
                const int other_id = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
                if (other > best || (other == best && other_id < expert)) { best = other; expert = other_id; }
            }
            if ((expert & 31) == lane) {
                values[expert / 32] = -INFINITY;
                ids[rank] = expert;
                selected_sum += best;
            }
            if (rank == lane) selected = best;
        }
        selected_sum = max(warp_sum(selected_sum), 6.103515625e-5f);
        const float inverse_selected_sum = 1.0f / selected_sum;
        if (lane < 10) weights[lane] = selected * inverse_selected_sum;
    }
    __syncthreads();
    const int tid = (int) threadIdx.y * 32 + (int) threadIdx.x;
    const int n = n_tok * 10, k = 10;
    if constexpr (PLAN && (V & 2) == 0) {   // --- resident_hits_plan_kernel<256>
        constexpr int NT = 256, NW = NT / 32;
        __shared__ int32_t s_ids[NT];
        __shared__ int32_t s_excl[NT];
        __shared__ int32_t s_wsum[NW];
        int32_t eid = -1;
        int32_t slot = -1;
        if (tid < n) {
            eid = ids_all[tid];
            slot = (eid >= 0 && eid < n_expert) ? res[eid] : -1;
            s_ids[tid] = slot >= 0 ? eid : -1;
        } else {
            s_ids[tid] = -1;
        }
        __syncthreads();
        int first_j = tid;
        int rank_in_group = 0;
        int count_same = 0;
        const bool hit = (tid < n && slot >= 0);
        if (hit) {
            for (int j = 0; j < n; ++j) {
                if (s_ids[j] == eid) {
                    if (j < first_j) first_j = j;
                    if (j < tid) ++rank_in_group;
                    ++count_same;
                }
            }
        }
        const bool is_first = (hit && first_j == tid);
        const int my_cnt = is_first ? count_same : 0;
        const int my_pack = (my_cnt << 16) | (is_first ? 1 : 0);
        const int lane = tid & 31;
        const int warp = tid >> 5;
        int pref = my_pack;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const int up = __shfl_up_sync(0xffffffffu, pref, d);
            if (lane >= d) pref += up;
        }
        s_excl[tid] = pref - my_pack;
        if (lane == 31) s_wsum[warp] = pref;
        __syncthreads();
        int32_t* counts = pl;
        int32_t* start = pl + 4;
        int32_t* dst = start + capx + 1;
        int32_t* tok = dst + capx;
        const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
        unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
        int32_t* start2 = pl + ptr_off + 4 * capx;
        if (is_first) {
            int tot = s_excl[tid];
#pragma unroll
            for (int w = 0; w < NW; ++w) {
                if (w < warp) tot += s_wsum[w];
            }
            const int grp_idx = tot & 0xffff;
            const int ent_start = tot >> 16;
            ptr[grp_idx] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
            start[grp_idx] = ent_start;
        }
        if (hit) {
            const int fj_warp = first_j >> 5;
            int fj_tot = s_excl[first_j];
#pragma unroll
            for (int w = 0; w < NW; ++w) {
                if (w < fj_warp) fj_tot += s_wsum[w];
            }
            const int out_idx = (fj_tot >> 16) + rank_in_group;
            dst[out_idx] = tid;
            tok[out_idx] = tid / k;
        }
        if (tid == 0) {
            int tot = 0;
#pragma unroll
            for (int w = 0; w < NW; ++w) tot += s_wsum[w];
            const int groups = tot & 0xffff;
            const int entries = tot >> 16;
            start[groups] = entries;
            start2[0] = entries;
            counts[0] = groups;
            counts[1] = entries;
            counts[2] = 0;
        }
        __syncthreads();
    }
    if ((V & 4) == 0) {   // --- doorbell_publish_res_kernel (k = the window's n entries)
        const int kk = n;
        int any_miss = 0;
        if (tid < kk) {
            const int32_t id = ids_all[tid];
            ids_out[tid] = id;
            if (res == nullptr || id < 0 || id >= n_expert || res[id] < 0) any_miss = 1;
        }
        if (__syncthreads_or(any_miss)) {
            if (V & 8) { for (int i = tid; i < nx / 4; i += 256) reinterpret_cast<float4*>(x_out)[i] = reinterpret_cast<const float4*>(x)[i]; }
            else if ((V & 32) == 0) for (int i = tid; i < nx; i += 256) x_out[i] = x[i];
            if ((V & 16) == 0) __threadfence_system();
        } else if (tid < kk) {
            if ((V & 16) == 0) __threadfence_system();
        }
        __syncthreads();
        if (tid == 0) {
            *(volatile uint32_t*) seq = *(volatile uint32_t*) seq + 1u;
#if defined(__HIPCC__)  // #697: HIP only; on RDNA4 the volatile store alone can sit in L2 until the stream syncs
            __threadfence_system();
#endif
        }
    }
}

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { printf("%s: %s\n", #x, hipGetErrorString(e_)); return 1; } } while (0)
static uint8_t* cache0 = nullptr;
static std::vector<int32_t> ref_ids, ref_plan; static std::vector<float> ref_w;
template <int V> int run(int T, const char* what) {
    constexpr int NE = 512, K = 10, N = 2560, PI = 2048, L = 48;
    std::mt19937 rng(7); std::normal_distribution<float> nd(0.f, 2.f); std::uniform_int_distribution<int> coin(0, 9);
    float *logits, *x, *w; int32_t *res, *ids, *plan; uint8_t* cache;
    CK(hipMalloc(&logits, L * T * NE * 4)); CK(hipMalloc(&x, T * N * 4)); CK(hipMalloc(&w, L * T * K * 4));
    CK(hipMalloc(&res, L * NE * 4)); CK(hipMalloc(&ids, L * T * K * 4)); CK(hipMalloc(&plan, L * PI * 4)); if (!cache0) CK(hipMalloc(&cache0, 64)); cache = cache0; CK(hipMemset(plan, 0, L * PI * 4)); CK(hipMemset(ids, 0, L * T * K * 4)); CK(hipMemset(w, 0, L * T * K * 4));
    float* x_out; int32_t* ids_out; uint32_t* seq;
    CK(hipHostMalloc(&x_out, T * N * 4, hipHostMallocMapped)); CK(hipHostMalloc(&ids_out, 4096, hipHostMallocMapped)); CK(hipHostMalloc(&seq, 64, hipHostMallocMapped));
    std::vector<float> hl(L * T * NE); for (auto& v : hl) v = nd(rng);
    CK(hipMemcpy(logits, hl.data(), hl.size() * 4, hipMemcpyHostToDevice));
    std::vector<int32_t> hr(L * NE); for (size_t i = 0; i < hr.size(); ++i) hr[i] = coin(rng) == 0 ? -1 : (int) (i % NE) * 3 + 1;
    CK(hipMemcpy(res, hr.data(), hr.size() * 4, hipMemcpyHostToDevice));
    hipStream_t s; CK(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
    hipGraph_t g; hipGraphExec_t ge;
    CK(hipStreamBeginCapture(s, hipStreamCaptureModeThreadLocal));
    for (int l = 0; l < L; ++l)
        rpp<true, V><<<1, dim3(32, 8), 0, s>>>(logits + l * T * NE, ids + l * T * K, w + l * T * K, T, res + l * NE, NE, cache, nullptr, 4096,
                                         plan + l * PI, (long long) T * K, x, T * N, x_out, ids_out, seq);
    CK(hipStreamEndCapture(s, &g)); CK(hipGraphInstantiate(&ge, g, nullptr, nullptr, 0));
    hipEvent_t a, b; hipEventCreate(&a); hipEventCreate(&b);
    for (int i = 0; i < 5; ++i) CK(hipGraphLaunch(ge, s));
    CK(hipStreamSynchronize(s));
    hipEventRecord(a, s); for (int i = 0; i < 50; ++i) CK(hipGraphLaunch(ge, s)); hipEventRecord(b, s); hipEventSynchronize(b);
    float ms; hipEventElapsedTime(&ms, a, b);
    std::vector<int32_t> hi(L * T * K), hp(L * PI); std::vector<float> hw(L * T * K);
    CK(hipMemcpy(hi.data(), ids, hi.size() * 4, hipMemcpyDeviceToHost)); CK(hipMemcpy(hp.data(), plan, hp.size() * 4, hipMemcpyDeviceToHost));
    CK(hipMemcpy(hw.data(), w, hw.size() * 4, hipMemcpyDeviceToHost));
    const char* eq = "";
    if (V == 0) { ref_ids = hi; ref_plan = hp; ref_w = hw; }
    else if ((V & 7) == 0) { static char buf[64]; snprintf(buf, 64, "  ids %s w %s plan %s", hi == ref_ids ? "=" : "X", memcmp(hw.data(), ref_w.data(), hw.size() * 4) == 0 ? "=" : "X", hp == ref_plan ? "=" : "X"); eq = buf; if (V == 128) { int c = 0; for (size_t i = 0; i < hp.size() && c < 6; ++i) if (hp[i] != ref_plan[i]) { printf("   plan[%zu] (layer %zu off %zu) %d vs %d\n", i, i / PI, i % PI, hp[i], ref_plan[i]); ++c; } } }
    printf("V=%2d T=%d %-34s %6.2f us%s\n", V, T, what, ms * 1e3 / (50 * L), eq);
    return 0;
}
int main() {
    for (int T : {1, 2, 4, 5, 8}) {
        run<0>(T, "as is");
        run<128>(T, "as is again");
        run<1>(T, "no routing");
        run<2>(T, "no plan");
        run<4>(T, "no publish");
        run<7>(T, "nothing (launch only)");
        run<8>(T, "float4 copy");
        run<16>(T, "no fences");
        run<32>(T, "no copy");
        run<48>(T, "no copy, no fences");
        run<24>(T, "float4 copy, no fences");
        run<64>(T, "ballot routing");
        run<72>(T, "ballot routing, float4 copy");
    }
}

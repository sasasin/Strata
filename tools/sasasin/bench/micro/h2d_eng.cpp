// h2d_eng.cpp - host-to-device copy rate of expert-sized blobs per SDMA engine, through ROCr directly
// (hsa_amd_memory_async_copy_on_engine).  HIP (CLR 7.17 here) puts every stream's copies on engine 0; this measures
// engine 0, engine 1 and both (copies alternating) out of page-locked host memory into device memory.
// Build: g++ -O2 h2d_eng.cpp -I/opt/rocm/include -L/opt/rocm/lib -lhsa-runtime64 -o h2d_eng
// Run:   ./h2d_eng [GiB=4] [blob KB=1640] [copies=4000] [in flight=8]
#if defined(H2D_BUSY)
#include <hip/hip_runtime.h>
__global__ void busy(float4* p, size_t n, int reps) {
    for (int r = 0; r < reps; ++r)
        for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) { float4 v = p[i]; v.x += 1.f; p[i] = v; }
}
#endif
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#define CK(x) do { hsa_status_t s_ = (x); if (s_ != HSA_STATUS_SUCCESS) { const char* m = nullptr; hsa_status_string(s_, &m); std::printf("%s: %s\n", #x, m); std::exit(1); } } while (0)
static hsa_agent_t g_cpu{}, g_gpu{};
static hsa_amd_memory_pool_t g_gpu_pool{};
static hsa_status_t find_agents(hsa_agent_t a, void*) {
    hsa_device_type_t t; hsa_agent_get_info(a, HSA_AGENT_INFO_DEVICE, &t);
    if (t == HSA_DEVICE_TYPE_CPU && !g_cpu.handle) g_cpu = a;
    if (t == HSA_DEVICE_TYPE_GPU && !g_gpu.handle) g_gpu = a;
    return HSA_STATUS_SUCCESS;
}
static hsa_status_t find_pool(hsa_amd_memory_pool_t p, void*) {
    hsa_amd_segment_t seg; hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &seg);
    uint32_t fl = 0; hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &fl);
    if (seg == HSA_AMD_SEGMENT_GLOBAL && (fl & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED) && !g_gpu_pool.handle) g_gpu_pool = p;
    return HSA_STATUS_SUCCESS;
}
int main(int argc, char** argv) {
    const size_t gib = argc > 1 ? std::atoll(argv[1]) : 4, blob = (argc > 2 ? std::atoll(argv[2]) : 1640) * 1024;
    const int N = argc > 3 ? std::atoi(argv[3]) : 4000, depth = argc > 4 ? std::atoi(argv[4]) : 8;
    CK(hsa_init());
    CK(hsa_iterate_agents(find_agents, nullptr));
    CK(hsa_amd_agent_iterate_memory_pools(g_gpu, find_pool, nullptr));
    uint32_t mask = 0; CK(hsa_amd_memory_copy_engine_status(g_gpu, g_cpu, &mask));
    std::printf("free SDMA engines for host->device: 0x%x\n", mask);
    const size_t bytes = gib << 30;
    void* host = nullptr; posix_memalign(&host, 4096, bytes);
    for (size_t o = 0; o < bytes; o += 4096) ((uint8_t*) host)[o] = (uint8_t) o;
    void* locked = nullptr;
    CK(hsa_amd_memory_lock(host, bytes, &g_gpu, 1, &locked));
    const int ring = 96;
    void* dev = nullptr; CK(hsa_amd_memory_pool_allocate(g_gpu_pool, (size_t) ring * blob, 0, &dev));
    CK(hsa_amd_agents_allow_access(1, &g_cpu, nullptr, dev));
    std::vector<hsa_signal_t> sig(depth);
    for (auto& s : sig) CK(hsa_signal_create(0, 0, nullptr, &s));
    std::mt19937_64 rng(7);
#if defined(H2D_BUSY)   // hipcc -DH2D_BUSY -x hip: a memory-bound HIP kernel of this process runs during every pass (BUSY=reps)
    float4* bb = nullptr; const size_t bn = (size_t) 1 << 26;
    hipStream_t bs; hipStreamCreateWithFlags(&bs, hipStreamNonBlocking); hipMalloc(&bb, bn * sizeof(float4));
    const int reps = getenv("BUSY") ? std::atoi(getenv("BUSY")) : 0;
#endif
    const size_t nb = bytes / blob;
    for (int mode : {1, 2, 3, 1, 2, 3}) {   // engine 0, engine 1, both
#if defined(H2D_BUSY)
        if (reps) for (int i = 0; i < 8; ++i) busy<<<1024, 256, 0, bs>>>(bb, bn, reps);
#endif
        auto t0 = std::chrono::steady_clock::now();
        for (int k = 0; k < N; ++k) {
            hsa_signal_t& s = sig[k % depth];
            if (k >= depth) hsa_signal_wait_scacquire(s, HSA_SIGNAL_CONDITION_EQ, 0, UINT64_MAX, HSA_WAIT_STATE_ACTIVE);
            hsa_signal_store_relaxed(s, 1);
            const hsa_amd_sdma_engine_id_t eng = (hsa_amd_sdma_engine_id_t) (mode == 3 ? (k & 1 ? 2 : 1) : mode);
            CK(hsa_amd_memory_async_copy_on_engine((uint8_t*) dev + (k % ring) * blob, g_gpu, (uint8_t*) locked + (rng() % nb) * blob,
                                                   g_cpu, blob, 0, nullptr, s, eng, true));
        }
        for (auto& s : sig) hsa_signal_wait_scacquire(s, HSA_SIGNAL_CONDITION_EQ, 0, UINT64_MAX, HSA_WAIT_STATE_ACTIVE);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
#if defined(H2D_BUSY)
        if (reps && hipStreamQuery(bs) == hipSuccess) std::printf("(the busy kernels ended before the copies)\n");
        hipStreamSynchronize(bs);
#endif
        std::printf("%s: %d x %zu KB: %.2f GB/s, %.1f us a blob\n", mode == 1 ? "engine 0" : mode == 2 ? "engine 1" : "both    ",
                    N, blob >> 10, N * (double) blob / ms / 1e6, ms * 1e3 / N);
    }
    return 0;
}

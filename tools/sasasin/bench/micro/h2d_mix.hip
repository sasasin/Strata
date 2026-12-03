// h2d_mix.hip - the expert stream as the prompt path would run it on ROCr copies instead of HIP ones: blobs out of a
// hipHostRegister'ed arena (as FileExpertSource's complement) into a ring of VRAM slots by hsa_amd_memory_async_copy_on_engine
// (SDMA engines alternating, or one), each slot's completion an hsa_signal; the consumer stream waits for it with
// hipStreamWaitValue64 on the signal's value and gives the slot back with hipStreamWriteValue64 into a host flag the issuing
// thread polls.  BUSY=reps runs a memory-bound kernel on another stream of this process meanwhile.  MODE=hip runs the same
// loop on a HIP copy stream with events (the engine's way) for the comparison.  CHECK=1 compares the slots' bytes.
// Build: hipcc -O2 --offload-arch=gfx1201 h2d_mix.hip -lhsa-runtime64 -o h2d_mix   Run: HSA_USERPTR_FOR_PAGED_MEM=0 ./h2d_mix [GiB] [N]
#include <hip/hip_runtime.h>
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#define CK(x) do { auto e_ = (x); if ((int) e_ != 0) { std::printf("%s failed (%d) at %d\n", #x, (int) e_, __LINE__); std::exit(1); } } while (0)
__global__ void busy(float4* p, size_t n, int reps) {
    for (int r = 0; r < reps; ++r)
        for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) { float4 v = p[i]; v.x += 1.f; p[i] = v; }
}
__global__ void sum_slot(const uint32_t* s, size_t n, unsigned long long* out) {   // the consumer reads the slot
    unsigned long long a = 0;
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) a += s[i];
    atomicAdd(out, a);
}
static hsa_agent_t g_cpu{}, g_gpu{};
static hsa_status_t find_agents(hsa_agent_t a, void*) {
    hsa_device_type_t t; hsa_agent_get_info(a, HSA_AGENT_INFO_DEVICE, &t);
    if (t == HSA_DEVICE_TYPE_CPU && !g_cpu.handle) g_cpu = a;
    if (t == HSA_DEVICE_TYPE_GPU && !g_gpu.handle) g_gpu = a;
    return HSA_STATUS_SUCCESS;
}
int main(int argc, char** argv) {
    const size_t gib = argc > 1 ? std::atoll(argv[1]) : 4, blob = 1640 * 1024;
    const int N = argc > 2 ? std::atoi(argv[2]) : 6000, ring = 96;
    const bool hip_mode = getenv("MODE") && !strcmp(getenv("MODE"), "hip"), one = getenv("ONE") != nullptr, check = getenv("CHECK") != nullptr;
    CK(hipSetDevice(0));
    CK(hsa_iterate_agents(find_agents, nullptr));
    const size_t bytes = gib << 30;
    uint8_t* arena = nullptr; posix_memalign((void**) &arena, 4096, bytes);
    for (size_t o = 0; o < bytes; o += 4) *(uint32_t*) (arena + o) = (uint32_t) (o * 2654435761u);
    CK(hipHostRegister(arena, bytes, hipHostRegisterMapped | hipHostRegisterPortable));
    uint8_t* arena_d = nullptr; CK(hipHostGetDevicePointer((void**) &arena_d, arena, 0));
    if (getenv("HOSTPTR")) arena_d = arena;   // HOSTPTR=1: the host address itself to ROCr
    std::printf("arena %p, its device pointer %p\n", (void*) arena, (void*) arena_d);
    uint8_t* dev = nullptr; CK(hipMalloc(&dev, (size_t) ring * blob));
    hipStream_t cp, cs, bs;
    CK(hipStreamCreateWithFlags(&cp, hipStreamNonBlocking)); CK(hipStreamCreateWithFlags(&cs, hipStreamNonBlocking)); CK(hipStreamCreateWithFlags(&bs, hipStreamNonBlocking));
    std::vector<hsa_signal_t> sig(ring);
    std::vector<uint64_t*> sigval(ring);
    for (int i = 0; i < ring; ++i) {
        CK(hsa_signal_create(0, 1, &g_gpu, &sig[i]));   // GPU consumer only: a busy-wait signal, whose value pointer the stream can wait on
        volatile hsa_signal_value_t* vp = nullptr; CK(hsa_amd_signal_value_pointer(sig[i], &vp));
        sigval[i] = (uint64_t*) vp;
    }
    uint64_t* used = nullptr; CK(hipHostMalloc((void**) &used, ring * sizeof(uint64_t), hipHostMallocMapped));
    uint64_t* used_d = nullptr; CK(hipHostGetDevicePointer((void**) &used_d, used, 0));
    for (int i = 0; i < ring; ++i) used[i] = ~0ull;
    std::vector<hipEvent_t> copied(ring), usedev(ring);
    for (int i = 0; i < ring; ++i) { CK(hipEventCreateWithFlags(&copied[i], hipEventDisableTiming)); CK(hipEventCreateWithFlags(&usedev[i], hipEventDisableTiming)); }
    unsigned long long* acc = nullptr; CK(hipMalloc(&acc, 8));
    float4* bb = nullptr; const size_t bn = (size_t) 1 << 26;
    const int reps = getenv("BUSY") ? std::atoi(getenv("BUSY")) : 0;
    if (reps) CK(hipMalloc(&bb, bn * sizeof(float4)));
    std::mt19937_64 rng(7);
    const size_t nb = bytes / blob;
    const int G = getenv("GROUP") ? std::atoi(getenv("GROUP")) : 1, work = getenv("WORK") ? std::atoi(getenv("WORK")) : 0;
    float4* bw = nullptr; if (work) CK(hipMalloc(&bw, bn / 16 * sizeof(float4)));
    uint64_t gen = 0;
    for (int pass = 0; pass < 3; ++pass) {
        CK(hipDeviceSynchronize());
        CK(hipMemset(acc, 0, 8));
        if (reps) for (int i = 0; i < 8; ++i) busy<<<1024, 256, 0, bs>>>(bb, bn, reps);
        unsigned long long want = 0;
        auto t0 = std::chrono::steady_clock::now();
        for (int k = 0; k < N; ++k, ++gen) {
            const int sl = k % ring;
            const size_t b = rng() % nb;
            if (check) for (size_t o = 0; o < 4096; o += 4) want += *(uint32_t*) (arena + b * blob + o);
            const bool last = G <= 1 || (k % G) == G - 1 || k + 1 == N;   // the consumer waits on a group's last copy only
            if (hip_mode) {
                if (k >= ring) CK(hipStreamWaitEvent(cp, usedev[sl], 0));
                CK(hipMemcpyAsync(dev + (size_t) sl * blob, arena + b * blob, blob, hipMemcpyHostToDevice, cp));
                CK(hipEventRecord(copied[sl], cp));
                if (last) CK(hipStreamWaitEvent(cs, copied[sl], 0));
            } else {
                if (k >= ring) while (__atomic_load_n(&used[sl], __ATOMIC_ACQUIRE) != gen - ring) {}   // the consumer gave it back
                hsa_signal_store_relaxed(sig[sl], 1);
                const hsa_amd_sdma_engine_id_t eng = (hsa_amd_sdma_engine_id_t) (one || !(k & 1) ? 1 : 2);
                CK(hsa_amd_memory_async_copy_on_engine(dev + (size_t) sl * blob, g_gpu, arena_d + b * blob, g_cpu, blob, 0, nullptr, sig[sl], eng, true));
                if (last) for (int j = (G > 1 ? k - (k % G) : k); j <= k; ++j)   // every copy of the group (two engines: no order between them)
                    CK(hipStreamWaitValue64(cs, sigval[j % ring], 0, hipStreamWaitValueEq, ~0ull));
            }
            if (G > 1 && (k % G) != G - 1 && k + 1 != N) continue;   // GROUP=G: the consumer's work and release once per G copies
            if (check) for (int j = (G > 1 ? k - (k % G) : k); j <= k; ++j)
                sum_slot<<<4, 256, 0, cs>>>((const uint32_t*) (dev + (size_t) (j % ring) * blob), 1024, acc);
            if (work) busy<<<1024, 256, 0, cs>>>(bw, bn / 16, work);
            for (int j = (G > 1 ? k - (k % G) : k); j <= k; ++j) {
                if (hip_mode) CK(hipEventRecord(usedev[j % ring], cs));
                else CK(hipStreamWriteValue64(cs, used_d + j % ring, gen - (k - j), 0));
            }
        }
        CK(hipStreamSynchronize(cs)); CK(hipStreamSynchronize(cp));
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (reps && hipStreamQuery(bs) == hipSuccess) std::printf("(the busy kernels ended before the copies)\n");
        CK(hipStreamSynchronize(bs));
        unsigned long long got = 0; CK(hipMemcpy(&got, acc, 8, hipMemcpyDeviceToHost));
        std::printf("%s%s: %d x 1640 KB: %.2f GB/s, %.1f us a blob%s\n", hip_mode ? "hip events" : "rocr copies", hip_mode ? "" : (one ? ", engine 0" : ", engines 0+1"),
                    N, N * (double) blob / ms / 1e6, ms * 1e3 / N, check ? (got == want ? ", bytes ok" : ", BYTES DIFFER") : "");
    }
    return 0;
}

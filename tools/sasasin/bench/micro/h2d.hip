// h2d.hip - host-to-device copy rate of expert-sized blobs out of a registered host arena, by page backing.
// The prompt path streams ~17,700 blobs of ~1.6 MB per chunk from the page-locked complement (FileExpertSource) into a
// ring of VRAM slots: one cudaStreamWaitEvent + cudaMemcpyAsync + cudaEventRecord each, on one copy stream.  This does the
// same out of an arena of GIB GiB backed by 4 KB pages (posix_memalign, as the engine), 4 KB pages laid out at random
// physically (two arenas faulted page by page in alternation), or 2 MB transparent huge pages (MADV_HUGEPAGE).
// Optional: a compute stream that keeps the GPU's memory busy meanwhile (BUSY=1).
// Build: hipcc -O2 --offload-arch=gfx1201 h2d.hip -o h2d   Run: HSA_USERPTR_FOR_PAGED_MEM=0 ./h2d MODE GIB [BLOB_KB] [N]
#include <hip/hip_runtime.h>
#include <sys/mman.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <random>
#include <vector>
#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::printf("%s: %s\n", #x, hipGetErrorString(e_)); std::exit(1); } } while (0)
__global__ void busy(float4* p, size_t n, int reps) {
    for (int r = 0; r < reps; ++r)
        for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) { float4 v = p[i]; v.x += 1.f; p[i] = v; }
}
static uint64_t anon_huge_kb() {
    FILE* f = std::fopen("/proc/self/smaps_rollup", "r"); char l[256]; uint64_t v = 0;
    while (f && std::fgets(l, sizeof l, f)) if (!std::strncmp(l, "AnonHugePages:", 14)) v = std::strtoull(l + 14, nullptr, 10);
    if (f) std::fclose(f); return v;
}
int main(int argc, char** argv) {
    const char* mode = argc > 1 ? argv[1] : "4k";
    const size_t gib = argc > 2 ? std::atoll(argv[2]) : 8, blob = (argc > 3 ? std::atoll(argv[3]) : 1640) * 1024, N = argc > 4 ? std::atoll(argv[4]) : 6000;
    const size_t bytes = gib << 30, pg = 4096, A = 2 << 20;
    uint8_t* arena = nullptr;
    std::vector<void*> junk;
    if (!std::strcmp(mode, "thp")) {
        uint8_t* raw = (uint8_t*) mmap(nullptr, bytes + A, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        arena = (uint8_t*) (((uintptr_t) raw + A - 1) & ~(uintptr_t) (A - 1));
        madvise(arena, bytes, MADV_HUGEPAGE);
        for (size_t o = 0; o < bytes; o += pg) arena[o] = (uint8_t) o;
    } else if (!std::strcmp(mode, "frag")) {   // interleave the physical pages with a second arena, freed afterwards
        void* a = nullptr; void* b = nullptr;
        posix_memalign(&a, pg, bytes); posix_memalign(&b, pg, bytes);
        madvise(a, bytes, MADV_NOHUGEPAGE); madvise(b, bytes, MADV_NOHUGEPAGE);
        std::mt19937_64 rng(1);
        std::vector<uint32_t> ord(bytes / pg); for (size_t i = 0; i < ord.size(); ++i) ord[i] = (uint32_t) i;
        std::shuffle(ord.begin(), ord.end(), rng);
        for (uint32_t i : ord) { ((uint8_t*) a)[(size_t) i * pg] = 1; ((uint8_t*) b)[(size_t) i * pg] = 1; }
        std::free(b); arena = (uint8_t*) a;
    } else {
        void* a = nullptr; posix_memalign(&a, pg, bytes); arena = (uint8_t*) a;
        for (size_t o = 0; o < bytes; o += pg) arena[o] = (uint8_t) o;
    }
    std::printf("%s %zu GiB: AnonHugePages %llu MiB\n", mode, gib, (unsigned long long) anon_huge_kb() >> 10);
    auto t0 = std::chrono::steady_clock::now();
    CK(hipHostRegister(arena, bytes, hipHostRegisterMapped | hipHostRegisterPortable));
    std::printf("  register %.0f ms\n", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    const int ring = 96;
    uint8_t* dev = nullptr; CK(hipMalloc(&dev, (size_t) ring * blob));
    // ORDER2=1: the streams made in the order cp, cp2, cs, bs (cp's copies ran at 13.7 instead of 22.4 GB/s on gfx1201, CLR 7.17);
    // unset: cp, cs, bs, cp2
    hipStream_t cp, cp2, cs, bs; CK(hipStreamCreateWithFlags(&cp, hipStreamNonBlocking));
    if (getenv("ORDER2")) CK(hipStreamCreateWithFlags(&cp2, hipStreamNonBlocking));
    CK(hipStreamCreateWithFlags(&cs, hipStreamNonBlocking)); CK(hipStreamCreateWithFlags(&bs, hipStreamNonBlocking));
    if (!getenv("ORDER2")) CK(hipStreamCreateWithFlags(&cp2, hipStreamNonBlocking));
    const bool two = getenv("TWO") != nullptr;   // TWO=1: even copies on one stream, odd ones on a second
    std::vector<hipEvent_t> copied(ring), used(ring);
    for (int i = 0; i < ring; ++i) { CK(hipEventCreateWithFlags(&copied[i], hipEventDisableTiming)); CK(hipEventCreateWithFlags(&used[i], hipEventDisableTiming)); }
    float4* bb = nullptr; size_t bn = (size_t) 1 << 26;   // 1 GiB of float4
    if (getenv("BUSY")) { CK(hipMalloc(&bb, bn * sizeof(float4))); }
    std::mt19937_64 rng(7);
    const size_t nblobs = bytes / blob;
    for (int pass = 0; pass < 3; ++pass) {
        CK(hipDeviceSynchronize());
        if (bb) busy<<<1024, 256, 0, bs>>>(bb, bn, std::atoi(getenv("BUSY")));
        auto s = std::chrono::steady_clock::now();
        for (size_t k = 0; k < N; ++k) {
            const int sl = (int) (k % ring);
            hipStream_t cp_ = two && (k & 1) ? cp2 : cp;
            static const int every = getenv("EVERY") ? std::atoi(getenv("EVERY")) : 1;   // EVERY=n: the events on every n-th copy
            const bool ev = getenv("NOEV") == nullptr && (k % every == (size_t) every - 1 || k + 1 == N);   // NOEV=1: no events
            if (ev && k >= (size_t) ring) CK(hipStreamWaitEvent(cp_, used[sl], 0));
            const size_t b = (getenv("SEQ") ? k % nblobs : rng() % nblobs);
            CK(hipMemcpyAsync(dev + (size_t) sl * blob, arena + b * blob, blob, hipMemcpyHostToDevice, cp_));
            if (ev) {
                CK(hipEventRecord(copied[sl], cp_));
                CK(hipStreamWaitEvent(cs, copied[sl], 0));
                CK(hipEventRecord(used[sl], cs));
            }
        }
        CK(hipStreamSynchronize(cp)); CK(hipStreamSynchronize(cp2));
        if (bb && hipStreamQuery(bs) == hipSuccess) std::printf("  (the busy kernel ended before the copies)\n");
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - s).count();
        std::printf("  pass %d: %zu x %zu KB in %.1f ms: %.2f GB/s, %.1f us a blob\n", pass, N, blob >> 10, ms, N * (double) blob / ms / 1e6, ms * 1e3 / N);
        CK(hipDeviceSynchronize());
    }
    return 0;
}

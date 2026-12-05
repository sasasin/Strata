// hostalloc.hip - how fast page-locked host memory of the size of the engine's K/V copy (12 GiB) and RAM copy can be had.
// hipcc -O2 --offload-arch=gfx1201 hostalloc.hip -o hostalloc -lpthread; ./hostalloc GIB MODE [THREADS]
// MODE: malloc   hipHostMalloc(Mapped|Portable)
//       reg      mmap anonymous + hipHostRegister (the kernel faults the pages in while pinning)
//       touch    mmap + THREADS threads touching every page + hipHostRegister
//       thp      as touch, with MADV_HUGEPAGE
//       popul    mmap + madvise(MADV_POPULATE_WRITE) on THREADS threads + hipHostRegister
//       thppop   MADV_HUGEPAGE + MADV_POPULATE_WRITE on THREADS threads + hipHostRegister
// It then copies 1 GiB of it to the device to show the memory works and how fast.
#include <hip/hip_runtime.h>
#include <sys/mman.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#ifndef MADV_POPULATE_WRITE
#define MADV_POPULATE_WRITE 23
#endif

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int main(int argc, char** argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: %s GIB MODE [THREADS]\n", argv[0]); return 2; }
    const size_t bytes = (size_t) (std::atof(argv[1]) * 1073741824.0);
    const std::string mode = argv[2];
    const int threads = argc > 3 ? std::atoi(argv[3]) : 8;
    double t0 = now();
    (void) hipFree(nullptr);
    double t_init = now() - t0;
    t0 = now();
    void* p = nullptr;
    double t_touch = 0;
    if (mode == "malloc") {
        if (hipHostMalloc(&p, bytes, hipHostMallocMapped | hipHostMallocPortable) != hipSuccess) { std::puts("hipHostMalloc failed"); return 1; }
    } else {
        p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) { std::puts("mmap failed"); return 1; }
        if (mode == "thp" || mode == "thppop") madvise(p, bytes, MADV_HUGEPAGE);
        if (mode != "reg") {
            std::vector<std::thread> th;
            const size_t per = (bytes / threads + 4095) / 4096 * 4096;
            for (int i = 0; i < threads; ++i)
                th.emplace_back([&, i] {
                    const size_t a = i * per, b = std::min(bytes, a + per);
                    if (a >= b) return;
                    if (mode == "popul" || mode == "thppop") {
                        if (madvise((char*) p + a, b - a, MADV_POPULATE_WRITE) != 0) std::perror("madvise populate");
                    } else {
                        for (size_t at = a; at < b; at += 4096) ((volatile char*) p)[at] = 0;
                    }
                });
            for (auto& t : th) t.join();
            t_touch = now() - t0;
        }
        if (hipHostRegister(p, bytes, hipHostRegisterMapped | hipHostRegisterPortable) != hipSuccess) { std::puts("register failed"); return 1; }
    }
    const double t_pin = now() - t0;
    void* d = nullptr;
    const size_t cb = std::min<size_t>(bytes, 1ull << 30);
    (void) hipMalloc(&d, cb);
    double t1 = now();
    (void) hipMemcpy(d, p, cb, hipMemcpyHostToDevice);
    const double t_cp = now() - t1;
    std::printf("%s %.1f GiB threads %d: hip init %.2f s, touch %.2f s, pinned in %.2f s (%.2f GB/s); H2D 1 GiB %.1f GB/s\n", mode.c_str(),
                bytes / 1073741824.0, threads, t_init, t_touch, t_pin, bytes / t_pin / 1e9, cb / t_cp / 1e9);
    t1 = now();
    if (mode == "malloc") (void) hipHostFree(p);
    else { (void) hipHostUnregister(p); munmap(p, bytes); }
    std::printf("  freed in %.2f s\n", now() - t1);
    return 0;
}

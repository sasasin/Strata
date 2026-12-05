// include/strata/core/sasasin_fastload.hpp - sasasin FASTLOAD (2026-12-05, tools/sasasin/README.md "起動"): the start's
// page-locked host memory and its reads, made fast without changing a byte of what lands where.
//
//   - page-locked memory as anonymous memory with transparent huge pages, its pages taken on several threads, then
//     registered (cudaHostRegister) in one call, instead of cudaHostAlloc / a single thread touching 4 KiB pages
//     (R9700 box, ROCm 7.2: 12 GiB hipHostMalloc 6.3 s and 2.7 s to free; this way 1.0 s and 0.06 s;
//     tools/sasasin/bench/micro/hostalloc.hip)
//   - the GPU cache's fill and the RAM copy read through O_DIRECT fds of their own (FileExpertSource::open_startup_direct)
//
// STRATA_SASASIN_FASTLOAD=1 turns it on (gfx12's exact defaults set it); =0 keeps the old start.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace strata::core {

inline bool sasasin_fastload_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_SASASIN_FASTLOAD");
        return v != nullptr && v[0] == '1';
    }();
    return on;
}

/// Huge pages for the page-locked memory (STRATA_SASASIN_FASTLOAD_THP, default 1; 0: 4 KiB pages).  With THP's defrag on
/// "madvise" a fault into a MADV_HUGEPAGE range compacts memory on the spot when no huge page is free.
inline bool fastload_thp() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_SASASIN_FASTLOAD_THP");
        return v == nullptr || v[0] != '0';
    }();
    return on;
}

/// Writes one byte of every 4 KiB page of [p + a, p + b) on `threads` threads (each a contiguous run), so the kernel
/// takes the pages (and zeroes them) in parallel.  The bytes written are 0, as a fresh anonymous page holds.
inline void touch_pages_parallel(uint8_t* p, uint64_t a, uint64_t b, int threads) {
    constexpr uint64_t kPage = 4096;
    if (b <= a) return;
    if (threads < 1) threads = 1;
    const uint64_t pages = (b - a + kPage - 1) / kPage;
    const uint64_t per = (pages + (uint64_t) threads - 1) / (uint64_t) threads;
    auto run = [p, a, b, per](uint64_t t) {
        const uint64_t lo = a + t * per * kPage, hi = std::min<uint64_t>(b, lo + per * kPage);
        for (uint64_t at = lo; at < hi; at += kPage) ((volatile uint8_t*) p)[at] = 0;
    };
    std::vector<std::thread> pool;
    for (int t = 1; t < threads; ++t) pool.emplace_back(run, (uint64_t) t);
    run(0);
    for (auto& t : pool) t.join();
}

/// The start's expert prefetch (generate.cpp start_startup_prefetch): it reads whole layers of the experts into the page cache, in
/// layer order, while the engine starts; fastload_pf_layers() is how many layers it has read in full.  The RAM copy's one pass
/// reads those layers from the page cache and drops them after (FileExpertSource::pin_cache_complement).  fastload_pf_stop()
/// ends it (the one pass starts); fastload_kv_done() says the K/V host copy is allocated (until then it keeps more RAM free).
inline std::atomic<int>& fastload_pf_layers() { static std::atomic<int> v{0}; return v; }
inline std::atomic<bool>& fastload_pf_stop() { static std::atomic<bool> v{false}; return v; }
inline std::atomic<bool>& fastload_kv_done() { static std::atomic<bool> v{false}; return v; }

/// The file ranges the start prefetch read for the dense tensors and the MTP files (path, begin, end), published once
/// that part is read.  fastload_drop_dense_cache() gives their page cache back when the one pass starts with less than
/// 10 GiB of RAM left after the copy (FileExpertSource::pin_cache_complement): by then the dense tensors and the drafter
/// are on the card, and the copy needs the room (2026-12-05: with ~4 GiB more taken by other programs, the last third
/// of the one pass stalled in direct reclaim and huge-page compaction, 16 -> 22 s).  Pages still mapped by this process are not dropped, so nothing it reads
/// changes; a later read of a dropped page reads the file again.  STRATA_SASASIN_DROP_DENSE=0 keeps them.
struct FastloadRange { std::string path; uint64_t a, b; };
inline std::mutex& fastload_dense_mu() { static std::mutex m; return m; }
inline std::vector<FastloadRange>& fastload_dense_ranges() { static std::vector<FastloadRange> v; return v; }

#if defined(__linux__)
/// -> bytes of page cache given back (Cached before less after; 0 when nothing was done).
inline uint64_t fastload_drop_dense_cache();
#endif

/// A /proc/meminfo field in bytes (0 when it cannot be read).
inline uint64_t meminfo_bytes(const char* key) {
    uint64_t v = 0;
    if (std::FILE* f = std::fopen("/proc/meminfo", "r")) {
        char line[256];
        const size_t n = std::strlen(key);
        while (std::fgets(line, sizeof line, f))
            if (std::strncmp(line, key, n) == 0 && line[n] == ':') { v = std::strtoull(line + n + 1, nullptr, 10) << 10; break; }
        std::fclose(f);
    }
    return v;
}

inline int fastload_threads() {
    const unsigned hc = std::thread::hardware_concurrency();
    return (int) std::max(2u, std::min(12u, hc == 0 ? 4u : hc / 2));
}

#if defined(__linux__)
/// Anonymous memory for `bytes`, transparent huge pages asked for, every page taken in parallel.  nullptr on failure.
/// Free with munmap(p, bytes) (after cudaHostUnregister when registered).
inline uint8_t* fastload_anon(uint64_t bytes) {
    void* m = mmap(nullptr, (size_t) bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (m == MAP_FAILED) return nullptr;
    if (fastload_thp()) (void) madvise(m, (size_t) bytes, MADV_HUGEPAGE);
    touch_pages_parallel((uint8_t*) m, 0, bytes, fastload_threads());
    return (uint8_t*) m;
}

inline uint64_t fastload_drop_dense_cache() {
    if (const char* v = std::getenv("STRATA_SASASIN_DROP_DENSE"); v != nullptr && v[0] == '0') return 0;
    std::vector<FastloadRange> rs;
    {
        std::lock_guard<std::mutex> lk(fastload_dense_mu());
        rs.swap(fastload_dense_ranges());
    }
    if (rs.empty()) return 0;
    const uint64_t before = meminfo_bytes("Cached");
    for (const FastloadRange& r : rs) {
        const int fd = ::open(r.path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) continue;
        (void) ::posix_fadvise(fd, (off_t) r.a, (off_t) (r.b - r.a), POSIX_FADV_DONTNEED);
        ::close(fd);
    }
    const uint64_t after = meminfo_bytes("Cached");
    return before > after ? before - after : 0;
}
#endif

}  // namespace strata::core

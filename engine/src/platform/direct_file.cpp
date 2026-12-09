// src/platform/direct_file.cpp - see include/strata/platform/direct_file.hpp.
#include "strata/platform/direct_file.hpp"
#include "strata/platform/aux_cpus.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <thread>
#include <vector>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <poll.h>
#include <sys/stat.h>
#include <unistd.h>
#if defined(__linux__)
#include <linux/io_uring.h>
#include <sys/eventfd.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#endif
#endif

namespace strata::platform {

double now_us() {
    using namespace std::chrono;
    return (double) duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count() / 1000.0;
}

void* DirectFile::alloc_aligned(size_t bytes) {
#if defined(_WIN32)
    return VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
#else
    void* p = nullptr;
    return posix_memalign(&p, alignment(), bytes) == 0 ? p : nullptr;
#endif
}

void DirectFile::free_aligned(void* p) {
    if (p == nullptr) return;
#if defined(_WIN32)
    VirtualFree(p, 0, MEM_RELEASE);
#else
    std::free(p);
#endif
}

namespace {
/// A queued read: `submit` only queues it; the pool's threads issue it (perf-review C-4 / F-2).  One thread
/// issuing every read was the limit of the n-gram table's prompt reads: ~12 us of kernel time per read, ~80K
/// reads/s, while an NVMe drive serves several times that at depth.
struct Pending {
    uint64_t offset;
    void* buffer;
    uint32_t length;
    uint64_t tag;
};

/// The number of issuing threads: STRATA_IO_THREADS, else 4 (Windows: overlapped submits) / 16 (Linux: each
/// thread does one blocking pread, so the thread count is the queue depth).
int io_threads(int dflt) {
    const char* v = std::getenv("STRATA_IO_THREADS");
    const int n = v ? std::atoi(v) : dflt;
    return std::clamp(n, 1, 64);
}
}  // namespace

#if defined(_WIN32)
// ------------------------------------------------------------------------------------------------ Windows
namespace {
/// One in-flight request. The OVERLAPPED must be the first member so a completion packet's OVERLAPPED*
/// converts back to the request.
struct Req {
    OVERLAPPED ov;
    uint64_t tag;
};
}  // namespace

struct DirectFile::Impl {
    HANDLE file = INVALID_HANDLE_VALUE;
    HANDLE port = nullptr;
    uint64_t size = 0;
    uint32_t sector_align = 4096;
    std::mutex mu;                      // everything below
    std::deque<Req*> free_reqs;
    std::vector<Req*> all_reqs;
    std::deque<Completion> immediate;   // requests that completed without a port packet (EOF) or failed
    std::deque<Pending> queue;          // submitted, not yet issued
    std::condition_variable cv;
    bool stop = false;
    std::vector<std::thread> pool;

    Req* take() {
        if (free_reqs.empty()) {
            Req* r = new Req();
            all_reqs.push_back(r);
            return r;
        }
        Req* r = free_reqs.front();
        free_reqs.pop_front();
        return r;
    }

    void issue(const Pending& p) {
        Req* r;
        {
            std::lock_guard<std::mutex> lk(mu);
            r = take();
        }
        std::memset(&r->ov, 0, sizeof r->ov);
        r->ov.Offset = (DWORD) (p.offset & 0xFFFFFFFFull);
        r->ov.OffsetHigh = (DWORD) (p.offset >> 32);
        r->tag = p.tag;
        if (!ReadFile(file, p.buffer, p.length, nullptr, &r->ov)) {
            const DWORD e = GetLastError();
            if (e != ERROR_IO_PENDING) {
                std::lock_guard<std::mutex> lk(mu);
                free_reqs.push_back(r);
                // at or past end of file: a zero-byte completion; anything else: a failed one
                immediate.push_back(Completion{p.tag, 0, e == ERROR_HANDLE_EOF});
                PostQueuedCompletionStatus(port, 0, 0, nullptr);   // wake a waiter to collect it
            }
        }
    }

    void worker() {
        std::unique_lock<std::mutex> lk(mu);
        for (;;) {
            cv.wait(lk, [&] { return stop || !queue.empty(); });
            if (stop && queue.empty()) return;
            const Pending p = queue.front();
            queue.pop_front();
            lk.unlock();
            issue(p);
            lk.lock();
        }
    }

    void stop_pool() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv.notify_all();
        for (std::thread& t : pool) t.join();
        pool.clear();
        stop = false;
    }
};

DirectFile::DirectFile() : impl_(new Impl) {}
DirectFile::~DirectFile() {
    close();
    for (Req* r : impl_->all_reqs) delete r;
    delete impl_;
}

namespace {
// The path as a wide string in code page `cp`; empty when the bytes are not valid there (strict for UTF-8, so an ANSI path is not read as UTF-8 with U+FFFD in it) or the path is empty.
std::wstring wide_path_in(const std::string& path, UINT cp) {
    const DWORD flags = cp == CP_UTF8 ? MB_ERR_INVALID_CHARS : 0;
    const int n = MultiByteToWideChar(cp, flags, path.c_str(), -1, nullptr, 0);
    if (n <= 1) return std::wstring();
    std::wstring w((size_t) n, L'\0');
    if (MultiByteToWideChar(cp, flags, path.c_str(), -1, w.data(), n) <= 0) return std::wstring();
    w.resize((size_t) n - 1);
    return w;
}
}  // namespace

bool DirectFile::open(const std::string& path, std::string& err) {
    close();
    // #8132: a path that came in through argv is in the system's ANSI code page (the Control starts the engine with a wide command line, Windows hands main() the narrow form, and the trunk
    // and the other files are opened with the narrow API in that same code page), so a Chinese or other non-ASCII folder name is not UTF-8 and "D:\<mojibake>\..." was not found (error 3).
    // The path is tried as UTF-8 first (a UTF-8 caller, and every ASCII path, open exactly as before), then, when that file is not there, in the ANSI code page.  A byte string that
    // happens to be valid UTF-8 and also valid ANSI (rare) is found by whichever of the two names a file that exists.
    const std::wstring as_utf8 = wide_path_in(path, CP_UTF8);
    std::wstring as_acp = GetACP() == CP_UTF8 ? std::wstring() : wide_path_in(path, CP_ACP);
    if (as_acp == as_utf8) as_acp.clear();
    // NO_BUFFERING: the cache manager never holds these pages, so the table cannot grow into RAM.
    // RANDOM_ACCESS: no read-ahead. OVERLAPPED: many reads in flight, completed through the port below.
    DWORD first_error = ERROR_PATH_NOT_FOUND;
    bool tried = false;
    const std::wstring* const candidates[2] = {&as_utf8, &as_acp};
    for (const std::wstring* wp : candidates) {
        if (wp->empty()) continue;
        impl_->file = CreateFileW(wp->c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                                  FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS, nullptr);
        if (impl_->file != INVALID_HANDLE_VALUE) break;
        if (!tried) first_error = GetLastError();
        tried = true;
    }
    if (impl_->file == INVALID_HANDLE_VALUE) {
        err = "DirectFile: cannot open " + path + " (error " + std::to_string((unsigned long) first_error) + ")";
        return false;
    }
    LARGE_INTEGER sz;
    if (!GetFileSizeEx(impl_->file, &sz)) {
        err = "DirectFile: cannot size " + path;
        close();
        return false;
    }
    impl_->size = (uint64_t) sz.QuadPart;
    FILE_STORAGE_INFO fsi{};
    if (GetFileInformationByHandleEx(impl_->file, FileStorageInfo, &fsi, sizeof(fsi))) {
        impl_->sector_align = round_up_sector_alignment(fsi.LogicalBytesPerSector,
                                                        fsi.PhysicalBytesPerSectorForAtomicity);
    } else {
        impl_->sector_align = alignment();
    }
    impl_->port = CreateIoCompletionPort(impl_->file, nullptr, 0, 1);
    if (impl_->port == nullptr) {
        err = "DirectFile: CreateIoCompletionPort failed (error " + std::to_string(GetLastError()) + ")";
        close();
        return false;
    }
    // Completions of reads that finish synchronously are still queued to the port, so every issued read
    // produces exactly one packet; `wait` is the only completion path.
    const int n = io_threads(4);
    for (int i = 0; i < n; ++i) impl_->pool.emplace_back([this] { strata::aux_cpus::pin_current_thread(); impl_->worker(); });
    return true;
}

void DirectFile::close() {
    impl_->stop_pool();
    if (impl_->port != nullptr) CloseHandle(impl_->port);
    if (impl_->file != INVALID_HANDLE_VALUE) CloseHandle(impl_->file);
    impl_->port = nullptr;
    impl_->file = INVALID_HANDLE_VALUE;
    impl_->size = 0;
    impl_->sector_align = alignment();
    impl_->immediate.clear();
    impl_->queue.clear();
}

bool DirectFile::is_open() const { return impl_->file != INVALID_HANDLE_VALUE; }
uint64_t DirectFile::size() const { return impl_->size; }
uint32_t DirectFile::sector_alignment() const { return impl_->sector_align; }

bool DirectFile::submit(uint64_t offset, void* buffer, uint32_t length, uint64_t tag, std::string& err) {
    if (!is_open()) { err = "DirectFile: not open"; return false; }
    const uint32_t align = impl_->sector_align;
    if (offset % align || length % align || ((uintptr_t) buffer) % align || length == 0) {
        err = "DirectFile: unaligned request";
        return false;
    }
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        impl_->queue.push_back(Pending{offset, buffer, length, tag});
    }
    impl_->cv.notify_one();
    return true;
}

int DirectFile::wait(Completion* out, int max, int timeout_ms) {
    int n = 0;
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        while (n < max && !impl_->immediate.empty()) {
            out[n++] = impl_->immediate.front();
            impl_->immediate.pop_front();
        }
    }
    if (n == max || !is_open()) return n;
    OVERLAPPED_ENTRY entries[64];
    const ULONG want = (ULONG) (max - n < 64 ? max - n : 64);
    ULONG got = 0;
    const DWORD t = timeout_ms < 0 ? INFINITE : (DWORD) timeout_ms;
    if (!GetQueuedCompletionStatusEx(impl_->port, entries, want, &got, n > 0 ? 0 : t, FALSE)) return n;
    std::lock_guard<std::mutex> lk(impl_->mu);
    for (ULONG i = 0; i < got; ++i) {
        if (entries[i].lpOverlapped == nullptr) {          // a wake() packet (or an immediate completion's nudge)
            while (n < max && !impl_->immediate.empty()) {
                out[n++] = impl_->immediate.front();
                impl_->immediate.pop_front();
            }
            if (n < max) out[n++] = Completion{WAKE_TAG, 0, true};
            continue;
        }
        Req* r = (Req*) entries[i].lpOverlapped;
        const uint32_t status = (uint32_t) r->ov.Internal;   // an NTSTATUS
        Completion c;
        c.tag = r->tag;
        c.bytes = entries[i].dwNumberOfBytesTransferred;
        // STATUS_END_OF_FILE (0xC0000011) is a legal short read at the table's last page.
        c.ok = status == 0 || status == 0xC0000011u;
        out[n++] = c;
        impl_->free_reqs.push_back(r);
    }
    return n;
}

void DirectFile::wake() {
    if (impl_->port != nullptr) PostQueuedCompletionStatus(impl_->port, 0, 0, nullptr);
}

#else
// ------------------------------------------------------------------------------------------------ POSIX
// Linux: io_uring (STRATA_IO_URING=0 disables) submits batches of O_DIRECT reads with true NVMe queue depth and zero
// worker-thread / mutex contention.  Falls back to the pread thread pool on non-Linux or when io_uring_setup fails.
#if defined(__linux__) && defined(SYS_io_uring_setup) && defined(SYS_io_uring_enter)
#define STRATA_HAS_IO_URING 1
namespace {
bool uring_enabled() {
    const char* v = std::getenv("STRATA_IO_URING");
    return v == nullptr || v[0] != '0';
}
int sys_io_uring_setup(unsigned entries, struct io_uring_params* p) {
    return (int) ::syscall(SYS_io_uring_setup, entries, p);
}
int sys_io_uring_enter(int fd, unsigned to_submit, unsigned min_complete, unsigned flags) {
    return (int) ::syscall(SYS_io_uring_enter, fd, to_submit, min_complete, flags, nullptr, (size_t) 0);
}
}  // namespace
#endif

// perf-review F-2: a pool of threads, each doing blocking O_DIRECT preads, so reads run in parallel (the thread
// count is the queue depth).  It replaced one synchronous pread inside `submit`, which read the n-gram table's
// rows one at a time.
struct DirectFile::Impl {
    int fd = -1;
    uint64_t size = 0;
    uint32_t sector_align = 4096;
#if defined(STRATA_HAS_IO_URING)
    bool use_uring = false;
    int ring_fd = -1;
    int wake_fd = -1;
    bool wake_armed = false;
    void* sq_ptr = MAP_FAILED;
    size_t sq_ring_sz = 0;
    void* cq_ptr = MAP_FAILED;
    size_t cq_ring_sz = 0;
    struct io_uring_sqe* sqes = nullptr;
    size_t sqes_sz = 0;
    uint32_t* sq_head = nullptr;
    uint32_t* sq_tail = nullptr;
    uint32_t* sq_mask = nullptr;
    uint32_t* sq_entries = nullptr;
    uint32_t* sq_array = nullptr;
    uint32_t* cq_head = nullptr;
    uint32_t* cq_tail = nullptr;
    uint32_t* cq_mask = nullptr;
    struct io_uring_cqe* cqes = nullptr;
    uint32_t sq_pending = 0;

    bool uring_init() {
        struct io_uring_params p{};
        p.flags = IORING_SETUP_CQSIZE;
        p.cq_entries = 2048;
        ring_fd = sys_io_uring_setup(512, &p);
        if (ring_fd < 0) {
            std::memset(&p, 0, sizeof p);
            ring_fd = sys_io_uring_setup(512, &p);
            if (ring_fd < 0) return false;
        }
        wake_fd = ::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
        if (wake_fd < 0) { uring_close(); return false; }
        sq_ring_sz = p.sq_off.array + p.sq_entries * sizeof(uint32_t);
        cq_ring_sz = p.cq_off.cqes + p.cq_entries * sizeof(struct io_uring_cqe);
        if (p.features & IORING_FEAT_SINGLE_MMAP) {
            if (cq_ring_sz > sq_ring_sz) sq_ring_sz = cq_ring_sz;
            cq_ring_sz = sq_ring_sz;
        }
        sq_ptr = ::mmap(nullptr, sq_ring_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_SQ_RING);
        if (sq_ptr == MAP_FAILED) { uring_close(); return false; }
        if (p.features & IORING_FEAT_SINGLE_MMAP) {
            cq_ptr = sq_ptr;
        } else {
            cq_ptr = ::mmap(nullptr, cq_ring_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_CQ_RING);
            if (cq_ptr == MAP_FAILED) { uring_close(); return false; }
        }
        sqes_sz = p.sq_entries * sizeof(struct io_uring_sqe);
        void* sqe_map = ::mmap(nullptr, sqes_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_SQES);
        if (sqe_map == MAP_FAILED) { uring_close(); return false; }
        sqes = (struct io_uring_sqe*) sqe_map;
        auto* sqb = (uint8_t*) sq_ptr;
        auto* cqb = (uint8_t*) cq_ptr;
        sq_head = (uint32_t*) (sqb + p.sq_off.head);
        sq_tail = (uint32_t*) (sqb + p.sq_off.tail);
        sq_mask = (uint32_t*) (sqb + p.sq_off.ring_mask);
        sq_entries = (uint32_t*) (sqb + p.sq_off.ring_entries);
        sq_array = (uint32_t*) (sqb + p.sq_off.array);
        cq_head = (uint32_t*) (cqb + p.cq_off.head);
        cq_tail = (uint32_t*) (cqb + p.cq_off.tail);
        cq_mask = (uint32_t*) (cqb + p.cq_off.ring_mask);
        cqes = (struct io_uring_cqe*) (cqb + p.cq_off.cqes);
        sq_pending = 0;
        wake_armed = false;
        use_uring = true;
        return true;
    }

    void uring_close() {
        use_uring = false;
        wake_armed = false;
        sq_pending = 0;
        if (sqes != nullptr) { ::munmap(sqes, sqes_sz); sqes = nullptr; }
        if (cq_ptr != MAP_FAILED && cq_ptr != sq_ptr) ::munmap(cq_ptr, cq_ring_sz);
        cq_ptr = MAP_FAILED;
        if (sq_ptr != MAP_FAILED) { ::munmap(sq_ptr, sq_ring_sz); sq_ptr = MAP_FAILED; }
        if (wake_fd >= 0) { ::close(wake_fd); wake_fd = -1; }
        if (ring_fd >= 0) { ::close(ring_fd); ring_fd = -1; }
    }

    bool uring_flush(unsigned min_complete, unsigned flags) {
        while (sq_pending > 0 || min_complete > 0) {
            const int rc = sys_io_uring_enter(ring_fd, sq_pending, min_complete, flags);
            if (rc < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            sq_pending = (uint32_t) rc <= sq_pending ? sq_pending - (uint32_t) rc : 0u;
            if (min_complete > 0) {
                const uint32_t h = *cq_head;
                const uint32_t t = std::atomic_ref<uint32_t>(*cq_tail).load(std::memory_order_acquire);
                if (t - h >= min_complete) min_complete = 0;
            }
            if (sq_pending == 0 && min_complete == 0) break;
        }
        return true;
    }

    struct io_uring_sqe* uring_get_sqe() {
        const uint32_t entries = *sq_entries;
        for (;;) {
            const uint32_t tail = *sq_tail;
            const uint32_t head = std::atomic_ref<uint32_t>(*sq_head).load(std::memory_order_acquire);
            if (tail - head < entries) {
                const uint32_t idx = tail & *sq_mask;
                struct io_uring_sqe* sqe = &sqes[idx];
                std::memset(sqe, 0, sizeof *sqe);
                sq_array[idx] = idx;
                return sqe;
            }
            if (!uring_flush(0, 0)) return nullptr;
        }
    }

    void uring_commit_sqe() {
        const uint32_t tail = *sq_tail;
        std::atomic_ref<uint32_t>(*sq_tail).store(tail + 1, std::memory_order_release);
        ++sq_pending;
    }

    void uring_arm_wake() {
        if (wake_armed) return;
        struct io_uring_sqe* sqe = uring_get_sqe();
        if (sqe == nullptr) return;
        sqe->opcode = IORING_OP_POLL_ADD;
        sqe->fd = wake_fd;
        sqe->poll32_events = POLLIN;
        sqe->user_data = DirectFile::WAKE_TAG;
        uring_commit_sqe();
        wake_armed = true;
    }

    int uring_reap(Completion* out, int max) {
        int n = 0;
        uint32_t head = *cq_head;
        const uint32_t tail = std::atomic_ref<uint32_t>(*cq_tail).load(std::memory_order_acquire);
        const uint32_t mask = *cq_mask;
        while (n < max && head != tail) {
            const struct io_uring_cqe& c = cqes[head & mask];
            ++head;
            if (c.user_data == DirectFile::WAKE_TAG) {
                wake_armed = false;
                uint64_t dummy = 0;
                while (::read(wake_fd, &dummy, sizeof dummy) == (ssize_t) sizeof dummy) {}
                out[n++] = Completion{DirectFile::WAKE_TAG, 0u, true};
            } else {
                out[n++] = Completion{c.user_data, c.res < 0 ? 0u : (uint32_t) c.res, c.res >= 0};
            }
        }
        std::atomic_ref<uint32_t>(*cq_head).store(head, std::memory_order_release);
        return n;
    }
#endif
    std::mutex mu;
    std::condition_variable cv_work, cv_done;
    std::deque<Pending> queue;
    std::deque<Completion> done;
    bool stop = false;
    std::vector<std::thread> pool;

    void worker() {
        std::unique_lock<std::mutex> lk(mu);
        for (;;) {
            cv_work.wait(lk, [&] { return stop || !queue.empty(); });
            if (stop && queue.empty()) return;
            const Pending p = queue.front();
            queue.pop_front();
            lk.unlock();
            const ssize_t got = pread(fd, p.buffer, p.length, (off_t) p.offset);
            lk.lock();
            done.push_back(Completion{p.tag, got < 0 ? 0u : (uint32_t) got, got >= 0});
            cv_done.notify_all();
        }
    }

    void stop_pool() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv_work.notify_all();
        for (std::thread& t : pool) t.join();
        pool.clear();
        stop = false;
    }
};

DirectFile::DirectFile() : impl_(new Impl) {}
DirectFile::~DirectFile() { close(); delete impl_; }

bool DirectFile::open(const std::string& path, std::string& err) {
    close();
#if defined(__APPLE__)   // macOS has no O_DIRECT: F_NOCACHE keeps the reads out of the unified buffer cache
    impl_->fd = ::open(path.c_str(), O_RDONLY);
    if (impl_->fd >= 0 && fcntl(impl_->fd, F_NOCACHE, 1) != 0) { ::close(impl_->fd); impl_->fd = -1; }
#else
    impl_->fd = ::open(path.c_str(), O_RDONLY | O_DIRECT);
#endif
    if (impl_->fd < 0) { err = "DirectFile: cannot open " + path; return false; }
    struct stat st;
    if (fstat(impl_->fd, &st) != 0) { err = "DirectFile: cannot size " + path; close(); return false; }
    impl_->size = (uint64_t) st.st_size;
#if defined(STRATA_HAS_IO_URING)
    if (uring_enabled() && impl_->uring_init()) return true;
#endif
    const int n = io_threads(16);
    for (int i = 0; i < n; ++i) impl_->pool.emplace_back([this] { strata::aux_cpus::pin_current_thread(); impl_->worker(); });
    return true;
}

void DirectFile::close() {
#if defined(STRATA_HAS_IO_URING)
    if (impl_->use_uring) impl_->uring_close();
#endif
    impl_->stop_pool();
    if (impl_->fd >= 0) ::close(impl_->fd);
    impl_->fd = -1;
    impl_->size = 0;
    impl_->done.clear();
    impl_->queue.clear();
}

bool DirectFile::is_open() const { return impl_->fd >= 0; }
uint64_t DirectFile::size() const { return impl_->size; }
uint32_t DirectFile::sector_alignment() const { return impl_->sector_align; }

bool DirectFile::submit(uint64_t offset, void* buffer, uint32_t length, uint64_t tag, std::string& err) {
    if (!is_open()) { err = "DirectFile: not open"; return false; }
    const uint32_t align = impl_->sector_align;
    if (offset % align || length % align || ((uintptr_t) buffer) % align || length == 0) {
        err = "DirectFile: unaligned request";
        return false;
    }
#if defined(STRATA_HAS_IO_URING)
    if (impl_->use_uring) {
        struct io_uring_sqe* sqe = impl_->uring_get_sqe();
        if (sqe == nullptr) { err = "DirectFile: io_uring submit failed"; return false; }
        sqe->opcode = IORING_OP_READ;
        sqe->fd = impl_->fd;
        sqe->off = offset;
        sqe->addr = (uint64_t) (uintptr_t) buffer;
        sqe->len = length;
        sqe->user_data = tag;
        impl_->uring_commit_sqe();
        return true;
    }
#endif
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        impl_->queue.push_back(Pending{offset, buffer, length, tag});
    }
    impl_->cv_work.notify_one();
    return true;
}

void DirectFile::wake() {
#if defined(STRATA_HAS_IO_URING)
    if (impl_->use_uring) {
        const uint64_t one = 1;
        const ssize_t wr = ::write(impl_->wake_fd, &one, sizeof one);
        (void) wr;
        return;
    }
#endif
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->done.push_back(Completion{WAKE_TAG, 0, true});
    impl_->cv_done.notify_all();
}

int DirectFile::wait(Completion* out, int max, int timeout_ms) {
#if defined(STRATA_HAS_IO_URING)
    if (impl_->use_uring) {
        if (max <= 0) return 0;
        impl_->uring_arm_wake();
        if (timeout_ms < 0) {
            const uint32_t h = *impl_->cq_head;
            const uint32_t t = std::atomic_ref<uint32_t>(*impl_->cq_tail).load(std::memory_order_acquire);
            if (t != h) {
                if (impl_->sq_pending > 0) (void) impl_->uring_flush(0, 0);
            } else {
                (void) impl_->uring_flush(1, IORING_ENTER_GETEVENTS);
            }
            return impl_->uring_reap(out, max);
        }
        if (impl_->sq_pending > 0) (void) impl_->uring_flush(0, 0);
        int n = impl_->uring_reap(out, max);
        if (n > 0 || timeout_ms == 0) return n;
        struct pollfd pfd{};
        pfd.fd = impl_->ring_fd;
        pfd.events = POLLIN;
        int prc;
        do { prc = ::poll(&pfd, 1, timeout_ms); } while (prc < 0 && errno == EINTR);
        return prc > 0 ? impl_->uring_reap(out, max) : 0;
    }
#endif
    std::unique_lock<std::mutex> lk(impl_->mu);
    if (impl_->done.empty() && timeout_ms != 0) {
        auto ready = [&] { return !impl_->done.empty(); };
        if (timeout_ms < 0) impl_->cv_done.wait(lk, ready);
        else impl_->cv_done.wait_for(lk, std::chrono::milliseconds(timeout_ms), ready);
    }
    int n = 0;
    while (n < max && !impl_->done.empty()) {
        out[n++] = impl_->done.front();
        impl_->done.pop_front();
    }
    return n;
}
#endif

}  // namespace strata::platform

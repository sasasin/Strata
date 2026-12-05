// diskread.c - the drive's read ceiling for the model files: O_DIRECT preads of BLK bytes on N threads over
// [OFF, OFF+LEN) of a file.  cc -O2 -pthread diskread.c -o diskread; ./diskread FILE THREADS BLK_MIB LEN_GIB [OFF_GIB]
#define _GNU_SOURCE
#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>

static int fd;
static size_t blk;
static long long off0, len;
static atomic_llong next;

static void* work(void* arg) {
    (void) arg;
    void* buf = NULL;
    if (posix_memalign(&buf, 4096, blk) != 0) return NULL;
    for (;;) {
        long long at = atomic_fetch_add(&next, (long long) blk);
        if (at >= len) break;
        if (getenv("RANDOM_STRIDE")) at = (at / blk) * (long long) atoi(getenv("RANDOM_STRIDE")) * blk % (40LL << 30);
        if (getenv("READAHEAD")) { if (readahead(fd, off0 + at, blk) != 0) { perror("readahead"); break; } continue; }
        ssize_t r = pread(fd, buf, blk, off0 + at);
        if (r <= 0) { perror("pread"); break; }
    }
    free(buf);
    return NULL;
}

int main(int argc, char** argv) {
    if (argc < 5) { fprintf(stderr, "usage: %s FILE THREADS BLK_MIB LEN_GIB [OFF_GIB]\n", argv[0]); return 2; }
    int n = atoi(argv[2]);
    blk = (size_t) (atof(argv[3]) * 1048576.0);
    len = (long long) (atof(argv[4]) * 1073741824.0);
    off0 = argc > 5 ? (long long) (atof(argv[5]) * 1073741824.0) : 0;
    fd = open(argv[1], O_RDONLY | (getenv("BUFFERED") || getenv("READAHEAD") ? 0 : O_DIRECT));
    if (fd < 0) { perror("open"); return 1; }
    pthread_t th[256];
    struct timespec a, b;
    clock_gettime(CLOCK_MONOTONIC, &a);
    for (int i = 0; i < n; ++i) pthread_create(&th[i], NULL, work, NULL);
    for (int i = 0; i < n; ++i) pthread_join(th[i], NULL);
    clock_gettime(CLOCK_MONOTONIC, &b);
    double s = (b.tv_sec - a.tv_sec) + (b.tv_nsec - a.tv_nsec) * 1e-9;
    printf("threads %d blk %.2f MiB: %.2f GiB in %.2f s = %.2f GB/s\n", n, blk / 1048576.0, len / 1073741824.0, s, len / s / 1e9);
    return 0;
}

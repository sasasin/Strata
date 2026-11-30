// LDS read bandwidth: every lane reads 16 bytes (ds_load_b128) from a conflict-free address, R reads in flight, a loop
#include <hip/hip_runtime.h>
#include <cstdio>
template <int R>
__global__ void __launch_bounds__(256) ldsbw(unsigned* out, int iters) {
    __shared__ uint4 s[4096];   // 64 KB
    for (int i = threadIdx.x; i < 4096; i += 256) s[i] = make_uint4(i, i + 1, i + 2, i + 3);
    __syncthreads();
    uint4 acc = make_uint4(0, 0, 0, 0);
    const int base = threadIdx.x;   // lanes read consecutive 16-byte slots
    for (int it = 0; it < iters; ++it) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint4 v = s[(base + 256 * r + 7 * it) & 4095];
            acc.x ^= v.x; acc.y += v.y; acc.z ^= v.z; acc.w += v.w;
        }
    }
    if ((acc.x ^ acc.y ^ acc.z ^ acc.w) == 0x12345678u) out[0] = 1;
}
int main() {
    unsigned* o; (void) hipMalloc(&o, 4);
    hipEvent_t e0, e1; (void) hipEventCreate(&e0); (void) hipEventCreate(&e1);
    const int iters = 4096;
    for (int bpw : {1, 2}) {
        const int blocks = 32 * bpw * 2;   // 32 WGPs (64 CUs); 64 KB a block: 1 a CU
        ldsbw<8><<<blocks, 256>>>(o, iters); (void) hipDeviceSynchronize();
        (void) hipEventRecord(e0);
        for (int r = 0; r < 10; ++r) ldsbw<8><<<blocks, 256>>>(o, iters);
        (void) hipEventRecord(e1); (void) hipEventSynchronize(e1);
        float ms; (void) hipEventElapsedTime(&ms, e0, e1);
        const double bytes = 10.0 * blocks * 256 * iters * 8 * 16.0;
        printf("blocks %d: %.2f TB/s\n", blocks, bytes / (ms * 1e9));
    }
}

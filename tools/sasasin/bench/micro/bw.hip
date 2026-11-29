#include <hip/hip_runtime.h>
#include <cstdio>
// streaming bandwidth: copy (read + write), read-only (sum), write-only, float4, 1 GiB buffers
__global__ void k_copy(const float4* __restrict__ a, float4* __restrict__ b, size_t n) {
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) b[i] = a[i];
}
__global__ void k_read(const float4* __restrict__ a, float* __restrict__ out, size_t n) {
    float s = 0.f;
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) { float4 v = a[i]; s += v.x + v.y + v.z + v.w; }
    if (s == 12345.f) out[0] = s;
}
__global__ void k_write(float4* __restrict__ b, size_t n) {
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) b[i] = make_float4(1, 2, 3, 4);
}
int main() {
    const size_t bytes = 1ull << 30, n = bytes / 16;
    float4 *a, *b; float* o;
    hipMalloc(&a, bytes); hipMalloc(&b, bytes); hipMalloc(&o, 4);
    hipMemset(a, 0, bytes); hipMemset(b, 0, bytes);
    hipEvent_t e0, e1; hipEventCreate(&e0); hipEventCreate(&e1);
    for (int grid : {1024, 4096, 16384}) {
        auto run = [&](const char* name, double mult, auto launch) {
            launch(); hipDeviceSynchronize();
            hipEventRecord(e0); for (int r = 0; r < 20; ++r) launch(); hipEventRecord(e1); hipEventSynchronize(e1);
            float ms = 0; hipEventElapsedTime(&ms, e0, e1);
            printf("grid %5d %-6s %.0f GB/s\n", grid, name, mult * bytes * 20 / (ms * 1e6));
        };
        run("copy", 2.0, [&] { k_copy<<<grid, 256>>>(a, b, n); });
        run("read", 1.0, [&] { k_read<<<grid, 256>>>(a, o, n); });
        run("write", 1.0, [&] { k_write<<<grid, 256>>>(b, n); });
    }
}

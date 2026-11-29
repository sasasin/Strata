// the gfx12 FP16 WMMA ceiling: every wave runs independent 16x16x16 WMMAs (8 accumulators) in a loop, no memory
#include <hip/hip_runtime.h>
#include <cstdio>
typedef _Float16 h8 __attribute__((ext_vector_type(8)));
typedef float f8 __attribute__((ext_vector_type(8)));
__global__ void __launch_bounds__(256) peak(float* out, int iters) {
    h8 a, b;
    for (int i = 0; i < 8; ++i) { a[i] = (_Float16) (threadIdx.x * 0.001f + i); b[i] = (_Float16) (i * 0.5f); }
    f8 c[8] = {};
    for (int it = 0; it < iters; ++it) {
#pragma unroll
        for (int j = 0; j < 8; ++j) c[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c[j]);
    }
    float s = 0;
    for (int j = 0; j < 8; ++j) for (int i = 0; i < 8; ++i) s += c[j][i];
    if (s == 1234.5f) out[0] = s;
}
int main() {
    float* o; hipMalloc(&o, 4);
    hipEvent_t e0, e1; hipEventCreate(&e0); hipEventCreate(&e1);
    const int iters = 4096;
    for (int blocks : {64 * 4, 64 * 8, 64 * 16}) {
        peak<<<blocks, 256>>>(o, iters); hipDeviceSynchronize();
        hipEventRecord(e0);
        for (int r = 0; r < 50; ++r) peak<<<blocks, 256>>>(o, iters);
        hipEventRecord(e1); hipEventSynchronize(e1);
        float ms; hipEventElapsedTime(&ms, e0, e1);
        const double flops = 50.0 * blocks * 8 /*waves*/ * iters * 8 * 16.0 * 16 * 16 * 2;
        printf("blocks %d: %.1f TFLOPS\n", blocks, flops / (ms * 1e9));
    }
}

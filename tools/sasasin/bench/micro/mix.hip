// WMMA + VALU mix: per iteration 8 independent WMMAs and V independent packed-half FMAs, W waves a block
#include <hip/hip_runtime.h>
#include <cstdio>
typedef _Float16 h8 __attribute__((ext_vector_type(8)));
typedef _Float16 h2 __attribute__((ext_vector_type(2)));
typedef float f8 __attribute__((ext_vector_type(8)));
template <int V>
__global__ void mix(float* out, int iters) {
    h8 a, b;
    for (int i = 0; i < 8; ++i) { a[i] = (_Float16) (threadIdx.x * 0.001f + i); b[i] = (_Float16) (i * 0.5f); }
    f8 c[8] = {};
    h2 v[16];
    for (int i = 0; i < 16; ++i) v[i] = h2{(_Float16) (threadIdx.x * 0.01f + i), (_Float16) 1.0f};
    const h2 m = {(_Float16) 0.999f, (_Float16) 0.999f}, k = {(_Float16) 0.001f, (_Float16) 0.001f};
    for (int it = 0; it < iters; ++it) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            c[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c[j]);
#pragma unroll
            for (int u = 0; u < V / 8; ++u) v[(j * (V / 8) + u) & 15] = v[(j * (V / 8) + u) & 15] * m + k;
        }
    }
    float s = 0;
    for (int j = 0; j < 8; ++j) for (int i = 0; i < 8; ++i) s += c[j][i];
    for (int i = 0; i < 16; ++i) s += (float) v[i][0];
    if (s == 1234.5f) out[0] = s;
}
template <int V> void run(float* o, int threads) {
    hipEvent_t e0, e1; (void) hipEventCreate(&e0); (void) hipEventCreate(&e1);
    const int iters = 2048, blocks = 64 * 2 * 8;
    mix<V><<<blocks, threads>>>(o, iters); (void) hipDeviceSynchronize();
    (void) hipEventRecord(e0);
    for (int r = 0; r < 20; ++r) mix<V><<<blocks, threads>>>(o, iters);
    (void) hipEventRecord(e1); (void) hipEventSynchronize(e1);
    float ms; (void) hipEventElapsedTime(&ms, e0, e1);
    const double flops = 20.0 * blocks * (threads / 32) * iters * 8 * 16.0 * 16 * 16 * 2;
    printf("V %3d threads %4d: %.1f TFLOPS (VALU per WMMA %.1f)\n", V, threads, flops / (ms * 1e9), V / 8.0);
}
int main() {
    float* o; (void) hipMalloc(&o, 4);
    for (int th : {128, 256}) { run<0>(o, th); run<8>(o, th); run<16>(o, th); run<32>(o, th); run<64>(o, th); run<128>(o, th); }
}

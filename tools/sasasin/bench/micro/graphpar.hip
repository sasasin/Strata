// Do independent branches of a HIP graph run at the same time on gfx1201?
// Chain = N small GEMV-like kernels (each reads its own 1.75 MB slice of a 512 MB buffer, beyond the MALL), one after
// another.  Graph A: one chain of 2N.  Graph B: two chains of N forked from one node (captured on two streams).
// If branches run concurrently, B is faster than A.
//     hipcc -O3 --offload-arch=gfx1201 graphpar.hip -o graphpar && ./graphpar
#include <hip/hip_runtime.h>
#include <cstdio>
#include <vector>
#define CK(x) do { hipError_t e = (x); if (e != hipSuccess) { printf("%s: %s\n", #x, hipGetErrorString(e)); return 1; } } while (0)

__global__ void __launch_bounds__(256) rd(const float4* __restrict__ a, float* __restrict__ out, int n) {
    float s = 0.f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) { float4 v = a[i]; s += v.x + v.y + v.z + v.w; }
    if (s == 12345.f) out[0] = s;
}
__global__ void empty_k() {}

int main(int argc, char** argv) {
    const int N = 200;                    // kernels per chain
    const size_t slice = 1792 * 1024;     // bytes per kernel
    const int nf4 = (int) (slice / 16);
    const size_t total = 512ull << 20;
    const int slices = (int) (total / slice);
    char* buf; float* o;
    CK(hipMalloc(&buf, total)); CK(hipMalloc(&o, 64)); CK(hipMemset(buf, 0, total));
    hipStream_t s0, s1; CK(hipStreamCreateWithFlags(&s0, hipStreamNonBlocking)); CK(hipStreamCreateWithFlags(&s1, hipStreamNonBlocking));
    hipEvent_t ef, ej, e0, e1;
    CK(hipEventCreateWithFlags(&ef, hipEventDisableTiming)); CK(hipEventCreateWithFlags(&ej, hipEventDisableTiming));
    CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));
    int grids[] = {64, 128, 256};
    for (int empty = 0; empty < 2; ++empty)
    for (int grid : grids) {
        int k = 0;
        auto launch = [&](hipStream_t st) {
            if (empty) empty_k<<<grid, 256, 0, st>>>();
            else rd<<<grid, 256, 0, st>>>(reinterpret_cast<const float4*>(buf + (size_t) (k++ % slices) * slice), o, nf4);
        };
        hipGraph_t ga, gb; hipGraphExec_t xa, xb;
        CK(hipStreamBeginCapture(s0, hipStreamCaptureModeGlobal));
        for (int i = 0; i < 2 * N; ++i) launch(s0);
        CK(hipStreamEndCapture(s0, &ga)); CK(hipGraphInstantiate(&xa, ga, nullptr, nullptr, 0));
        CK(hipStreamBeginCapture(s0, hipStreamCaptureModeGlobal));
        CK(hipEventRecord(ef, s0)); CK(hipStreamWaitEvent(s1, ef, 0));
        for (int i = 0; i < N; ++i) { launch(s0); launch(s1); }
        CK(hipEventRecord(ej, s1)); CK(hipStreamWaitEvent(s0, ej, 0));
        CK(hipStreamEndCapture(s0, &gb)); CK(hipGraphInstantiate(&xb, gb, nullptr, nullptr, 0));
        float ta = 0, tb = 0;
        for (int rep = 0; rep < 2; ++rep) {
            CK(hipGraphLaunch(xa, s0)); CK(hipGraphLaunch(xb, s0)); CK(hipStreamSynchronize(s0));
            CK(hipEventRecord(e0, s0)); for (int r = 0; r < 10; ++r) CK(hipGraphLaunch(xa, s0)); CK(hipEventRecord(e1, s0));
            CK(hipEventSynchronize(e1)); CK(hipEventElapsedTime(&ta, e0, e1));
            CK(hipEventRecord(e0, s0)); for (int r = 0; r < 10; ++r) CK(hipGraphLaunch(xb, s0)); CK(hipEventRecord(e1, s0));
            CK(hipEventSynchronize(e1)); CK(hipEventElapsedTime(&tb, e0, e1));
        }
        printf("%s grid %4d: one chain %.2f us/kernel, two branches %.2f us/kernel  (%.0f GB/s vs %.0f GB/s)\n",
               empty ? "empty" : "1.75MB", grid, ta * 1e3 / (10 * 2 * N), tb * 1e3 / (10 * 2 * N),
               empty ? 0.0 : slice * 2.0 * N * 10 / (ta * 1e6), empty ? 0.0 : slice * 2.0 * N * 10 / (tb * 1e6));
        hipGraphExecDestroy(xa); hipGraphExecDestroy(xb); hipGraphDestroy(ga); hipGraphDestroy(gb);
    }
    return 0;
}

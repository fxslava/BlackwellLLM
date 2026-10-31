// Minimal driver for ONE shape of the batched symmetric-INT4 GEMM, so `ncu` has
// exactly one kernel name and a controlled launch count to work with.
//
// bench_batched_int4.cu is the correctness+speed harness; it sweeps 8 shapes and
// builds an FP64 CPU reference for each, which makes an `ncu --set full` replay
// (dozens of passes per launch) impractical. This does nothing but allocate,
// fill and launch.
//
// Build:  cmd /c "build_inc.bat prof_batched_int4"     (adds -I src)
// Usage:  prof_batched_int4.exe <out_features> <in_features> [T] [iters] [group]
//                               [splits]
// `splits` picks the split-K configuration (P7 item 1), over the same workspace
// the engine gives the launcher: 0 (the default) is the launcher's own rule,
// i.e. what the engine actually runs; 1 forces the single-split kernel, which
// is the pre-split-K path and what the ncu_p7_* reports in this directory were
// taken with; > 1 forces exactly that many.
// Profile:
//   ncu --set full --kernel-name "regex:sym_int4_gemm_batched_kernel" \
//       --launch-count 1 --launch-skip 3 \
//       prof_batched_int4.exe 12288 4096 64 8
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <random>
#include <vector>
#include <cuda_runtime.h>
#include <cuda_bf16.h>

#include "kernels/sym_int4_linear.cu"

#define CK(x) do { cudaError_t e=(x); if(e!=cudaSuccess){ \
    printf("CUDA %s @ %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); exit(1);} } while(0)

int main(int argc, char** argv) {
    if (argc < 3) {
        printf("usage: %s <out_features> <in_features> [T=64] [iters=8] [group=32] "
               "[splits=0]\n", argv[0]);
        return 2;
    }
    const int M = std::atoi(argv[1]);
    const int K = std::atoi(argv[2]);
    const int T = (argc > 3) ? std::atoi(argv[3]) : 64;
    const int iters = (argc > 4) ? std::atoi(argv[4]) : 8;
    const int G = (argc > 5) ? std::atoi(argv[5]) : 32;
    const int S = (argc > 6) ? std::atoi(argv[6]) : 0;   // 0 = the launcher's rule

    const size_t words = (size_t)K / 8, groups = (size_t)K / G;
    std::vector<int32_t> h_packed((size_t)M * words);
    std::vector<__nv_bfloat16> h_sc((size_t)M * groups);
    std::vector<float> h_x((size_t)T * K);

    std::mt19937 rng(12345);
    std::uniform_int_distribution<uint32_t> nib(0, 15);
    std::normal_distribution<float> nrm(0.0f, 1.0f);
    for (auto& w : h_packed) {
        uint32_t v = 0;
        for (int j = 0; j < 8; ++j) v |= (nib(rng) & 0xFu) << (4 * j);
        w = (int32_t)v;
    }
    for (auto& s : h_sc) s = __float2bfloat16(nrm(rng) * 0.02f);
    for (auto& v : h_x) v = nrm(rng);

    int32_t* d_packed; CK(cudaMalloc(&d_packed, h_packed.size() * 4));
    __nv_bfloat16* d_sc; CK(cudaMalloc(&d_sc, h_sc.size() * 2));
    float* d_x; CK(cudaMalloc(&d_x, h_x.size() * 4));
    float* d_y; CK(cudaMalloc(&d_y, (size_t)T * M * 4));
    CK(cudaMemcpy(d_packed, h_packed.data(), h_packed.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_sc, h_sc.data(), h_sc.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice));

    // The same split-K scratch the engine hands the launcher, so `ncu` sees the
    // grid the engine actually launches rather than the single-split one.
    const size_t ws_floats = sym_int4_gemm_splitk_workspace_floats();
    float* d_ws = nullptr; CK(cudaMalloc(&d_ws, ws_floats * sizeof(float)));
    const SymInt4SplitKWorkspace splitk{d_ws, ws_floats, S};

    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    launch_batched_sym_int4_gemm(d_packed, d_sc, d_x, d_y, M, K, G, T, splitk);
    launch_batched_sym_int4_gemm(d_packed, d_sc, d_x, d_y, M, K, G, T, splitk);
    CK(cudaDeviceSynchronize()); CK(cudaGetLastError());

    CK(cudaEventRecord(a));
    for (int i = 0; i < iters; ++i)
        launch_batched_sym_int4_gemm(d_packed, d_sc, d_x, d_y, M, K, G, T, splitk);
    CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
    float ms = 0; CK(cudaEventElapsedTime(&ms, a, b));
    CK(cudaGetLastError());

    // Weight bytes are the DRAM floor: packed int4 + one bf16 scale per group.
    const double wbytes = (double)M * words * 4.0 + (double)M * groups * 2.0;
    const double us = (double)ms * 1e3 / iters;
    printf("%6dx%-6d T=%3d G=%d splits=%s : %8.1f us   %6.1f GB/s weight   "
           "%6.1f GFLOP/s\n",
           M, K, T, G, S == 0 ? "rule" : (S == 1 ? "1 (no split)" : ">1"), us,
           wbytes / (us * 1e-6) / 1e9,
           2.0 * (double)M * K * T / (us * 1e-6) / 1e9);

    CK(cudaFree(d_ws));
    CK(cudaFree(d_packed)); CK(cudaFree(d_sc)); CK(cudaFree(d_x)); CK(cudaFree(d_y));
    return 0;
}

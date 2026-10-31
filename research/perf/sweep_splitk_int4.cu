// Split-factor sweep for the batched symmetric-INT4 GEMM (P7 item 1).
//
// prof_batched_int4.cu drives ONE shape with the launcher's own split rule, so
// `ncu` sees one kernel name. This one FORCES each split factor in turn on each
// of the four real prefill shapes, which is how the rule in sym_int4_linear.cu
// was chosen rather than guessed -- and it re-checks every forced result
// against the single-split path, so a faster number that is also wrong cannot
// pass unnoticed.
//
// Build:  cmd /c "build_inc.bat sweep_splitk_int4"      (adds -I src)
// Usage:  sweep_splitk_int4.exe [T=64] [iters=30] [group=32]
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cmath>
#include <random>
#include <vector>
#include <cuda_runtime.h>
#include <cuda_bf16.h>

#include "kernels/sym_int4_linear.cu"

#define CK(x) do { cudaError_t e=(x); if(e!=cudaSuccess){ \
    printf("CUDA %s @ %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); exit(1);} } while(0)

int main(int argc, char** argv) {
    const int T     = (argc > 1) ? std::atoi(argv[1]) : 64;
    const int iters = (argc > 2) ? std::atoi(argv[2]) : 30;
    const int G     = (argc > 3) ? std::atoi(argv[3]) : 32;

    struct Shape { int M, K; const char* what; };
    const Shape shapes[] = {
        {12288, 4096,  "mlp.gate/up_proj"},
        { 8192, 4096,  "fa.q_proj / la.in_proj_qkv"},
        { 4096, 4096,  "la.out_proj / fa.o_proj"},
        { 4096, 12288, "mlp.down_proj"},
    };
    const int split_factors[] = {0, 1, 2, 3, 4, 5, 6, 8, 12};  // 0 = the rule

    // The production bound is sized for the RULE's maximum split count, so
    // forcing a larger factor here would be clamped by the buffer rather than
    // measured. The sweep exists to find out whether the rule's ceiling is the
    // right one, so it allocates 16x and reports the production bound next to it.
    const size_t ws_bound  = sym_int4_gemm_splitk_workspace_floats();
    const size_t ws_floats = ws_bound * 16;
    float* d_ws = nullptr; CK(cudaMalloc(&d_ws, ws_floats * sizeof(float)));
    printf("workspace: production bound %zu floats (%.2f MB), sweep uses %.2f MB\n\n",
           ws_bound, (double)ws_bound * 4.0 / (1 << 20),
           (double)ws_floats * 4.0 / (1 << 20));

    std::mt19937 rng(12345);
    std::uniform_int_distribution<uint32_t> nib(0, 15);
    std::normal_distribution<float> nrm(0.0f, 1.0f);

    for (const Shape& s : shapes) {
        const size_t words = (size_t)s.K / 8, groups = (size_t)s.K / G;
        std::vector<int32_t> h_packed((size_t)s.M * words);
        std::vector<__nv_bfloat16> h_sc((size_t)s.M * groups);
        std::vector<float> h_x((size_t)T * s.K);
        for (auto& w : h_packed) {
            uint32_t v = 0;
            for (int j = 0; j < 8; ++j) v |= (nib(rng) & 0xFu) << (4 * j);
            w = (int32_t)v;
        }
        for (auto& v : h_sc) v = __float2bfloat16(nrm(rng) * 0.02f);
        for (auto& v : h_x)  v = nrm(rng);

        int32_t* d_packed; CK(cudaMalloc(&d_packed, h_packed.size() * 4));
        __nv_bfloat16* d_sc; CK(cudaMalloc(&d_sc, h_sc.size() * 2));
        float* d_x; CK(cudaMalloc(&d_x, h_x.size() * 4));
        float* d_y; CK(cudaMalloc(&d_y, (size_t)T * s.M * 4));
        CK(cudaMemcpy(d_packed, h_packed.data(), h_packed.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_sc, h_sc.data(), h_sc.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice));

        // The single-split result is the reference every forced split is scored
        // against: split-K reassociates the K sum, so the bar is a relative
        // Frobenius error, not equality.
        std::vector<float> base((size_t)T * s.M), got((size_t)T * s.M);
        launch_batched_sym_int4_gemm(d_packed, d_sc, d_x, d_y, s.M, s.K, G, T);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(base.data(), d_y, base.size() * 4, cudaMemcpyDeviceToHost));

        const double wbytes = (double)s.M * words * 4.0 + (double)s.M * groups * 2.0;
        printf("%6dx%-6d  %s\n", s.M, s.K, s.what);
        for (const int f : split_factors) {
            SymInt4SplitKWorkspace ws{d_ws, ws_floats, f};
            int kps = 0;
            const int actual = choose_splits(s.M, s.K, T, ws, &kps);
            cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
            launch_batched_sym_int4_gemm(d_packed, d_sc, d_x, d_y, s.M, s.K, G, T, ws);
            launch_batched_sym_int4_gemm(d_packed, d_sc, d_x, d_y, s.M, s.K, G, T, ws);
            CK(cudaDeviceSynchronize()); CK(cudaGetLastError());
            CK(cudaMemcpy(got.data(), d_y, got.size() * 4, cudaMemcpyDeviceToHost));

            double num = 0.0, den = 0.0;
            for (size_t i = 0; i < base.size(); ++i) {
                const double d = (double)got[i] - (double)base[i];
                num += d * d; den += (double)base[i] * (double)base[i];
            }
            const double rel = std::sqrt(num / (den > 0.0 ? den : 1.0));

            CK(cudaEventRecord(a));
            for (int i = 0; i < iters; ++i)
                launch_batched_sym_int4_gemm(d_packed, d_sc, d_x, d_y, s.M, s.K, G, T, ws);
            CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
            float ms = 0; CK(cudaEventElapsedTime(&ms, a, b));
            CK(cudaGetLastError());
            CK(cudaEventDestroy(a)); CK(cudaEventDestroy(b));

            const double us = (double)ms * 1e3 / iters;
            const int grid = ((s.M + 63) / 64) * ((T + 63) / 64) * actual;
            char label[8];
            if (f == 0) snprintf(label, sizeof(label), "rule");
            else        snprintf(label, sizeof(label), "%d", f);
            printf("   splits %-5s-> %2d (K/split %5d, grid %4d) : %8.1f us  "
                   "%6.1f GB/s  %7.1f GFLOP/s   rel_vs_1split %.2e\n",
                   label, actual, kps, grid, us, wbytes / (us * 1e-6) / 1e9,
                   2.0 * (double)s.M * s.K * T / (us * 1e-6) / 1e9, rel);
        }
        printf("\n");
        CK(cudaFree(d_packed)); CK(cudaFree(d_sc)); CK(cudaFree(d_x)); CK(cudaFree(d_y));
    }
    CK(cudaFree(d_ws));
    return 0;
}

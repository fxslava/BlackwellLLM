// Correctness + speed of the batched symmetric-INT4 GEMM against the per-row
// GEMV sweep it replaces, on Qwen3.5-9B prefill shapes.
//
// This #includes the PRODUCTION kernel so there is one source of truth -- no
// copy of the kernel lives here. Build:
//   cmd /c "build.bat bench_batched_int4"
//
// Reported per shape:
//   sweep   - T sequential launches of launch_sym_int4_gemv (what prefill does)
//   batched - one launch_batched_sym_int4_gemm over all T rows
//   rel     - relative Frobenius error of batched vs an FP64 CPU reference, and
//             of the sweep vs the same reference, so the TF32 cost is visible
//             next to the FP32 path's own error rather than on its own.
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

template <typename F>
static double time_us(F&& f, int warm, int iters) {
    for (int i = 0; i < warm; ++i) f();
    CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    CK(cudaEventRecord(a));
    for (int i = 0; i < iters; ++i) f();
    CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
    float ms = 0; CK(cudaEventElapsedTime(&ms, a, b));
    CK(cudaEventDestroy(a)); CK(cudaEventDestroy(b));
    return (double)ms * 1e3 / iters;
}

static double rel_frobenius(const std::vector<float>& got, const std::vector<double>& ref) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = (double)got[i] - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
    }
    return std::sqrt(num / (den > 1e-30 ? den : 1e-30));
}

struct Shape { const char* name; int out; int in; };

int main(int argc, char** argv) {
    const int T = (argc > 1) ? std::atoi(argv[1]) : 64;   // prefill tile
    const int G = 32;
    cudaDeviceProp prop{}; CK(cudaGetDeviceProperties(&prop, 0));
    printf("Device: %s, %d SMs.  T = %d token rows, group_size = %d\n\n",
           prop.name, prop.multiProcessorCount, T, G);

    std::vector<Shape> shapes = {
        {"lin_attn in_proj_qkv  8192x4096",  8192,  4096},
        {"lin_attn in_proj_z    4096x4096",  4096,  4096},
        {"lin_attn out_proj     4096x4096",  4096,  4096},
        {"full_attn q_proj      8192x4096",  8192,  4096},
        {"full_attn k/v_proj    1024x4096",  1024,  4096},
        {"full_attn o_proj      4096x4096",  4096,  4096},
        {"mlp gate/up_proj     12288x4096", 12288,  4096},
        {"mlp down_proj         4096x12288", 4096, 12288},
    };

    printf("| %-32s | %10s | %10s | %7s | %10s | %10s |\n",
           "shape", "sweep(us)", "batch(us)", "speedup", "rel batch", "rel sweep");
    printf("|----------------------------------|------------|------------|---------|------------|------------|\n");

    double tot_sweep = 0, tot_batch = 0;
    std::mt19937 rng(4242);
    std::normal_distribution<float> nrm(0.0f, 1.0f);
    std::uniform_int_distribution<int> q4(0, 15);

    for (const Shape& s : shapes) {
        const int words = s.in / 8, groups = s.in / G;
        std::vector<int32_t> h_packed((size_t)s.out * words);
        std::vector<__nv_bfloat16> h_sc((size_t)s.out * groups);
        std::vector<float> h_x((size_t)T * s.in);

        for (auto& w : h_packed) {
            uint32_t v = 0;
            for (int t = 0; t < 8; ++t) v |= ((uint32_t)q4(rng) & 0xF) << (4 * t);
            w = (int32_t)v;
        }
        for (auto& sc : h_sc) sc = __float2bfloat16(nrm(rng) * 0.02f);
        for (auto& v : h_x) v = nrm(rng);

        // FP64 reference over the same dequantized weights.
        std::vector<double> ref((size_t)T * s.out);
        for (int t = 0; t < T; ++t) {
            const float* xrow = h_x.data() + (size_t)t * s.in;
            for (int o = 0; o < s.out; ++o) {
                double acc = 0.0;
                for (int p = 0; p < words; ++p) {
                    const uint32_t w = (uint32_t)h_packed[(size_t)o * words + p];
                    for (int j = 0; j < 8; ++j) {
                        const int q = (int)((w >> (4 * j)) & 0xF) - 8;
                        const int ki = p * 8 + j;
                        acc += (double)xrow[ki] * (double)q *
                               (double)__bfloat162float(h_sc[(size_t)o * groups + ki / G]);
                    }
                }
                ref[(size_t)t * s.out + o] = acc;
            }
        }

        int32_t* d_packed; CK(cudaMalloc(&d_packed, h_packed.size() * 4));
        CK(cudaMemcpy(d_packed, h_packed.data(), h_packed.size() * 4, cudaMemcpyHostToDevice));
        __nv_bfloat16* d_sc; CK(cudaMalloc(&d_sc, h_sc.size() * 2));
        CK(cudaMemcpy(d_sc, h_sc.data(), h_sc.size() * 2, cudaMemcpyHostToDevice));
        float* d_x; CK(cudaMalloc(&d_x, h_x.size() * 4));
        CK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice));
        float* d_y; CK(cudaMalloc(&d_y, (size_t)T * s.out * 4));

        auto sweep = [&] {
            for (int t = 0; t < T; ++t)
                launch_sym_int4_gemv(d_packed, d_sc, d_x + (size_t)t * s.in,
                                     d_y + (size_t)t * s.out, s.out, s.in, G);
        };
        auto batched = [&] {
            launch_batched_sym_int4_gemm(d_packed, d_sc, d_x, d_y, s.out, s.in, G, T);
        };

        std::vector<float> got((size_t)T * s.out);
        CK(cudaMemset(d_y, 0, (size_t)T * s.out * 4));
        batched(); CK(cudaDeviceSynchronize()); CK(cudaGetLastError());
        CK(cudaMemcpy(got.data(), d_y, got.size() * 4, cudaMemcpyDeviceToHost));
        const double rel_b = rel_frobenius(got, ref);

        CK(cudaMemset(d_y, 0, (size_t)T * s.out * 4));
        sweep(); CK(cudaDeviceSynchronize()); CK(cudaGetLastError());
        CK(cudaMemcpy(got.data(), d_y, got.size() * 4, cudaMemcpyDeviceToHost));
        const double rel_s = rel_frobenius(got, ref);

        // Residual variant must equal plain + the prior contents.
        CK(cudaMemset(d_y, 0, (size_t)T * s.out * 4));
        launch_batched_sym_int4_gemm_residual(d_packed, d_sc, d_x, d_y, s.out, s.in, G, T);
        launch_batched_sym_int4_gemm_residual(d_packed, d_sc, d_x, d_y, s.out, s.in, G, T);
        CK(cudaDeviceSynchronize());
        std::vector<float> twice((size_t)T * s.out);
        CK(cudaMemcpy(twice.data(), d_y, twice.size() * 4, cudaMemcpyDeviceToHost));
        std::vector<double> ref2(ref.size());
        for (size_t i = 0; i < ref.size(); ++i) ref2[i] = 2.0 * ref[i];
        const double rel_r = rel_frobenius(twice, ref2);

        const double us_s = time_us(sweep, 2, 5);
        const double us_b = time_us(batched, 5, 30);
        tot_sweep += us_s; tot_batch += us_b;

        printf("| %-32s | %10.1f | %10.1f | %6.1fx | %10.2e | %10.2e |\n",
               s.name, us_s, us_b, us_s / us_b, rel_b, rel_s);
        if (rel_b > 6e-3) printf("  !! batched rel error %.3e exceeds the 6e-3 house bar\n", rel_b);
        if (std::fabs(rel_r - rel_b) > 1e-3)
            printf("  !! residual variant disagrees: rel %.3e vs plain %.3e\n", rel_r, rel_b);

        CK(cudaFree(d_packed)); CK(cudaFree(d_sc)); CK(cudaFree(d_x)); CK(cudaFree(d_y));
    }

    printf("\nSum over the 8 shapes: sweep %.0f us | batched %.0f us (%.1fx)\n",
           tot_sweep, tot_batch, tot_sweep / tot_batch);
    printf("One prefill token over the 32-layer stack (24 linear-attn x 6 + 8 full-attn x 7\n"
           "projections, divided by T=%d): see docs/PERF_QWEN35_HYBRID.md for the roll-up.\n", T);
    return 0;
}

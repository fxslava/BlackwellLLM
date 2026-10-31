// Accuracy of the INT4 GEMV thread mappings against an FP64 reference, on
// realistic random data (the timing benchmark memsets a byte pattern, which
// makes every nibble identical -- fine for bandwidth, useless for rounding).
//
// The question this answers: when the warp-per-row mapping changes the summation
// order, does the result get WORSE than the thread-per-row kernel, or merely
// DIFFERENT? A parity test that compares two engine paths to each other cannot
// tell those apart; FP64 can.
//
//   nvcc -O3 -arch=sm_120 -o accuracy_int4_gemv.exe accuracy_int4_gemv.cu
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cmath>
#include <random>
#include <vector>
#include <cuda_runtime.h>
#include <cuda_bf16.h>

#define CK(x) do { cudaError_t e=(x); if(e!=cudaSuccess){ \
    printf("CUDA %s @ %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); exit(1);} } while(0)

// --- the production kernel (thread per row), verbatim ----------------------
__global__ void v0_thread(const int32_t* __restrict__ packed,
                          const __nv_bfloat16* __restrict__ scales,
                          const float* __restrict__ x, float* __restrict__ y,
                          int out_features, int in_features, int group_size) {
    const int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= out_features) return;
    const int words_per_row = in_features / 8;
    const int groups_per_row = in_features / group_size;
    const int32_t* wrow = packed + (size_t)o * words_per_row;
    const __nv_bfloat16* srow = scales + (size_t)o * groups_per_row;
    float acc = 0.0f;
    for (int p = 0; p < words_per_row; ++p) {
        const uint32_t w = (uint32_t)wrow[p];
        const int in_base = p * 8;
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            const int nib = (int)((w >> (4 * t)) & 0xF) - 8;
            const int in_idx = in_base + t;
            acc += x[in_idx] * (float)nib * __bfloat162float(srow[in_idx / group_size]);
        }
    }
    y[o] = acc;
}

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;

// --- v1: warp per row, lanes STRIDED over the row (the prototype in the engine)
__global__ void __launch_bounds__(kThreads)
v1_warp_strided(const int32_t* __restrict__ packed,
                const __nv_bfloat16* __restrict__ scales,
                const float* __restrict__ x, float* __restrict__ y,
                int out_features, int in_features, int group_size) {
    const int row = blockIdx.x * kWarps + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= out_features) return;
    const int words_per_row = in_features / 8;
    const int groups_per_row = in_features / group_size;
    const int wpg = group_size / 8;
    const int32_t* wrow = packed + (size_t)row * words_per_row;
    const __nv_bfloat16* srow = scales + (size_t)row * groups_per_row;
    float acc = 0.0f;
    for (int p = lane; p < words_per_row; p += 32) {
        const uint32_t w = (uint32_t)__ldg(wrow + p);
        const float scale = __bfloat162float(__ldg(srow + p / wpg));
        const int in_base = p * 8;
        float dot = 0.0f;
        #pragma unroll
        for (int t = 0; t < 8; ++t)
            dot = fmaf(__ldg(x + in_base + t), (float)((int)((w >> (4*t)) & 0xF) - 8), dot);
        acc = fmaf(dot, scale, acc);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) y[row] = acc;
}

// --- v4: warp per row, lanes own CONTIGUOUS spans. Each lane sums a 1/32 slice
// of the row in order, then the tree reduction combines 32 partials -- i.e. the
// summation becomes pairwise over the row instead of strided-interleaved, which
// is the standard accuracy-preserving layout. Loads are 128 B per lane-step so
// coalescing is worse than v1 on paper; this file only measures error.
__global__ void __launch_bounds__(kThreads)
v4_warp_contig(const int32_t* __restrict__ packed,
               const __nv_bfloat16* __restrict__ scales,
               const float* __restrict__ x, float* __restrict__ y,
               int out_features, int in_features, int group_size) {
    const int row = blockIdx.x * kWarps + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= out_features) return;
    const int words_per_row = in_features / 8;
    const int groups_per_row = in_features / group_size;
    const int wpg = group_size / 8;
    const int32_t* wrow = packed + (size_t)row * words_per_row;
    const __nv_bfloat16* srow = scales + (size_t)row * groups_per_row;

    const int span = (words_per_row + 31) / 32;
    const int p0 = lane * span;
    const int p1 = min(p0 + span, words_per_row);

    float acc = 0.0f;
    for (int p = p0; p < p1; ++p) {
        const uint32_t w = (uint32_t)__ldg(wrow + p);
        const float scale = __bfloat162float(__ldg(srow + p / wpg));
        const int in_base = p * 8;
        float dot = 0.0f;
        #pragma unroll
        for (int t = 0; t < 8; ++t)
            dot = fmaf(__ldg(x + in_base + t), (float)((int)((w >> (4*t)) & 0xF) - 8), dot);
        acc = fmaf(dot, scale, acc);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) y[row] = acc;
}

struct Shape { const char* name; int out; int in; };

int main() {
    const int G = 32;
    std::mt19937 rng(12345);
    std::normal_distribution<float> xn(0.0f, 1.0f);
    std::uniform_int_distribution<int> nib(0, 15);

    std::vector<Shape> shapes = {
        {"4096x4096  (o_proj/out_proj)", 4096, 4096},
        {"12288x4096 (gate/up_proj)",   12288, 4096},
        {"4096x12288 (down_proj)",       4096, 12288},
    };

    printf("Error vs an FP64 reference over the same dequantized weights.\n");
    printf("Inputs: x ~ N(0,1), nibbles uniform on [0,15], scales ~ |N(0,1)|*0.01 rounded to bf16.\n\n");
    printf("| %-28s | %12s | %12s | %12s |\n", "shape", "v0 thread", "v1 strided", "v4 contiguous");
    printf("|------------------------------|--------------|--------------|--------------|\n");

    for (const Shape& s : shapes) {
        const int words = s.in / 8, groups = s.in / G;
        std::vector<int32_t> h_packed((size_t)s.out * words);
        std::vector<__nv_bfloat16> h_sc((size_t)s.out * groups);
        std::vector<float> h_x(s.in);

        for (auto& w : h_packed) {
            uint32_t v = 0;
            for (int t = 0; t < 8; ++t) v |= ((uint32_t)nib(rng) & 0xF) << (4 * t);
            w = (int32_t)v;
        }
        for (auto& sc : h_sc) sc = __float2bfloat16(std::fabs(xn(rng)) * 0.01f);
        for (auto& v : h_x) v = xn(rng);

        // FP64 reference, same dequantized values, summed in row order.
        std::vector<double> ref(s.out);
        for (int o = 0; o < s.out; ++o) {
            double acc = 0.0;
            for (int p = 0; p < words; ++p) {
                const uint32_t w = (uint32_t)h_packed[(size_t)o * words + p];
                for (int t = 0; t < 8; ++t) {
                    const int q = (int)((w >> (4 * t)) & 0xF) - 8;
                    const int in_idx = p * 8 + t;
                    acc += (double)h_x[in_idx] * (double)q *
                           (double)__bfloat162float(h_sc[(size_t)o * groups + in_idx / G]);
                }
            }
            ref[o] = acc;
        }
        double ref_rms = 0.0;
        for (double v : ref) ref_rms += v * v;
        ref_rms = std::sqrt(ref_rms / s.out);

        int32_t* d_packed; CK(cudaMalloc(&d_packed, h_packed.size()*4));
        CK(cudaMemcpy(d_packed, h_packed.data(), h_packed.size()*4, cudaMemcpyHostToDevice));
        __nv_bfloat16* d_sc; CK(cudaMalloc(&d_sc, h_sc.size()*2));
        CK(cudaMemcpy(d_sc, h_sc.data(), h_sc.size()*2, cudaMemcpyHostToDevice));
        float* d_x; CK(cudaMalloc(&d_x, s.in*4));
        CK(cudaMemcpy(d_x, h_x.data(), s.in*4, cudaMemcpyHostToDevice));
        float* d_y; CK(cudaMalloc(&d_y, s.out*4));
        std::vector<float> got(s.out);

        auto err_of = [&](int which) {
            CK(cudaMemset(d_y, 0, s.out*4));
            if (which == 0)
                v0_thread<<<(s.out+255)/256, 256>>>(d_packed, d_sc, d_x, d_y, s.out, s.in, G);
            else if (which == 1)
                v1_warp_strided<<<(s.out+kWarps-1)/kWarps, kThreads>>>(d_packed, d_sc, d_x, d_y, s.out, s.in, G);
            else
                v4_warp_contig<<<(s.out+kWarps-1)/kWarps, kThreads>>>(d_packed, d_sc, d_x, d_y, s.out, s.in, G);
            CK(cudaDeviceSynchronize());
            CK(cudaGetLastError());
            CK(cudaMemcpy(got.data(), d_y, s.out*4, cudaMemcpyDeviceToHost));
            double se = 0.0;
            for (int o = 0; o < s.out; ++o) {
                const double d = (double)got[o] - ref[o];
                se += d * d;
            }
            return std::sqrt(se / s.out) / ref_rms;   // relative RMS error
        };

        printf("| %-28s | %12.3e | %12.3e | %12.3e |\n", s.name, err_of(0), err_of(1), err_of(2));

        CK(cudaFree(d_packed)); CK(cudaFree(d_sc)); CK(cudaFree(d_x)); CK(cudaFree(d_y));
    }
    printf("\n(relative RMS error against FP64; lower is better)\n");
    return 0;
}

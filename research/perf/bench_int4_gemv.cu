// Standalone micro-benchmark: the production COMPRESSED_TENSORS_INT4 GEMV
// (src/kernels/sym_int4_linear.cu, copied verbatim as v0) against candidate
// thread mappings, on the real Qwen3.5-9B projection shapes.
//
// Why standalone: tests/benchmarks globs only *.cpp, so a candidate __global__
// cannot live there. Build:
//   nvcc -O3 -arch=sm_120 -o bench_int4_gemv.exe bench_int4_gemv.cu
//
// Buffers hold non-zero byte patterns; the dequant is branch-free so timing is
// independent of the nibble values. Candidates are checked against v0
// numerically before timing (worst relative diff printed per shape).
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>
#include <cuda_bf16.h>

#define CK(x) do { cudaError_t e=(x); if(e!=cudaSuccess){ \
    printf("CUDA %s @ %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); exit(1);} } while(0)

// ===========================================================================
// v0: production kernel, copied verbatim from src/kernels/sym_int4_linear.cu.
// One thread per output feature; the thread walks its whole weight row.
// ===========================================================================
__global__ void v0_thread_per_row(const int32_t* __restrict__ packed,
                                  const __nv_bfloat16* __restrict__ scales,
                                  const float* __restrict__ x,
                                  float* __restrict__ y,
                                  int out_features, int in_features, int group_size) {
    const int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= out_features) return;

    const int words_per_row  = in_features / 8;
    const int groups_per_row = in_features / group_size;
    const int32_t* __restrict__ wrow       = packed + (size_t)o * words_per_row;
    const __nv_bfloat16* __restrict__ srow = scales + (size_t)o * groups_per_row;

    float acc = 0.0f;
    for (int p = 0; p < words_per_row; ++p) {
        const uint32_t w = static_cast<uint32_t>(wrow[p]);
        const int in_base = p * 8;
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            const int nib = (int)((w >> (4 * t)) & 0xF) - 8;
            const int in_idx = in_base + t;
            const float scale = __bfloat162float(srow[in_idx / group_size]);
            acc += x[in_idx] * (float)nib * scale;
        }
    }
    y[o] = acc;
}

constexpr int kThreads = 256;
constexpr int kWarps   = kThreads / 32;

// ===========================================================================
// v1: one WARP per output row. Lanes stride the row in int32 words, one
// __shfl_down reduction at the end. This is the shape bf16_linear.cu and
// e8w5_linear.cu already use. No vectorization, no shared staging: it isolates
// the parallelism change alone.
// ===========================================================================
__global__ void __launch_bounds__(kThreads)
v1_warp_per_row(const int32_t* __restrict__ packed,
                const __nv_bfloat16* __restrict__ scales,
                const float* __restrict__ x,
                float* __restrict__ y,
                int out_features, int in_features, int group_size) {
    const int row  = blockIdx.x * kWarps + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= out_features) return;

    const int words_per_row   = in_features / 8;
    const int groups_per_row  = in_features / group_size;
    const int words_per_group = group_size / 8;
    const int32_t* __restrict__ wrow       = packed + (size_t)row * words_per_row;
    const __nv_bfloat16* __restrict__ srow = scales + (size_t)row * groups_per_row;

    float acc = 0.0f;
    for (int p = lane; p < words_per_row; p += 32) {
        const uint32_t w  = static_cast<uint32_t>(__ldg(wrow + p));
        const float scale = __bfloat162float(__ldg(srow + p / words_per_group));
        const int in_base = p * 8;
        float dot = 0.0f;
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            const int nib = (int)((w >> (4 * t)) & 0xF) - 8;
            dot = fmaf(__ldg(x + in_base + t), (float)nib, dot);
        }
        acc = fmaf(dot, scale, acc);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) y[row] = acc;
}

// ===========================================================================
// v2: warp per row + 16-byte vector loads. group_size=32 is exactly 4 int32
// words, so one int4 load is one quantization group -> one scale per load and
// a fully coalesced 512 B per warp instruction. x is staged in shared memory
// (every row re-reads the same x).
// ===========================================================================
__global__ void __launch_bounds__(kThreads)
v2_warp_vec4(const int32_t* __restrict__ packed,
             const __nv_bfloat16* __restrict__ scales,
             const float* __restrict__ x,
             float* __restrict__ y,
             int out_features, int in_features, int /*group_size*/) {
    extern __shared__ float xs[];
    for (int i = threadIdx.x; i < in_features; i += kThreads) xs[i] = x[i];
    __syncthreads();

    const int row  = blockIdx.x * kWarps + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= out_features) return;

    const int quads_per_row = in_features / 32;           // == groups_per_row
    const int4* __restrict__ wrow = reinterpret_cast<const int4*>(packed)
                                    + (size_t)row * quads_per_row;
    const __nv_bfloat16* __restrict__ srow = scales + (size_t)row * quads_per_row;

    float acc = 0.0f;
    for (int q = lane; q < quads_per_row; q += 32) {
        const int4 w = __ldg(wrow + q);
        const float scale = __bfloat162float(__ldg(srow + q));
        const uint32_t ww[4] = { (uint32_t)w.x, (uint32_t)w.y, (uint32_t)w.z, (uint32_t)w.w };
        const int in_base = q * 32;
        float dot = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int nib = (int)((ww[j] >> (4 * t)) & 0xF) - 8;
                dot = fmaf(xs[in_base + j * 8 + t], (float)nib, dot);
            }
        }
        acc = fmaf(dot, scale, acc);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) y[row] = acc;
}

// ===========================================================================
// v3: v2 with four independent accumulators -- deeper ILP across the dependent
// FMA chain. Tells us whether v2 is latency- or bandwidth-limited.
// ===========================================================================
__global__ void __launch_bounds__(kThreads)
v3_warp_vec4_ilp(const int32_t* __restrict__ packed,
                 const __nv_bfloat16* __restrict__ scales,
                 const float* __restrict__ x,
                 float* __restrict__ y,
                 int out_features, int in_features, int /*group_size*/) {
    extern __shared__ float xs[];
    for (int i = threadIdx.x; i < in_features; i += kThreads) xs[i] = x[i];
    __syncthreads();

    const int row  = blockIdx.x * kWarps + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= out_features) return;

    const int quads_per_row = in_features / 32;
    const int4* __restrict__ wrow = reinterpret_cast<const int4*>(packed)
                                    + (size_t)row * quads_per_row;
    const __nv_bfloat16* __restrict__ srow = scales + (size_t)row * quads_per_row;

    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    for (int q = lane; q < quads_per_row; q += 32) {
        const int4 w = __ldg(wrow + q);
        const float scale = __bfloat162float(__ldg(srow + q));
        const uint32_t ww[4] = { (uint32_t)w.x, (uint32_t)w.y, (uint32_t)w.z, (uint32_t)w.w };
        const int in_base = q * 32;
        float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            d0 = fmaf(xs[in_base +      t], (float)((int)((ww[0] >> (4*t)) & 0xF) - 8), d0);
            d1 = fmaf(xs[in_base +  8 + t], (float)((int)((ww[1] >> (4*t)) & 0xF) - 8), d1);
            d2 = fmaf(xs[in_base + 16 + t], (float)((int)((ww[2] >> (4*t)) & 0xF) - 8), d2);
            d3 = fmaf(xs[in_base + 24 + t], (float)((int)((ww[3] >> (4*t)) & 0xF) - 8), d3);
        }
        a0 = fmaf(d0, scale, a0); a1 = fmaf(d1, scale, a1);
        a2 = fmaf(d2, scale, a2); a3 = fmaf(d3, scale, a3);
    }
    float acc = (a0 + a1) + (a2 + a3);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) y[row] = acc;
}

// ===========================================================================
// v5: v1 plus 4-deep LOAD BATCHING. ncu says v1 reaches 88% warp residency but
// only 36.6% DRAM throughput at 1.20 inst/cycle, i.e. it is latency-bound on the
// per-lane chain (load -> 8 nibble extracts -> 8 FMA -> next load), not starved
// of warps and not out of bandwidth. This issues 4 independent __ldg before
// consuming any of them, so each lane keeps 4 memory requests in flight.
// ===========================================================================
__global__ void __launch_bounds__(kThreads)
v5_warp_batched_loads(const int32_t* __restrict__ packed,
                      const __nv_bfloat16* __restrict__ scales,
                      const float* __restrict__ x,
                      float* __restrict__ y,
                      int out_features, int in_features, int group_size) {
    const int row  = blockIdx.x * kWarps + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= out_features) return;

    const int words_per_row   = in_features / 8;
    const int groups_per_row  = in_features / group_size;
    const int words_per_group = group_size / 8;
    const int32_t* __restrict__ wrow       = packed + (size_t)row * words_per_row;
    const __nv_bfloat16* __restrict__ srow = scales + (size_t)row * groups_per_row;

    constexpr int kDeep = 4;
    float acc = 0.0f;
    int p = lane;
    for (; p + 32 * (kDeep - 1) < words_per_row; p += 32 * kDeep) {
        uint32_t w[kDeep];
        float    s[kDeep];
        #pragma unroll
        for (int u = 0; u < kDeep; ++u) {
            w[u] = static_cast<uint32_t>(__ldg(wrow + p + 32 * u));
            s[u] = __bfloat162float(__ldg(srow + (p + 32 * u) / words_per_group));
        }
        #pragma unroll
        for (int u = 0; u < kDeep; ++u) {
            const int in_base = (p + 32 * u) * 8;
            float dot = 0.0f;
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int nib = (int)((w[u] >> (4 * t)) & 0xF) - 8;
                dot = fmaf(__ldg(x + in_base + t), (float)nib, dot);
            }
            acc = fmaf(dot, s[u], acc);
        }
    }
    for (; p < words_per_row; p += 32) {
        const uint32_t w  = static_cast<uint32_t>(__ldg(wrow + p));
        const float scale = __bfloat162float(__ldg(srow + p / words_per_group));
        const int in_base = p * 8;
        float dot = 0.0f;
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            const int nib = (int)((w >> (4 * t)) & 0xF) - 8;
            dot = fmaf(__ldg(x + in_base + t), (float)nib, dot);
        }
        acc = fmaf(dot, scale, acc);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) y[row] = acc;
}

// --- pure read-bandwidth probe: the practical ceiling for these shapes ------
__global__ void stream_read(const int4* __restrict__ p, size_t n4, float* __restrict__ sink) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    int4 acc = make_int4(0, 0, 0, 0);
    for (; i < n4; i += (size_t)gridDim.x * blockDim.x) {
        int4 v = __ldg(p + i);
        acc.x ^= v.x; acc.y ^= v.y; acc.z ^= v.z; acc.w ^= v.w;
    }
    if ((acc.x | acc.y | acc.z | acc.w) == 0x7fffffff) sink[0] = 1.0f;
}

struct Shape { const char* name; int out; int in; };

static double peak_gbs() {
    int dev = 0; CK(cudaGetDevice(&dev));
    int clk = 0, bw = 0;
    CK(cudaDeviceGetAttribute(&clk, cudaDevAttrMemoryClockRate, dev));
    CK(cudaDeviceGetAttribute(&bw,  cudaDevAttrGlobalMemoryBusWidth, dev));
    return 2.0 * clk * 1e3 * (bw / 8.0) / 1e9;
}

template <typename F>
static double time_us(F&& f, int warm = 10, int iters = 50) {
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

int main() {
    const int G = 32;
    cudaDeviceProp prop{}; CK(cudaGetDeviceProperties(&prop, 0));
    const double pk = peak_gbs();
    printf("Device: %s, %d SMs, theoretical peak %.0f GB/s\n", prop.name,
           prop.multiProcessorCount, pk);

    {
        size_t bytes = 1ull << 30;
        int4* buf; CK(cudaMalloc(&buf, bytes)); CK(cudaMemset(buf, 0x5A, bytes));
        float* sink; CK(cudaMalloc(&sink, 4));
        size_t n4 = bytes / sizeof(int4);
        double us = time_us([&]{ stream_read<<<prop.multiProcessorCount * 16, 256>>>(buf, n4, sink); });
        double gbs = bytes / (us * 1e-6) / 1e9;
        printf("Measured streaming-read ceiling: %.0f GB/s (%.1f%% of theoretical)\n\n",
               gbs, 100.0 * gbs / pk);
        CK(cudaFree(buf)); CK(cudaFree(sink));
    }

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

    printf("| %-32s | %11s | %9s | %7s | %6s | %7s |\n",
           "shape", "variant", "time(us)", "GB/s", "%peak", "vs v0");
    printf("|----------------------------------|-------------|-----------|---------|--------|---------|\n");

    double tot_v0 = 0, tot_v1 = 0, tot_v2 = 0, tot_v3 = 0, tot_v5 = 0;

    for (const Shape& s : shapes) {
        const int words  = s.in / 8;
        const int groups = s.in / G;
        const size_t wbytes = (size_t)s.out * words * sizeof(int32_t);
        const size_t sbytes = (size_t)s.out * groups * sizeof(__nv_bfloat16);
        const double bytes  = (double)wbytes + sbytes + s.in * 4.0 + s.out * 4.0;

        int32_t* packed; CK(cudaMalloc(&packed, wbytes)); CK(cudaMemset(packed, 0x53, wbytes));
        __nv_bfloat16* sc; CK(cudaMalloc(&sc, sbytes)); CK(cudaMemset(sc, 0x35, sbytes));
        float* x; CK(cudaMalloc(&x, s.in * 4)); CK(cudaMemset(x, 0x3E, s.in * 4));
        float* y; CK(cudaMalloc(&y, s.out * 4));
        std::vector<float> h_ref(s.out), h_got(s.out);

        const int smem = s.in * (int)sizeof(float);

        auto run0 = [&]{ v0_thread_per_row<<<(s.out+255)/256, 256>>>(packed, sc, x, y, s.out, s.in, G); };
        auto run1 = [&]{ v1_warp_per_row<<<(s.out+kWarps-1)/kWarps, kThreads>>>(packed, sc, x, y, s.out, s.in, G); };
        auto run2 = [&]{ v2_warp_vec4<<<(s.out+kWarps-1)/kWarps, kThreads, smem>>>(packed, sc, x, y, s.out, s.in, G); };
        auto run3 = [&]{ v3_warp_vec4_ilp<<<(s.out+kWarps-1)/kWarps, kThreads, smem>>>(packed, sc, x, y, s.out, s.in, G); };
        auto run5 = [&]{ v5_warp_batched_loads<<<(s.out+kWarps-1)/kWarps, kThreads>>>(packed, sc, x, y, s.out, s.in, G); };

        run0(); CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(h_ref.data(), y, s.out*4, cudaMemcpyDeviceToHost));
        double worst = 0;
        auto check = [&](auto&& run, const char* tag) {
            CK(cudaMemset(y, 0, s.out*4)); run(); CK(cudaDeviceSynchronize());
            CK(cudaGetLastError());
            CK(cudaMemcpy(h_got.data(), y, s.out*4, cudaMemcpyDeviceToHost));
            double m = 0, ref_scale = 0;
            for (int i = 0; i < s.out; ++i) {
                m = fmax(m, fabs((double)h_got[i] - (double)h_ref[i]));
                ref_scale = fmax(ref_scale, fabs((double)h_ref[i]));
            }
            double rel = ref_scale > 0 ? m / ref_scale : m;
            if (rel > 1e-5) printf("  !! %s rel-diff %.3e vs v0 on %s\n", tag, rel, s.name);
            worst = fmax(worst, rel);
        };
        check(run1, "v1"); check(run2, "v2"); check(run3, "v3"); check(run5, "v5");

        struct R { const char* tag; double us; };
        R rs[5] = { {"v0 thread",   time_us(run0)}, {"v1 warp",     time_us(run1)},
                    {"v2 vec4",     time_us(run2)}, {"v3 vec4+ilp", time_us(run3)},
                    {"v5 warp+4ld", time_us(run5)} };
        tot_v0 += rs[0].us; tot_v1 += rs[1].us; tot_v2 += rs[2].us; tot_v3 += rs[3].us;
        tot_v5 += rs[4].us;

        for (int i = 0; i < 5; ++i) {
            const double gbs = bytes / (rs[i].us * 1e-6) / 1e9;
            printf("| %-32s | %11s | %9.1f | %7.1f | %5.1f%% | %6.2fx |\n",
                   i == 0 ? s.name : "", rs[i].tag, rs[i].us, gbs, 100.0*gbs/pk,
                   rs[0].us / rs[i].us);
        }
        printf("| %-32s | %11s | %9s | %7s | %6s | %7s |\n",
               "", "(rel-diff)", "", "", "", "");
        printf("|   max rel-diff vs v0: %-9.1e |             |           |         |        |         |\n", worst);

        CK(cudaFree(packed)); CK(cudaFree(sc)); CK(cudaFree(x)); CK(cudaFree(y));
    }

    printf("\nSum over the 8 shapes (one call each): v0 %.0f us | v1 %.0f us (%.2fx) | "
           "v2 %.0f us (%.2fx) | v3 %.0f us (%.2fx)\n",
           tot_v0, tot_v1, tot_v0/tot_v1, tot_v2, tot_v0/tot_v2, tot_v3, tot_v0/tot_v3);

    // One decoded token over the whole 32-layer stack, counting each projection
    // the engine actually launches:
    //   24 linear-attn layers: qkv + z + out + gate + up + down
    //    8 full-attn  layers:  q + k + v + o   + gate + up + down
    printf("\nNOTE: multiply per-shape times by the stack's launch counts to get the\n"
           "per-token INT4 projection cost (24 linear-attn + 8 full-attn layers).\n");
    return 0;
}

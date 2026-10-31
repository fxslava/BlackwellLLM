#include "sym_int4_linear.cuh"

// ===========================================================================
// One WARP per output feature (decode GEMV: M = 1). The 32 lanes stride the
// weight row in int32 words, each unpacking 8 signed nibbles, and one
// __shfl_down tree closes the dot. This is the shape bf16_linear.cu and
// e8w5_linear.cu already use, and it is a contract of this file: out_features
// is the ONLY source of parallelism a GEMV has, so a thread-per-row mapping
// cannot fill the GPU. The earlier thread-per-row version of this kernel ran at
// 0.8-9.8% of peak DRAM bandwidth with 16.6% warp residency, and its runtime
// was a function of in_features ALONE -- 431 us whether out_features was 1024
// or 12288. Replacing the mapping measured 6.2x on prefill and 5.3x on decode
// end to end for Qwen3.5-9B. See docs/PERF_QWEN35_HYBRID.md for the profiles.
//
// Accuracy: the 32-way tree reduction is pairwise summation where the
// thread-per-row walk was a 4096..12288-term sequential sum, so this kernel is
// ~10x CLOSER to an FP64 reference (1.1e-07 vs 1.1e-06 relative RMS), not
// merely different. It is NOT bit-identical to the old mapping; parity against
// the golden dumps is the gate, never bit-equality.
// ===========================================================================

constexpr int kThreadsPerBlock = 256;
constexpr int kWarpsPerBlock   = kThreadsPerBlock / 32;

// kWordAligned: group_size is a whole number of int32 words (group_size % 8 == 0),
// so one word maps to exactly one scale and the per-element `in_idx / group_size`
// divide collapses to one lookup per word. The generic instantiation keeps the
// per-element indexing -- the SAME warp mapping, just a scale load per nibble --
// so an unusual group_size costs a few lookups, never the parallelism.
template <bool kResidual, bool kWordAligned>
__global__ void __launch_bounds__(kThreadsPerBlock)
sym_int4_gemv_kernel(const int32_t* __restrict__ packed,
                     const __nv_bfloat16* __restrict__ scales,
                     const float* __restrict__ x,
                     float* __restrict__ y,
                     int out_features, int in_features, int group_size) {
    const int o    = blockIdx.x * kWarpsPerBlock + (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31u);
    if (o >= out_features) return;

    const int words_per_row  = in_features / 8;
    const int groups_per_row = in_features / group_size;
    const int32_t* __restrict__ wrow       = packed + (size_t)o * words_per_row;
    const __nv_bfloat16* __restrict__ srow = scales + (size_t)o * groups_per_row;

    float acc = 0.0f;
    for (int p = lane; p < words_per_row; p += 32) {
        const uint32_t w = static_cast<uint32_t>(__ldg(wrow + p));
        const int in_base = p * 8;

        if (kWordAligned) {
            const float scale = __bfloat162float(__ldg(srow + p / (group_size / 8)));
            float dot = 0.0f;
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                // compressed-tensors stores the signed value q in [-8,7] as the
                // unsigned nibble q+8; recover it by subtracting the 2^(bits-1)
                // offset (NOT a two's-complement sign-extend).
                const int nib = (int)((w >> (4 * t)) & 0xF) - 8;
                dot = fmaf(__ldg(x + in_base + t), (float)nib, dot);
            }
            // Scaling the word's partial dot once is exact here: all 8 nibbles
            // share the group, so it factors out of the sum.
            acc = fmaf(dot, scale, acc);
        } else {
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int nib = (int)((w >> (4 * t)) & 0xF) - 8;
                const int in_idx = in_base + t;
                const float scale = __bfloat162float(__ldg(srow + in_idx / group_size));
                acc = fmaf(__ldg(x + in_idx) * scale, (float)nib, acc);
            }
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);

    if (lane == 0) {
        if (kResidual) y[o] += acc;
        else           y[o]  = acc;
    }
}

static void launch(const int32_t* d_packed, const __nv_bfloat16* d_scales,
                   const float* d_x, float* d_y, int out_features, int in_features,
                   int group_size, bool residual, cudaStream_t stream) {
    // One warp per output row, kWarpsPerBlock rows per block.
    const int blocks = (out_features + kWarpsPerBlock - 1) / kWarpsPerBlock;
    const bool aligned = (group_size % 8 == 0);

    if (residual) {
        if (aligned)
            sym_int4_gemv_kernel<true, true><<<blocks, kThreadsPerBlock, 0, stream>>>(
                d_packed, d_scales, d_x, d_y, out_features, in_features, group_size);
        else
            sym_int4_gemv_kernel<true, false><<<blocks, kThreadsPerBlock, 0, stream>>>(
                d_packed, d_scales, d_x, d_y, out_features, in_features, group_size);
    } else {
        if (aligned)
            sym_int4_gemv_kernel<false, true><<<blocks, kThreadsPerBlock, 0, stream>>>(
                d_packed, d_scales, d_x, d_y, out_features, in_features, group_size);
        else
            sym_int4_gemv_kernel<false, false><<<blocks, kThreadsPerBlock, 0, stream>>>(
                d_packed, d_scales, d_x, d_y, out_features, in_features, group_size);
    }
}

void launch_sym_int4_gemv(const int32_t* d_packed, const __nv_bfloat16* d_scales,
                          const float* d_x, float* d_y, int out_features,
                          int in_features, int group_size, cudaStream_t stream) {
    launch(d_packed, d_scales, d_x, d_y, out_features, in_features, group_size, false, stream);
}

void launch_sym_int4_gemv_residual(const int32_t* d_packed, const __nv_bfloat16* d_scales,
                                   const float* d_x, float* d_y_accum, int out_features,
                                   int in_features, int group_size, cudaStream_t stream) {
    launch(d_packed, d_scales, d_x, d_y_accum, out_features, in_features, group_size, true, stream);
}

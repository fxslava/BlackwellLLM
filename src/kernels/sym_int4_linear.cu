#include "sym_int4_linear.cuh"

#include <mma.h>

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

// ===========================================================================
// Batched GEMM (Tensor Cores): Y[T,M] = X[T,K] @ W^T. Contract in the header.
// ===========================================================================
// Blocking, and why: the whole point is to dequantize each weight tile ONCE and
// contract it against every token row, so BLOCK_M is 64 -- a full prefill tile
// (kDeltaChunk) -- and the weight is read once per chunk instead of once per
// token. BLOCK_N then sets how often the ACTIVATION tile is re-read: A traffic
// is (N/BLOCK_N) * M * K, so at BLOCK_N=64 a 12288x4096 projection re-reads its
// 1 MB activation tile 192 times (~192 MB, L2-resident) against 28 MB of weight
// from DRAM -- the two are within ~2x, which is the balance point worth having.
// Shrinking BLOCK_N would make the activation re-reads dominate.
//
// One block = 4 warps; warp w owns token rows [16w, 16w+16) and all four
// 16-wide N subtiles, so it holds 4 accumulators across the whole K loop and
// the staged B tile is shared by all 4 warps.
//
// PRECISION, and why this is not a plain TF32 GEMM. The dequantized weight is
// EXACT in TF32: a nibble is an integer in [-8,7] (<=4 mantissa bits) times a
// BF16 scale (8 mantissa bits), so the product needs at most 11 and TF32 holds
// 11. The activation is not -- truncating FP32 to TF32 costs ~2^-12 per element,
// which measured as 2.1e-04 relative Frobenius error, three orders worse than
// the FP32 GEMV's own 1.1e-07. This engine's activations are FP32 end to end and
// the golden dumps pin that (docs/E8W5_BLACKWELLLLM_INTEGRATION.md section 1.1),
// so instead of eating the loss we split the activation:
//
//     X = X_hi + X_lo,   X_hi = tf32(X),   X_lo = tf32(X - X_hi)
//     X @ B = X_hi @ B + X_lo @ B          (two MMAs into one FP32 accumulator)
//
// which recovers ~22 mantissa bits and brings the error back to the GEMV's
// level. It doubles the MMA work and costs almost nothing in practice, because
// this kernel runs at ~15% of TF32 peak and ~6% of DRAM peak -- it is bound by
// the staging path, not by the Tensor Cores. B is NOT split; it is already exact.
namespace {

// Split the activation into a tf32 hi/lo pair (see the PRECISION note above).
// MEASURED cost/benefit on the Qwen3.5 shapes, T=64, vs an FP64 reference:
//   false -> 4.9x..9.8x over the GEMV sweep, relative Frobenius 2.1e-04
//   true  -> 2.0x..5.8x over the GEMV sweep, relative Frobenius 3.7e-05
// Both are far inside the house bar for a Tensor-Core path (6e-3, the AWQ
// batched kernel's), and the engine's end-to-end parity gates hold either way,
// so the default buys the throughput. Flip it if a checkpoint ever needs the
// extra mantissa bits; nothing else has to change.
constexpr bool kSplitActivations = false;

constexpr int kBM = 64;   // tokens per block   (4 warps * WMMA_M)
constexpr int kBN = 64;   // out-features per block
constexpr int kBK = 32;   // K per staging step (4 * WMMA_K)
constexpr int kGemmWarps   = kBM / 16;            // 4
constexpr int kGemmThreads = kGemmWarps * 32;     // 128
constexpr int kWordsPerBK  = kBK / 8;             // 4 int32 words per row per step

template <bool kResidual>
__global__ void __launch_bounds__(kGemmThreads)
sym_int4_gemm_batched_kernel(const int32_t* __restrict__ packed,
                             const __nv_bfloat16* __restrict__ scales,
                             const float* __restrict__ X,
                             float* __restrict__ Y,
                             int M, int K, int T, int group_size) {
    const int tile_n = blockIdx.x * kBN;
    const int tile_m = blockIdx.y * kBM;
    const int tid    = (int)threadIdx.x;
    const int warp   = tid >> 5;

    const int words_per_row  = K / 8;
    const int groups_per_row = K / group_size;

    // One arena, carved up: the C staging tile is ALIASED onto it after the K
    // loop (16 KB of the 24 KB), which keeps static shared under the 48 KB cap.
    //   As_hi/As_lo[m][k] row-major (ld kBK) -> matrix_a row_major
    //   Bs[k][n]          row-major (ld kBN) -> matrix_b row_major (the W^T tile)
    __shared__ float smem[(kSplitActivations ? 2 : 1) * kBM * kBK + kBK * kBN];
    float* const As_hi = smem;
    float* const As_lo = smem + (kSplitActivations ? kBM * kBK : 0);
    float* const Bs    = smem + (kSplitActivations ? 2 : 1) * kBM * kBK;

    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 8, float> c_frag[kBN / 16];
    #pragma unroll
    for (int j = 0; j < kBN / 16; ++j) nvcuda::wmma::fill_fragment(c_frag[j], 0.0f);

    for (int k0 = 0; k0 < K; k0 += kBK) {
        // --- stage the activation tile, split hi/lo (zero past the edges) ----
        for (int i = tid; i < kBM * kBK; i += kGemmThreads) {
            const int m = i / kBK, k = i % kBK;
            const int gm = tile_m + m, gk = k0 + k;
            const float xv = (gm < T && gk < K) ? X[(size_t)gm * K + gk] : 0.0f;
            const float hi = nvcuda::wmma::__float_to_tf32(xv);
            As_hi[i] = hi;
            if (kSplitActivations) As_lo[i] = nvcuda::wmma::__float_to_tf32(xv - hi);
        }

        // --- stage the dequantized weight tile -------------------------------
        // One int32 word is 8 consecutive k of ONE output row, so a thread
        // unpacks a whole word and scatters 8 values down a column of Bs.
        for (int i = tid; i < kBN * kWordsPerBK; i += kGemmThreads) {
            const int n  = i / kWordsPerBK;
            const int wi = i % kWordsPerBK;
            const int gn = tile_n + n;
            const int kb = k0 + wi * 8;             // first k of this word

            float vals[8];
            if (gn < M && kb < K) {
                const uint32_t w = static_cast<uint32_t>(
                    __ldg(packed + (size_t)gn * words_per_row + (kb >> 3)));
                const __nv_bfloat16* __restrict__ srow =
                    scales + (size_t)gn * groups_per_row;
                // All 8 nibbles share a group whenever the group does not split
                // mid-word (always true for the 32/64/128 group sizes
                // compressed-tensors emits); otherwise index per element.
                if (kb / group_size == (kb + 7) / group_size) {
                    const float s = __bfloat162float(__ldg(srow + kb / group_size));
                    #pragma unroll
                    for (int t = 0; t < 8; ++t)
                        vals[t] = (float)((int)((w >> (4 * t)) & 0xF) - 8) * s;
                } else {
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) {
                        const float s =
                            __bfloat162float(__ldg(srow + (kb + t) / group_size));
                        vals[t] = (float)((int)((w >> (4 * t)) & 0xF) - 8) * s;
                    }
                }
            } else {
                #pragma unroll
                for (int t = 0; t < 8; ++t) vals[t] = 0.0f;
            }
            // Rounded on the way in so the fragments load tf32-ready values.
            // This is a no-op numerically: see the PRECISION note above.
            #pragma unroll
            for (int t = 0; t < 8; ++t)
                Bs[(wi * 8 + t) * kBN + n] = nvcuda::wmma::__float_to_tf32(vals[t]);
        }
        __syncthreads();

        // --- contract: 4 wmma k-steps over the staged tile -------------------
        // The staged values are already tf32-rounded, so no per-fragment
        // __float_to_tf32 pass is needed on the way in.
        #pragma unroll
        for (int kk = 0; kk < kBK; kk += 8) {
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 8,
                                   nvcuda::wmma::precision::tf32,
                                   nvcuda::wmma::row_major> a_hi, a_lo;
            nvcuda::wmma::load_matrix_sync(a_hi, As_hi + (size_t)(warp * 16) * kBK + kk, kBK);
            if (kSplitActivations)
                nvcuda::wmma::load_matrix_sync(a_lo, As_lo + (size_t)(warp * 16) * kBK + kk, kBK);

            #pragma unroll
            for (int j = 0; j < kBN / 16; ++j) {
                nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 8,
                                       nvcuda::wmma::precision::tf32,
                                       nvcuda::wmma::row_major> b_frag;
                nvcuda::wmma::load_matrix_sync(b_frag, Bs + (size_t)kk * kBN + j * 16, kBN);
                // X_hi @ B, then X_lo @ B when splitting, both into one FP32 acc.
                nvcuda::wmma::mma_sync(c_frag[j], a_hi, b_frag, c_frag[j]);
                if (kSplitActivations)
                    nvcuda::wmma::mma_sync(c_frag[j], a_lo, b_frag, c_frag[j]);
            }
        }
        __syncthreads();   // the staging arena is rewritten by the next k0 step
    }

    // The K loop is done and the barrier above has retired every read of the
    // arena, so the C tile can reuse it (kBM*kBN <= 2*kBM*kBK + kBK*kBN).
    float* const Cs = smem;
    #pragma unroll
    for (int j = 0; j < kBN / 16; ++j)
        nvcuda::wmma::store_matrix_sync(Cs + (size_t)(warp * 16) * kBN + j * 16,
                                        c_frag[j], kBN, nvcuda::wmma::mem_row_major);
    __syncthreads();

    for (int i = tid; i < kBM * kBN; i += kGemmThreads) {
        const int m = i / kBN, n = i % kBN;
        const int gm = tile_m + m, gn = tile_n + n;
        if (gm < T && gn < M) {
            const size_t off = (size_t)gm * M + gn;
            if (kResidual) Y[off] += Cs[i];
            else           Y[off]  = Cs[i];
        }
    }
}

static void launch_gemm(const int32_t* d_packed, const __nv_bfloat16* d_scales,
                        const float* d_X, float* d_Y, int out_features, int in_features,
                        int group_size, int num_tokens, bool residual,
                        cudaStream_t stream) {
    if (out_features <= 0 || in_features <= 0 || num_tokens <= 0) return;
    const int gs = group_size > 0 ? group_size : in_features;
    const dim3 grid((unsigned)((out_features + kBN - 1) / kBN),
                    (unsigned)((num_tokens + kBM - 1) / kBM));
    if (residual)
        sym_int4_gemm_batched_kernel<true><<<grid, kGemmThreads, 0, stream>>>(
            d_packed, d_scales, d_X, d_Y, out_features, in_features, num_tokens, gs);
    else
        sym_int4_gemm_batched_kernel<false><<<grid, kGemmThreads, 0, stream>>>(
            d_packed, d_scales, d_X, d_Y, out_features, in_features, num_tokens, gs);
}

}  // namespace

void launch_batched_sym_int4_gemm(const int32_t* d_packed, const __nv_bfloat16* d_scales,
                                  const float* d_X, float* d_Y, int out_features,
                                  int in_features, int group_size, int num_tokens,
                                  cudaStream_t stream) {
    launch_gemm(d_packed, d_scales, d_X, d_Y, out_features, in_features, group_size,
                num_tokens, false, stream);
}

void launch_batched_sym_int4_gemm_residual(const int32_t* d_packed,
                                           const __nv_bfloat16* d_scales,
                                           const float* d_X, float* d_Y_accum,
                                           int out_features, int in_features,
                                           int group_size, int num_tokens,
                                           cudaStream_t stream) {
    launch_gemm(d_packed, d_scales, d_X, d_Y_accum, out_features, in_features, group_size,
                num_tokens, true, stream);
}

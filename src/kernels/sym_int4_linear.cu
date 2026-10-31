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
                             float* __restrict__ partials,
                             int M, int K, int T, int group_size,
                             int k_per_split) {
    const int tile_n = blockIdx.x * kBN;
    const int tile_m = blockIdx.y * kBM;
    const int tid    = (int)threadIdx.x;
    const int warp   = tid >> 5;

    // Split-K slice (see the header). gridDim.z == 1 is passed k_per_split == K,
    // so k_lo/k_hi collapse to 0/K and this is the ORIGINAL loop, instruction
    // for instruction -- one kernel body, no second copy to drift. k_per_split
    // is always a whole number of kBK steps, so a boundary never splits a tile.
    const int split = (int)blockIdx.z;
    const int k_lo  = split * k_per_split;
    const int k_hi  = (k_lo + k_per_split < K) ? (k_lo + k_per_split) : K;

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

    for (int k0 = k_lo; k0 < k_hi; k0 += kBK) {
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

    // Single split: the accumulator IS the result, written exactly as it was
    // before split-K existed (residual accumulate included). Split-K: each
    // split owns one [T, M] fp32 plane of `partials` and writes it plainly; the
    // reduce kernel below sums the planes and applies the residual ONCE, so the
    // += is never raced and never reassociated per split.
    float* const out = (gridDim.z == 1) ? Y : (partials + (size_t)split * T * M);
    for (int i = tid; i < kBM * kBN; i += kGemmThreads) {
        const int m = i / kBN, n = i % kBN;
        const int gm = tile_m + m, gn = tile_n + n;
        if (gm < T && gn < M) {
            const size_t off = (size_t)gm * M + gn;
            if (kResidual && gridDim.z == 1) out[off] += Cs[i];
            else                             out[off]  = Cs[i];
        }
    }
}

// Cross-split reduction: Y[i] (+)= sum_s partials[s][i], one thread per output
// element, summed in ASCENDING split order. Deterministic by construction --
// the sum order does not depend on block scheduling, so the result is bitwise
// reproducible run to run. That is why this exists instead of an atomicAdd
// epilogue in the GEMM itself: atomics would be neither reproducible nor
// stable, and this engine's gates compare logits (see the header).
//
// Every element of every plane is written by exactly one GEMM block -- the one
// owning that output tile -- so there is no uninitialized plane to skip.
constexpr int kReduceThreads = 256;

template <bool kResidual>
__global__ void __launch_bounds__(kReduceThreads)
sym_int4_splitk_reduce_kernel(const float* __restrict__ partials,
                              float* __restrict__ Y,
                              size_t n, int splits) {
    const size_t i = (size_t)blockIdx.x * kReduceThreads + threadIdx.x;
    if (i >= n) return;
    float acc = partials[i];
    for (int s = 1; s < splits; ++s) acc += partials[(size_t)s * n + i];
    if (kResidual) Y[i] += acc;
    else           Y[i]  = acc;
}

// ---------------------------------------------------------------------------
// The one device fact the split rule needs, queried ONCE. A failed query leaves
// sm_count at 1, where the cost model below ties everywhere and every shape
// keeps splits == 1 -- the safe answer, not a wrong one.
// ---------------------------------------------------------------------------
int gemm_sm_count() {
    static const int sms = [] {
        int dev = 0, n = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) return 1;
        if (cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev) !=
                cudaSuccess || n <= 0)
            return 1;
        return n;
    }();
    return sms;
}

// Minimum K a split may own under the automatic rule: 16 kBK staging steps.
// Below that a split spends more on its 64x64 epilogue and its share of the
// reduction pass than its shorter K loop saves. Deliberately NOT applied to an
// explicitly forced split count -- see choose_splits.
constexpr int kMinKPerSplit = 512;

// Grid cap for the automatic rule: 8 blocks per SM. A cap on the GRID, not a
// claim about occupancy (registers hold this kernel to 5 resident blocks per
// SM, so 8 is ~1.6 waves). MEASURED (the sweep in
// research/perf/sweep_splitk_int4.cu): throughput is already flat from ~4
// blocks/SM, because that is where the Tensor pipe saturates at ~12.4 TFLOP/s,
// so a grid past 8 blocks/SM buys nothing and only pays more epilogues and a
// wider reduction. It is also what bounds the partials buffer:
// splits * T * M <= kMaxGridBlocksPerSm * sm_count * kBM * kBN, which is what
// sym_int4_gemm_splitk_workspace_floats() returns.
constexpr int kMaxGridBlocksPerSm = 8;

// Round a requested split count to one whose slices are whole kBK staging
// steps, and report the slice width. The round-up can make the requested count
// unreachable -- an empty split would cost the reduction a zero plane to read
// -- so the count is recomputed from the width rather than trusted.
int round_splits(int K, int splits, int* k_per_split_out) {
    const int kb_steps = (K + kBK - 1) / kBK;
    if (splits > kb_steps) splits = kb_steps;
    if (splits < 1) splits = 1;
    *k_per_split_out = ((kb_steps + splits - 1) / splits) * kBK;
    return (K + *k_per_split_out - 1) / *k_per_split_out;
}

// The split-K policy, stated ONCE here (extension pattern #2: the split factor
// comes from the resolved shape plus the device, never from a per-call-site
// knob). Minimize, over the candidate counts,
//
//     cost(s) = ceil(s * base_grid / sm_count) * k_per_split(s)
//               ^ blocks the most-loaded SM     ^ how long each block's K
//                 has to run through              loop is
//
//     base_grid = ceil(M/kBN) * ceil(T/kBM)      the grid without split-K
//
// -- i.e. balance how many blocks pile onto one SM against how much K each one
// owns. Ties go to the SMALLEST s, so a shape a split cannot improve keeps
// splits == 1 and stays BITWISE identical to the pre-split-K kernel.
//
// MEASURED, not guessed (RTX 5070: 48 SMs, 5 blocks/SM, so base_grid 240 is
// one wave; T = 64, mean of 30; raw sweep in research/perf/sweep_splitk_int4.cu
// and docs/PERF_QWEN35_HYBRID.md P7):
//
//   shape        base  s  grid   single-split -> split-K
//   12288x4096    192  1   192     518 us       unchanged, bitwise
//    8192x4096    128  3   384     396 us ->  346 us   1.14x
//    4096x4096     64  3   192     320 us ->  180 us   1.78x
//    4096x12288    64  3   192     959 us ->  517 us   1.86x
//    1024x4096      16  8   128     288 us ->  101 us   2.84x
//
// Every shape but the smallest lands at 12.3-12.5 TFLOP/s, which is the wall
// the 12288-wide ones were ALREADY against (Tensor pipe 74.5% busy) -- so this
// closes the parallelism gap and deliberately reaches no further. The two cases
// the model has to get right and does: s == 2 on base_grid 128 puts 256 blocks
// into a 240-slot wave and measures WORSE than no split at all (422 us vs 400),
// so throughput is NOT monotone in grid size; and s == 5 on base_grid 192
// measures 1.2% better than s == 1, inside this machine's run-to-run drift, so
// the tie-break keeps the bitwise path for mlp.gate_up -- 37.1% of prefill on
// its own, and the one shape split-K has nothing to offer.
int choose_splits(int M, int K, int T, const SymInt4SplitKWorkspace& ws,
                  int* k_per_split_out) {
    *k_per_split_out = K;
    const size_t plane = (size_t)T * M;             // floats one split needs
    if (!ws.partials || plane == 0 || K <= 0) return 1;

    // Hard limit, always applied: never write past the caller's buffer.
    const size_t fits = ws.capacity_floats / plane;
    if (fits < 2) return 1;
    int cap = (fits > (size_t)K) ? K : (int)fits;

    if (ws.force_splits > 0) {
        // Forced: only the hard limits apply (the buffer, and one staging step
        // per split). The grid cap and kMinKPerSplit are THROUGHPUT rules and
        // would silently defeat an explicit request -- the validation tests
        // force splits on small shapes on purpose.
        if (ws.force_splits < cap) cap = ws.force_splits;
        const int forced = round_splits(K, cap, k_per_split_out);
        if (forced < 2) *k_per_split_out = K;
        return forced;
    }

    const int sm_count = gemm_sm_count();
    const int base = ((M + kBN - 1) / kBN) * ((T + kBM - 1) / kBM);
    const int by_grid = (kMaxGridBlocksPerSm * sm_count) / (base > 0 ? base : 1);
    if (by_grid < cap) cap = by_grid;
    const int by_k = K / kMinKPerSplit;
    if (by_k < cap) cap = by_k;
    if (cap < 2) return 1;

    int best = 1;
    long long best_cost = -1;
    for (int s = 1; s <= cap; ++s) {
        int kps = K;
        const int actual  = round_splits(K, s, &kps);
        const int per_sm  = (actual * base + sm_count - 1) / sm_count;
        const long long c = (long long)per_sm * kps;
        if (best_cost < 0 || c < best_cost) {   // strict: a tie keeps the smaller s
            best_cost = c;
            best = actual;
            *k_per_split_out = kps;
        }
    }
    if (best < 2) *k_per_split_out = K;
    return best;
}

static void launch_gemm(const int32_t* d_packed, const __nv_bfloat16* d_scales,
                        const float* d_X, float* d_Y, int out_features, int in_features,
                        int group_size, int num_tokens, bool residual,
                        const SymInt4SplitKWorkspace& splitk, cudaStream_t stream) {
    if (out_features <= 0 || in_features <= 0 || num_tokens <= 0) return;
    const int gs = group_size > 0 ? group_size : in_features;

    int k_per_split = in_features;
    const int splits = choose_splits(out_features, in_features, num_tokens,
                                     splitk, &k_per_split);
    // splits == 1 passes partials = nullptr and k_per_split = K, which is the
    // pre-split-K launch verbatim (grid.z == 1, every slice offset zero).
    float* const partials = (splits > 1) ? splitk.partials : nullptr;
    const dim3 grid((unsigned)((out_features + kBN - 1) / kBN),
                    (unsigned)((num_tokens + kBM - 1) / kBM),
                    (unsigned)splits);
    if (residual)
        sym_int4_gemm_batched_kernel<true><<<grid, kGemmThreads, 0, stream>>>(
            d_packed, d_scales, d_X, d_Y, partials, out_features, in_features,
            num_tokens, gs, k_per_split);
    else
        sym_int4_gemm_batched_kernel<false><<<grid, kGemmThreads, 0, stream>>>(
            d_packed, d_scales, d_X, d_Y, partials, out_features, in_features,
            num_tokens, gs, k_per_split);
    if (splits == 1) return;

    // One elementwise pass over the planes. For down_proj (4 MB of partials at
    // T = 64) that is ~9 MB of traffic against the GEMM's 25 MB of weight, on a
    // kernel whose DRAM utilization is 4% -- the parallelism it buys is worth
    // far more than the pass costs.
    const size_t n = (size_t)num_tokens * out_features;
    const unsigned rblocks = (unsigned)((n + kReduceThreads - 1) / kReduceThreads);
    if (residual)
        sym_int4_splitk_reduce_kernel<true><<<rblocks, kReduceThreads, 0, stream>>>(
            splitk.partials, d_Y, n, splits);
    else
        sym_int4_splitk_reduce_kernel<false><<<rblocks, kReduceThreads, 0, stream>>>(
            splitk.partials, d_Y, n, splits);
}

}  // namespace

size_t sym_int4_gemm_splitk_workspace_floats() {
    // splits * base_grid <= kMaxGridBlocksPerSm * sm_count by construction of
    // the rule, and T * M <= base_grid * kBM * kBN by construction of the
    // tiling, so splits * T * M is bounded by their product -- independent of
    // M, K and T. This is also exactly enough that the buffer NEVER clamps the
    // rule below the grid cap: capacity/(T*M) >= cap_grid/base_grid.
    return (size_t)kMaxGridBlocksPerSm * (size_t)gemm_sm_count() * kBM * kBN;
}

void launch_batched_sym_int4_gemm(const int32_t* d_packed, const __nv_bfloat16* d_scales,
                                  const float* d_X, float* d_Y, int out_features,
                                  int in_features, int group_size, int num_tokens,
                                  const SymInt4SplitKWorkspace& splitk,
                                  cudaStream_t stream) {
    launch_gemm(d_packed, d_scales, d_X, d_Y, out_features, in_features, group_size,
                num_tokens, false, splitk, stream);
}

void launch_batched_sym_int4_gemm_residual(const int32_t* d_packed,
                                           const __nv_bfloat16* d_scales,
                                           const float* d_X, float* d_Y_accum,
                                           int out_features, int in_features,
                                           int group_size, int num_tokens,
                                           const SymInt4SplitKWorkspace& splitk,
                                           cudaStream_t stream) {
    launch_gemm(d_packed, d_scales, d_X, d_Y_accum, out_features, in_features, group_size,
                num_tokens, true, splitk, stream);
}

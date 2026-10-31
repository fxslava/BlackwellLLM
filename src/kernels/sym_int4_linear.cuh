#pragma once
#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_bf16.h>

// ============================================================================
// Symmetric INT4 (compressed-tensors "pack-quantized") GEMV — y = W·x
// ============================================================================
// Weight format (verified against the Qwen3.5 checkpoint headers):
//   weight_packed : int32 [out_features, in_features/8]
//                   8 signed int4 per int32, packed along the INPUT dim, with
//                   element t (t=0..7) of a word in bits [4t, 4t+4). The signed
//                   value q in [-8,7] is stored as the UNSIGNED nibble q+8, so it
//                   is recovered as (nibble - 8) -- the compressed-tensors offset
//                   convention, NOT two's-complement. There is no separate
//                   zero-point tensor (symmetric).
//   weight_scale  : bf16  [out_features, in_features/group_size]
//                   one scale per contiguous group of `group_size` input
//                   elements (group_size = 32 for this checkpoint).
//   dequant: W[o, in] = sign_extend(nibble) * scale[o, in / group_size]
//
// x is fp32 (the engine's activation buffers); y is fp32. The _residual variant
// accumulates into an existing fp32 buffer in place (for o_proj / down_proj).
//
// NOTE: the nibble order / sign convention above is the documented compressed-
// tensors pack_to_int32 layout; it is proven self-consistent (pack→unpack→GEMV)
// by test_sym_int4_gemv.cu, and is pinned against the real checkpoint only by the
// golden-dump integration test.

void launch_sym_int4_gemv(
    const int32_t* d_packed,
    const __nv_bfloat16* d_scales,
    const float* d_x,
    float* d_y,
    int out_features,
    int in_features,
    int group_size,
    cudaStream_t stream = 0);

// y_accum[o] += W·x   (in-place residual accumulation)
void launch_sym_int4_gemv_residual(
    const int32_t* d_packed,
    const __nv_bfloat16* d_scales,
    const float* d_x,
    float* d_y_accum,
    int out_features,
    int in_features,
    int group_size,
    cudaStream_t stream = 0);

// ============================================================================
// Batched symmetric-INT4 GEMM (Tensor Cores) — the num_tokens > 1 path.
// ============================================================================
// Computes, for a tile of `num_tokens` activation rows at once,
//
//     Y[t, :] = W @ X[t, :]        (t in [0, num_tokens))
//
// i.e. Y[T, M] = X[T, K] @ W^T, exactly the GEMV contract broadcast across T
// rows (same convention as batched_bf16_gemm.cuh / launch_batched_awq_gemm).
//
// WHY THIS EXISTS: the GEMV sweep re-reads every weight byte once per token, so
// a 64-token prefill tile reads the whole 3.9 GB weight set 64 times. This
// kernel dequantizes each weight tile ONCE into shared memory and contracts it
// against all 64 token rows, which is the difference between a bandwidth-bound
// and a Tensor-Core-bound prefill. See docs/PERF_QWEN35_HYBRID.md (candidate P4).
//
// Unlike AWQ, this format packs N-major (`weight_packed[M][K/8]`: one int32 is 8
// consecutive INPUTS of one output row), so the B tile is staged by walking each
// output row's words along K -- AWQ's K-major `[K][M/8]` mapping, where one word
// carries 8 OUTPUTS, has no analogue here. That is the only structural
// difference from awq_gemm_batched_kernel; the wmma half is the same.
//
// PRECISION: the contraction runs TF32 (m16n16k8) with FP32 accumulation, the
// same trade the bf16 and AWQ batched kernels already make -- activations keep
// ~10 mantissa bits into the multiply, the accumulator is FP32. Results are
// therefore NOT bit-identical to the FP32 GEMV; the validation bar is relative
// Frobenius error (kSymInt4BatchTol in tests/validation/test_sym_int4_gemv.cpp).
//
// LAYOUTS (row-major, device pointers) -- identical to the GEMV's:
//   d_packed : [M, K/8]            int32          8 signed nibbles per word
//   d_scales : [M, K/group_size]   __nv_bfloat16
//   d_X      : [T, K]              float
//   d_Y      : [T, M]              float
//
// No launch-time shape constraints: M, K and T are arbitrary (tail tiles are
// zero-padded in shared memory), and any group_size that divides in_features
// works -- a group spanning a partial word falls back to per-element scale
// indexing inside the same kernel.
// ============================================================================
// SPLIT-K: the prefill tile's parallelism problem, and the scratch it needs
// ============================================================================
// At the prefill tile T = 64 the grid is (out_features/64, 1), so the WHOLE
// GEMM's parallelism is out_features/64 blocks. On a 48-SM part offering 240
// block slots (128 threads/block, 5 blocks/SM) the 4096-wide projections fill
// 27% of them and never reach a second wave, and measured throughput there is
// a function of the grid size and NOTHING else -- 4096x4096 and 4096x12288
// differ 3x in total work and deliver the same GFLOP/s because both launch 64
// blocks. See docs/PERF_QWEN35_HYBRID.md candidate P7 for the profile.
//
// Split-K cuts the K loop into `splits` disjoint slices on grid.z, multiplying
// the grid by `splits`. The split count is chosen by the LAUNCHER from the
// shape and the device (one rule, in the .cu) -- never per call site, so a
// shape that already fills a wave keeps splits == 1.
//
// The caller owns the partials buffer because this layer allocates nothing.
// A default-constructed workspace is the single-split kernel, which is what
// every call site that passes nothing gets and is BIT-IDENTICAL to the
// pre-split-K path (same k0 sequence, same accumulate order).
//
// NOT BITWISE vs that path when splits > 1: slicing the K loop reassociates an
// fp32 sum. It IS deterministic and run-to-run reproducible -- the cross-split
// reduction is a second kernel that sums the planes in ascending split order,
// NEVER an atomicAdd, because this engine's parity gates compare logits.
//
// REUSE CONTRACT: one buffer serves every launch, so two split-K GEMMs must
// never be in flight at once over the same workspace. The single-threaded
// engine doctrine plus the default stream give that for free today.
struct SymInt4SplitKWorkspace {
    float* partials = nullptr;    // [splits, num_tokens, out_features] fp32
    size_t capacity_floats = 0;   // floats available at `partials`; the launcher
                                  // clamps `splits` to what actually fits
    int force_splits = 0;         // 0 = the launcher's rule (the production
                                  // path). > 0 = exactly this many splits,
                                  // bounded only by the buffer and by K: for
                                  // tests that must exercise a split the rule
                                  // would not pick on this device.
};

// Upper bound, in floats, on the partials buffer for ANY (M, K, T) on the
// CURRENT device -- so a caller sizes the scratch once at init instead of per
// shape. The rule caps splits * base_grid at its grid cap, hence
// splits * T * M <= cap * kBM * kBN, independent of M, K and T. 1,572,864
// floats (6 MB) on a 48-SM part. Never returns 0 on a usable device; if the
// device query fails it falls back to a one-SM bound, and a workspace too small
// for two planes simply keeps every shape on one split.
size_t sym_int4_gemm_splitk_workspace_floats();

void launch_batched_sym_int4_gemm(
    const int32_t* d_packed,
    const __nv_bfloat16* d_scales,
    const float* d_X,
    float* d_Y,
    int out_features,
    int in_features,
    int group_size,
    int num_tokens,
    const SymInt4SplitKWorkspace& splitk = {},
    cudaStream_t stream = 0);

// Residual-accumulating variant (the o_proj / down_proj path): d_Y_accum holds
// [T, M] and the kernel adds W @ X[t] on top of each row in place (+=).
void launch_batched_sym_int4_gemm_residual(
    const int32_t* d_packed,
    const __nv_bfloat16* d_scales,
    const float* d_X,
    float* d_Y_accum,
    int out_features,
    int in_features,
    int group_size,
    int num_tokens,
    const SymInt4SplitKWorkspace& splitk = {},
    cudaStream_t stream = 0);

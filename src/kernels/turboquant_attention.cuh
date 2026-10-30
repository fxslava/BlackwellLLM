#pragma once
// TurboQuant compressed KV store: the read side (decode attention over codes).
//
// Replaces launch_full_attention_decode (kernels/full_attention.cuh) for the
// compressed path. Same operator, same output, but it never materialises a
// dequantized K/V row: every code is expanded in registers, used once, and
// dropped. The whole step runs in the PROJECTED basis -- scores are exact there
// because P P^T = I (turboquant_project.cuh) -- and the single inverse rotation
// is folded into the reduce kernel's epilogue, so the caller gets the context
// back in the original basis with no extra launch.
//
// TWO PHASES, ALWAYS (this is not a split-K "fast path" beside a reference path):
//   Phase 1, grid [q_heads, S]: block (h, s) runs an online softmax over its own
//     token slice and writes the slice's partial context plus its LOCAL (m, l)
//     to a scratchpad. One token per WARP for the scores (at head_dim 256 and 4
//     bits a token's K row is 32 uint32 words -- exactly one coalesced word per
//     lane), then the whole block accumulates the tile's values with one output
//     coordinate per thread.
//   Phase 2, grid [q_heads]: rescales the S partials by the global log-sum-exp,
//     applies P^T, and writes O.
// S == 1 is the parity reference and costs one extra trivial launch; the epilogue
// lives in exactly one place either way. S > 1 exists because batch=1 decode
// otherwise leaves the device idle: at Qwen3.5's 16 query heads, phase 1 without
// a context split launches 16 blocks on a 48-SM part.
//
// Mixed exact/compressed tokens are handled INSIDE the token loop: every token
// is classified by blackwell::tq::window_slot(), which is warp-uniform (one
// token per warp), so the branch costs no divergence and the sink/recent window
// needs no separate pass.
//
// HARD LAUNCH CONTRACT (violations are NOT diagnosed at runtime):
//   * head_dim is a power of two, a multiple of 32, and head_dim * bits <= 1024
//     for BOTH codecs -- i.e. a row fits in at most 32 packed words, one per
//     lane. At 4 bits that caps head_dim at 256 (Qwen3.5's full-attention
//     geometry is exactly 256); at 2 bits, 512.
//   * blockDim.x == head_dim in both phases (one output channel per thread).
//   * q_heads % kv_heads == 0 (GQA groups), and d_Qp is ALREADY projected --
//     launch_tq_project(d_Q, d_Qp, 1, q_heads, head_dim, signs).
//   * the planes were written by launch_tq_kv_append with the SAME sign vector,
//     codecs, sink and recent.
//   * d_scratch holds at least blackwell::tq::decode_scratch_floats(q_heads,
//     head_dim, splits) floats. Pure scratch: written before it is read every
//     step, never read across steps, so it needs no initialization.
//   * splits is a REQUEST; the launcher clamps it and re-derives it from the
//     resulting slice width, so no launched slice is ever empty.
//
// The output is truncated to bf16, exactly as launch_full_attention_decode does,
// so the two paths stay comparable tensor-for-tensor against the bf16 PyTorch
// reference.

#include <cstdint>
#include <cuda_runtime.h>   // cudaStream_t

#include "turboquant_codec.cuh"

namespace blackwell {
namespace tq {

// Scratchpad floats for `max_splits` splits. ONE allocation, three regions back
// to back, the same shape as blackwell::attn::split_k_scratch_floats:
//   [0,           q*S*D)        partial accumulators, [q_head][split][channel]
//   [q*S*D,       q*S*D + q*S)  per-slice running max m
//   [q*S*D + q*S, q*S*D + 2q*S) per-slice running sum l
// The launcher derives the same layout from the split factor it actually picks,
// which is <= max_splits, so an allocation sized from this helper serves every
// step. 258 KiB at q=16, D=256, S=16.
inline size_t decode_scratch_floats(size_t q_heads, size_t head_dim, int max_splits) {
    const size_t slices = q_heads * static_cast<size_t>(max_splits);
    return slices * head_dim + 2 * slices;
}

} // namespace tq
} // namespace blackwell

// Single-token decode attention over the compressed planes. `pos` is the newest
// token; the context is [0, pos]. d_O is [q_heads][head_dim] in the ORIGINAL
// basis. d_exact_k / d_exact_v may be null only when sink == recent == 0.
void launch_tq_full_attention_decode(const float* d_Qp,
                                     const uint32_t* d_k_codes,
                                     const uint32_t* d_v_codes,
                                     const float* d_k_scale,
                                     const float* d_v_scale,
                                     const float* d_exact_k,
                                     const float* d_exact_v,
                                     float* d_O, float* d_scratch, int splits,
                                     int pos, int q_heads, int kv_heads,
                                     int head_dim, int max_seq_len,
                                     int sink, int recent,
                                     blackwell::tq::CodecDesc k_codec,
                                     blackwell::tq::CodecDesc v_codec,
                                     const uint32_t* d_sign_bits,
                                     cudaStream_t stream = 0);

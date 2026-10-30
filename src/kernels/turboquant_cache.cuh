#pragma once
// TurboQuant compressed KV store: the write side (FWHT -> RMS -> RTN -> scatter).
//
// Replaces launch_kv_append (kernels/full_attention.cuh) for the compressed
// path. One launch writes BOTH planes for `num_tokens` consecutive positions,
// and for each (token, KV head) row it does the whole pipeline in one block,
// with the projected row never leaving shared memory:
//
//   1. rotate:  y = FWHT(x (*) s) / sqrt(D)                     (turboquant_project.cuh)
//   2. scale:   sigma = rms(y), one fp32 per row                (the codebook's unit-moment assumption)
//   3. encode:  code_i = RTN(y_i / sigma) against the Lloyd-Max levels
//   4. scatter: pack codes into uint32 words and, when the token falls in the
//               exact window, also store y verbatim
//
// THE PLANES, per layer (mirroring the fp32 cache's [kv_heads][max_seq_len][dim]):
//   codes  : uint32[kv_heads][max_seq_len][code_words_per_row(dim, mode)]
//   scales : float [kv_heads][max_seq_len]
//   exact  : float [kv_heads][sink + recent][dim]   -- PROJECTED basis, optional
//
// Why the exact window is in the projected basis too: the decode kernel then
// computes every score and accumulates every value in ONE basis, and the single
// inverse rotation in its epilogue covers both paths. Storing it unrotated would
// buy nothing (the rotation is already computed here to encode) and would cost a
// second epilogue.
//
// K vs V: the planes carry independent codecs, because they are quantized for
// different purposes (see turboquant_codec.cuh). The shipping plan is 4 bits for
// K and 2 bits for V.
//
// HARD LAUNCH CONTRACT (violations are NOT diagnosed at runtime):
//   * head_dim is a power of two, <= 1024, and head_dim * bits >= 32 for both
//     codecs (one packed word is the smallest row);
//   * blockDim.x == head_dim, so head_dim must be a multiple of 32;
//   * d_K / d_V are [num_tokens][kv_heads][head_dim] fp32, K already RoPE'd --
//     the rotation does NOT commute with a later re-phasing, which is why
//     RoPE-aware KV eviction (kernels/kv_evict.cuh) cannot operate on codes;
//   * start_pos + num_tokens <= max_seq_len;
//   * d_exact_k / d_exact_v are either both null (no window) or both sized
//     exact_plane_floats(kv_heads, head_dim, sink, recent);
//   * the sign vector is the one every reader of these planes will use.

#include <cstdint>
#include <cuda_runtime.h>   // cudaStream_t

#include "turboquant_codec.cuh"

namespace blackwell {
namespace tq {

// --- plane sizing (the engine allocates from these, once, at construction) ---

inline size_t code_plane_words(int kv_heads, int max_seq_len, int dim, CodecMode mode) {
    return static_cast<size_t>(kv_heads) * static_cast<size_t>(max_seq_len)
           * code_words_per_row(dim, mode);
}

inline size_t scale_plane_floats(int kv_heads, int max_seq_len) {
    return static_cast<size_t>(kv_heads) * static_cast<size_t>(max_seq_len);
}

// Zero when the window is disabled, which is how the caller decides whether to
// allocate the plane at all.
inline size_t exact_plane_floats(int kv_heads, int dim, int sink, int recent) {
    return static_cast<size_t>(kv_heads) * static_cast<size_t>(sink + recent)
           * static_cast<size_t>(dim);
}

// Bytes one token costs across both planes for one layer, including the exact
// window's amortised share (0 when the window is off). The engine prints this
// next to the fp32 figure it replaces.
inline double bytes_per_token(int kv_heads, int dim, CodecMode k_mode, CodecMode v_mode) {
    const double codes = static_cast<double>(code_bytes_per_row(dim, k_mode)
                                             + code_bytes_per_row(dim, v_mode));
    return static_cast<double>(kv_heads) * (codes + 2.0 * sizeof(float));
}

} // namespace tq
} // namespace blackwell

// Project, encode and scatter `num_tokens` positions starting at `start_pos`.
// num_tokens == 1 is the decode path; the chunked prefill sweep passes the whole
// tile in one launch.
void launch_tq_kv_append(const float* d_K, const float* d_V,
                         uint32_t* d_k_codes, uint32_t* d_v_codes,
                         float* d_k_scale, float* d_v_scale,
                         float* d_exact_k, float* d_exact_v,
                         int start_pos, int num_tokens,
                         int kv_heads, int head_dim, int max_seq_len,
                         int sink, int recent,
                         blackwell::tq::CodecDesc k_codec,
                         blackwell::tq::CodecDesc v_codec,
                         const uint32_t* d_sign_bits,
                         cudaStream_t stream = 0);

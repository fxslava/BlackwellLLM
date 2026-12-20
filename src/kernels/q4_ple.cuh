#pragma once
#include "q4_status.cuh"
#include "q4_mix.cuh"

namespace blackwell::qwen4 {

// T contiguous tokens of 16 heads x 128 E4M3FN bytes each. All views
// disjoint. Check invalid after stream completion before using any output.
// A NaN in the input sets it to one, otherwise it is reset to zero.
[[nodiscard]] cudaError_t launch_ple_decode(MixView<const uint8_t> rows,
    MixView<float> embedding, float scale, MixView<int> invalid, cudaStream_t stream,
    bool native = false, StatusInit init = StatusInit::reset) noexcept;

// T=tokens, H=2048, D=4H. All views disjoint with exact element counts.
// Initialize history to zero, oldest row first. Keep pending next_history
// separate until the whole chunk commits. EOS affects only token hashing.
struct Ple {
    int tokens;
    float scale;
    MixView<const uint8_t> rows;                        // [T,H]
    MixView<const float> x, history;                     // [T,D], [9,D]
    MixView<const __nv_bfloat16> key_proj, value_proj;  // [D,H], [H,H]
    MixView<const __nv_bfloat16> norm_key, norm_query, norm_conv; // [D] each
    MixView<const __nv_bfloat16> conv;                  // [D,4], chronological
    MixView<float> embedding, key, value, query;        // [T,H], [T,D], [T,H], [T,D]
    MixView<float> gated, normalized, y, next_history;  // [T,D] x 3, [9,D]
    MixView<int> invalid;                              // [1] as in launch_ple_decode
};

// Inputs, outputs and scratch must stay live until stream completion.
// The key and query scratch retain their normalized values.
// Native stores BF16-rounded activations and history in the same float views.
[[nodiscard]] cudaError_t launch_ple(Ple op, cudaStream_t stream, bool native = false) noexcept;

} // namespace blackwell::qwen4

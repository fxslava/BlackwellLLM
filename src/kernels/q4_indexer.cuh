#pragma once
#include "q4_mix.cuh"

namespace blackwell::qwen4 {

// One unpadded FP32 text sequence, 4 <= C <= 4096. T new rows at start p.
// Exact element counts, natural alignment and mutually disjoint device views.
// Inputs and intermediate scores must be finite. All views live through caller
// stream completion. Success only indicates enqueue. On failure discard pending
// state and rebuild from the committed prefix before retrying.
struct Indexer {
    int start, tokens, capacity;
    MixView<const float> projected;             // [T,640] four Q heads then raw K
    MixView<const __nv_bfloat16> q_norm, k_norm; // [128] each, unit offset
    MixView<float> queries;                     // [T,4,128] rotated
    MixView<float> keys, tail;                  // [C/4,128] rotated, [3,128] raw
    MixView<float> scores;                      // [T,C/4] invisible groups = -inf
    MixView<int> ids;                           // [T,2051] padded with -1
};

// Before append, keys[0:p/4] and tail[0:p%4] are live. After append the
// same rule applies at p+T. Reset at p=0 ignores all old contents. Lower
// group index wins exact ties. The last three IDs hold the unpooled tail.
[[nodiscard]] cudaError_t launch_indexer(Indexer op, cudaStream_t stream, bool native = false) noexcept;

// Q4 full-attention head prep. In-place unit-offset normalization followed
// by partial RoPE, with BF16 round trips through float buffers.
[[nodiscard]] cudaError_t launch_native_qk(MixView<float> rows, MixView<const __nv_bfloat16> norm,
    int heads, int position, cudaStream_t stream) noexcept;

struct SelectedAttention {
    int start, tokens, capacity;
    MixView<const float> q, k, v; // [T,16,256], [C,2,256], [C,2,256]
    MixView<const int> ids;       // [T,2051] from launch_indexer
    MixView<float> output;        // [T,16,256] before sigmoid gate
};

// Q and K are already normalized and rotated. Append KV through p+T before
// launching. Set semantics, physical order, no reads of masked or future KV.
// Supplying a native gate selects BF16 score/probability/output boundaries
// and includes the final BF16 sigmoid multiply. Without it return FP32 pre-gate.
[[nodiscard]] cudaError_t launch_selected_attention(SelectedAttention op, cudaStream_t stream,
    MixView<const float> native_gate = {}) noexcept;

} // namespace blackwell::qwen4

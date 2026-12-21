#pragma once

#include <cuda_runtime.h>

namespace blackwell::moe {

inline constexpr int kMaxRouterExperts = 1024;

// Contiguous, non-overlapping device buffers. Rank FP32 logits [N,E] in
// descending order (lower expert ID wins ties), compute stable softmax over
// all E and renormalize the chosen K probabilities. Both outputs are [N,K].
// N >= 1, 1 <= K <= E <= kMaxRouterExperts. Invalid arguments fail before
// launch. Success reports enqueue only. Any non-finite logit invalidates its
// entire row (-1 IDs, zero scores). Reject those rows before expert dispatch.
[[nodiscard]] cudaError_t launch_router_topk(
    const float* logits, int* expert_ids, float* scores,
    int num_tokens, int num_experts, int top_k, cudaStream_t stream = nullptr) noexcept;

// Single-row decode only. mirror is a separate mapped, 64-byte pinned row.
// Wait for the stream's visibility event before any host access.
[[nodiscard]] cudaError_t launch_mapped_top8(const float* logits, int* ids,
    float* scores, int* mirror, cudaStream_t stream) noexcept;

} // namespace blackwell::moe

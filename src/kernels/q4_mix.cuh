#pragma once

#include <cstddef>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace blackwell::qwen4 {

// Synthetic primitives. Counts are elements of contiguous device buffers.
// Success means queued on the default stream. Keep all buffers live until
// completion. No checkpoint-specific offset, HC injection or collapse implied.
template<class T>
struct MixView {
    T* data;
    size_t count;
};

// FP32 [rows,width] with BF16 [width] weights. Only exact x == y is allowed
// in place. The residual-accumulating RMSNorm is a different operation.
[[nodiscard]] cudaError_t launch_norm(MixView<const float> x, MixView<float> y,
    MixView<const __nv_bfloat16> weights, int rows, int width, float eps,
    bool add_unit_offset) noexcept;

// Rotate the first rotary channels of [tokens,heads,width] in place.
[[nodiscard]] cudaError_t launch_partial_rope(MixView<float> x, int start_pos,
    int tokens, int heads, int width, int rotary, float theta) noexcept;

// y[t,d,h] = sum_s matrix[d,s] * x[t,s,h], four streams, disjoint buffers.
[[nodiscard]] cudaError_t launch_stream_mix(MixView<const float> x,
    MixView<const float> matrix, MixView<float> y, int tokens, int width) noexcept;

} // namespace blackwell::qwen4

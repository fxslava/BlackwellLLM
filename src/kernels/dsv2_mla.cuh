#pragma once

#include <cstddef>
#include <cuda_runtime.h>

namespace blackwell::dsv2 {

// Lite-only short-context path. Q is [rows,16,192], KV-B scratch is
// [pos+rows,16,256] with K then V in each head, and rotated K is
// [pos+rows,64]. The result is [rows,16,128], before the O projection.
// Buffers are disjoint. Rotary K requires 8-byte alignment, all others 16.
inline constexpr size_t kMlaContext = 128;
[[nodiscard]] cudaError_t mla_attention(const float* q, const float* expanded,
                                        const float* rotary, float* output,
                                        size_t pos, size_t rows, float scale) noexcept;

} // namespace blackwell::dsv2

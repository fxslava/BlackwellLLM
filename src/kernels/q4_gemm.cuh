#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

namespace blackwell::qwen4 {

// Synthetic only. No ModelOpt layout, activation quantizer or export semantics.
// All device views are contiguous, naturally aligned, disjoint and exact size.
template<class T>
struct GemmView {
    T* data;
    size_t bytes;
};

struct E2m1Gemm {
    int m, n, k;                           // positive, k divisible by 16
    float input_scale, global_scale;       // positive finite multipliers
    GemmView<const float> x;               // [m,k]
    GemmView<const uint8_t> weights;       // [n,k/2], even k in low nibble
    GemmView<const float> block_scales;    // [n,k/16], positive finite
    GemmView<float> y;                     // [m,n], FP32 dot products
    GemmView<int> invalid_scale;           // [1], overwritten on each launch
};

// Caller keeps views live and inputs immutable through stream completion.
// Success means enqueued. Check invalid_scale after completion BEFORE using Y.
// 1 = invalid block scale anywhere, Y unchanged. 0 = Y written.
[[nodiscard]] cudaError_t launch_e2m1_gemm(E2m1Gemm op, cudaStream_t stream) noexcept;

} // namespace blackwell::qwen4

#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace blackwell::qwen4 {

// Exact element counts of contiguous device buffers. Keep buffers live
// through stream completion. Primitives without a stream use the default.
template<class T>
struct MixView {
    T* data;
    size_t count;
};

template<class T>
bool valid(MixView<T> v, size_t required) {
    const auto p = reinterpret_cast<uintptr_t>(v.data);
    return p && p % alignof(T) == 0 && v.count == required &&
           required <= (UINTPTR_MAX - p) / sizeof(T);
}

template<class T, class U>
bool overlaps(MixView<T> a, MixView<U> b) {
    const auto p = reinterpret_cast<uintptr_t>(a.data);
    const auto q = reinterpret_cast<uintptr_t>(b.data);
    return p < q + b.count * sizeof(U) && q < p + a.count * sizeof(T);
}

// Use only after validating each extent. Empty optional views are {nullptr, 0}.
template<class T, class... Others>
bool disjoint(MixView<T> first, MixView<Others>... rest) {
    if constexpr (sizeof...(rest) == 0) return true;
    else return (!overlaps(first, rest) && ...) && disjoint(rest...);
}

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

// Trained four-stream hyper-connection. T=tokens, H=width, D=4H, R=rank.
// All views disjoint. Omit both inject and injection ({}) for final collapse.
// z, low and high are caller scratch. Keep x and injection until the join.
struct HcRead {
    int tokens, width, rank;
    MixView<const float> x;                            // [T,4,H]
    MixView<const __nv_bfloat16> norm, down, up, inject; // [D], [R,D], [D,R], [4,D]
    MixView<float> z, low, high;                       // [T,D], [T,R], [T,D]
    MixView<float> mixed, injection;                   // [T,H], [T,4]
};

// Native uses BF16-grid values in FP32 storage at each upstream BF16 boundary.
// Fuse the two input projections and activations on the native decode shape.
[[nodiscard]] cudaError_t launch_hc_read(HcRead op, cudaStream_t stream, bool native = false,
                                         bool fuse = false) noexcept;

// Disjoint FP32 [T,4,H] result = original x + [T,4] injection * [T,H] block.
[[nodiscard]] cudaError_t launch_hc_join(MixView<const float> x, MixView<const float> block,
    MixView<const float> injection, MixView<float> result, int tokens, int width,
    cudaStream_t stream, bool native = false) noexcept;

} // namespace blackwell::qwen4

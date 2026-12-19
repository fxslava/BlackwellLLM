#pragma once
#ifdef BLACKWELL_Q4_DRAFTS

#include <cstdint>
#include <span>

namespace blackwell::qwen4::cpu {

template<class A, class B>
bool overlaps(std::span<A> a, std::span<B> b) {
    if (a.empty() || b.empty()) return false;
    const auto p = reinterpret_cast<uintptr_t>(a.data());
    const auto q = reinterpret_cast<uintptr_t>(b.data());
    return p <= q ? q - p < a.size_bytes() : p - q < b.size_bytes();
}

enum class Isa { automatic, scalar, avx2, avx512, ordered, native };

// Capabilities here include OS state. Never execute a simulated selection.
Isa select_isa(Isa requested, bool avx2_fma_f16c, bool wide) noexcept;
Isa resolve(Isa requested = Isa::automatic) noexcept;

// N = y.size(), K = x.size(). x has already been quantized and restored.
// Isa::native expects x restored with local scales only and global equal to
// the product of the input and weight tensor scales. It returns BF16 in float.
// Packed, local scales, x and y must be disjoint. Discard y on any error.
void gemv(std::span<const uint8_t> packed, std::span<const uint8_t> scales,
          float global, std::span<const float> x, std::span<float> y,
          Isa isa = Isa::automatic, bool wide_accumulator = false);

} // namespace blackwell::qwen4::cpu
#endif

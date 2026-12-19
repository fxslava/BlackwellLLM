#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

namespace blackwell::qwen4 {

// All device views are contiguous, naturally aligned, disjoint and exact size.
template<class T>
struct GemmView {
    T* data;
    size_t bytes;
};

// ModelOpt FP32 dynamic blocks. One global input_scale per projection.
// Require normal block multipliers and finite reconstruction at every code
// (512*FLT_MIN <= input_scale, finite (input_scale*448)*6).
struct Nvfp4Activation {
    int m, k;                              // positive, k divisible by 16
    float input_scale;
    GemmView<const float> x;              // [m,k]
    GemmView<uint8_t> packed;             // [m,k/2], low nibble first
    GemmView<uint8_t> scales;             // [m,k/16], E4M3FN
    GemmView<float> restored;             // [m,k], local-only when native
    GemmView<int> invalid;                // [1], overwritten on each launch
    // Isolated diagnostic only. Optional E4M3FN bytes, zero retains the normal scale.
    GemmView<const uint8_t> replay{};
};

// Caller owns views through stream completion. Success means queued.
// Nonfinite X sets invalid=1. Discard all outputs unless invalid=0.
// Native restores codes with local scales only. Pass the original input_scale
// to the corresponding GEMM in this mode, otherwise pass 1.
[[nodiscard]] cudaError_t launch_nvfp4_activation(Nvfp4Activation op, cudaStream_t stream,
                                                  bool native = false) noexcept;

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
// fp64 widens only the dot accumulator for gate/up and the portable NumPy contract.
// Native uses local scales in the FP32 dot, applies both tensor scales once
// and rounds to BF16. It is mutually exclusive with the fp64 diagnostic.
[[nodiscard]] cudaError_t launch_e2m1_gemm(E2m1Gemm op, cudaStream_t stream, bool fp64 = false,
                                          bool native = false) noexcept;

} // namespace blackwell::qwen4

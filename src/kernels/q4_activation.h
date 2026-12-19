#pragma once
#include <bit>
#include <cmath>
#include <limits>
#ifdef __CUDACC__
#include <cuda_bf16.h>
#endif

namespace blackwell::qwen4::activation {
#ifdef __CUDACC__
#define Q4_INLINE __host__ __device__ inline
#else
#define Q4_INLINE inline
#endif

// The next 16-wide NVFP4 scale depends on the maximum product.
// Match the same FP32 rounding boundaries even under CUDA fast math.
Q4_INLINE float divide(float a, float b) {
#ifdef __CUDA_ARCH__
    return __fdiv_rn(a, b);
#else
    return a / b;
#endif
}

// NumPy FP32 rational approximation from npy_simd_data.h. See NUMPY-LICENSE.txt.
Q4_INLINE float exponential(float x) {
    if (x >= 88.72283935546875f) {
#ifdef __CUDA_ARCH__
        return __int_as_float(0x7f800000);
#else
        return std::numeric_limits<float>::infinity();
#endif
    }
    if (x <= -103.972084f) return 0;
    float n = rintf(x * 1.4426950408889634f);
    float t = fmaf(n, -0.693145752f, x);
    t = fmaf(n, -1.42860677e-6f, t);
    float p = fmaf(t, 0.000508276252759f, 0.00675789699053f);
    p = fmaf(t, p, 0.0511451208164f);
    p = fmaf(t, p, 0.247361543490f);
    p = fmaf(t, p, 0.725766461323f);
    p = fmaf(t, p, 1.f);
    float q = fmaf(t, 0.0215950937569f, -0.274233539041f);
    return ldexpf(divide(p, fmaf(t, q, 1.f)), int(n));
}

Q4_INLINE float swiglu(float gate, float up) {
    return divide(gate, 1.f + exponential(-gate)) * up;
}

// Keep the decoder's float views while rounding at BF16 storage boundaries.
Q4_INLINE float bf16(float x) {
#ifdef __CUDA_ARCH__
    return __bfloat162float(__float2bfloat16_rn(x));
#else
    const auto bits = std::bit_cast<unsigned>(x);
    if ((bits & 0x7f800000u) == 0x7f800000u) return x;
    return std::bit_cast<float>((bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u);
#endif
}

// Gate and up are already rounded by the projection. Upstream materializes
// SiLU before multiplication and the product before the down quantizer.
Q4_INLINE float native_swiglu(float gate, float up) {
    return bf16(bf16(divide(gate, 1.f + exponential(-gate))) * up);
}

#undef Q4_INLINE
} // namespace blackwell::qwen4::activation

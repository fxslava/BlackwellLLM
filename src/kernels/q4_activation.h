#pragma once
#include <cmath>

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
    if (x >= 88.72283935546875f) return INFINITY;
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

#undef Q4_INLINE
} // namespace blackwell::qwen4::activation

#pragma once
// TurboQuant incoherence rotation: the FWHT half of docs/TURBOQUANT_KV.md.
//
// The codec quantizes in a ROTATED basis under
//
//     P = diag(s) H_D / sqrt(D)
//
// with H_D the Sylvester Hadamard matrix and s a fixed +/-1 sign vector. P is
// exactly orthogonal (P P^T = I to machine precision), which is the property the
// whole operator rests on:
//
//   * <q P, k P> = q^T P P^T k = <q, k> -- the score computed in the projected
//     basis IS the true score. The rotation approximates NOTHING; it only
//     spreads each vector's energy so that every coordinate is near-Gaussian,
//     which is the density the Lloyd-Max codebook was designed for. All of the
//     operator's error is therefore quantization error, none of it sketching
//     error.
//   * O = O_proj P^T is an exact inverse, so the single epilogue rotation per
//     layer per step is lossless.
//
// It is NOT a GEMM. With H symmetric, both directions factor into a butterfly
// network (verified against the dense form in test_turboquant_projection.cpp):
//
//     project  (x -> x P)    = FWHT(x (*) s) / sqrt(D)      sign flip, then butterflies
//     unproject(y -> y P^T)  = FWHT(y) (*) s / sqrt(D)      butterflies, then sign flip
//
// so a 256x256 GEMM per head becomes 8 in-shared stages.
//
// The expansion m > 1 of the external reference (R = m*D, a bits-vs-accuracy
// dial) is deliberately NOT implemented: R == head_dim everywhere, and the
// config carries no knob for it rather than carrying one that lies.
//
// HARD LAUNCH CONTRACT (violations are NOT diagnosed at runtime):
//   * head_dim is a power of two and <= 1024 (blockDim.x == head_dim, one
//     thread per coordinate);
//   * d_sign_bits holds blackwell::tq::sign_mask_words(head_dim) uint32 words,
//     ONE bit per coordinate, and is the SAME vector that wrote every code
//     plane it will be read against (the sign vector is part of the cache
//     format -- see turboquant_codec.cuh);
//   * buffers are [num_tokens][num_heads][head_dim] fp32, and in/out may not
//     alias (the butterflies run in shared memory, so in-place would be safe,
//     but the launchers do not promise it).

#include <cstdint>
#include <cuda_runtime.h>   // cudaStream_t

// x -> x P, for every (token, head) row.
void launch_tq_project(const float* d_X, float* d_Xp,
                       int num_tokens, int num_heads, int head_dim,
                       const uint32_t* d_sign_bits, cudaStream_t stream = 0);

// y -> y P^T. The exact inverse of the above; used as the attention epilogue's
// standalone form (the fused decode kernel applies it in its own epilogue).
void launch_tq_unproject(const float* d_Yp, float* d_Y,
                         int num_tokens, int num_heads, int head_dim,
                         const uint32_t* d_sign_bits, cudaStream_t stream = 0);

#ifdef __CUDACC__
namespace blackwell {
namespace tq {

// In-place Fast Walsh-Hadamard transform of `dim` floats in shared memory,
// UNNORMALISED (entries of H are +/-1, exactly representable, so the transform
// itself introduces no rounding; the 1/sqrt(D) is applied once by the caller).
// blockDim.x == dim, one thread per coordinate, thread `tid` owns s[tid] on
// entry and on exit. Fully synchronising: the caller's writes to `s` must be
// complete before the call (this helper opens with a barrier) and the result is
// visible to the whole block when it returns.
__device__ __forceinline__ void fwht_shared(float* __restrict__ s, int dim, int tid) {
    for (int stride = 1; stride < dim; stride <<= 1) {
        __syncthreads();                 // previous stage's writes visible
        const float a = s[tid];
        const float b = s[tid ^ stride];
        __syncthreads();                 // all reads done before any write
        s[tid] = (tid & stride) ? (b - a) : (a + b);
    }
    __syncthreads();
}

} // namespace tq
} // namespace blackwell
#endif // __CUDACC__

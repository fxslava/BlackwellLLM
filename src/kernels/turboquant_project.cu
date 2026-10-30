#include "turboquant_project.cuh"
#include "turboquant_codec.cuh"

#include <cmath>

using blackwell::tq::fwht_shared;
using blackwell::tq::tq_sign_of;

namespace {

// grid (num_heads, num_tokens), block head_dim. `flip_first` selects the
// direction: project flips signs before the butterflies, unproject after. The
// two differ by nothing else, so they share one kernel body and the flag is a
// compile-time template parameter -- no branch survives in the generated code.
template <bool kFlipFirst>
__global__ void tq_rotate_kernel(const float* __restrict__ X, float* __restrict__ Xp,
                                 int num_heads, int head_dim,
                                 const uint32_t* __restrict__ signs, float norm) {
    extern __shared__ float s_x[];
    const int tid = threadIdx.x;
    const size_t row = (static_cast<size_t>(blockIdx.y) * num_heads + blockIdx.x)
                       * static_cast<size_t>(head_dim);

    const float sign = tq_sign_of(signs, tid);
    s_x[tid] = kFlipFirst ? X[row + tid] * sign : X[row + tid];
    fwht_shared(s_x, head_dim, tid);
    Xp[row + tid] = kFlipFirst ? s_x[tid] * norm : s_x[tid] * sign * norm;
}

inline void launch_rotate(const float* d_X, float* d_Xp, int num_tokens, int num_heads,
                          int head_dim, const uint32_t* d_signs, bool flip_first,
                          cudaStream_t stream) {
    const dim3 grid(static_cast<unsigned>(num_heads), static_cast<unsigned>(num_tokens));
    const size_t shmem = static_cast<size_t>(head_dim) * sizeof(float);
    const float norm = 1.0f / std::sqrt(static_cast<float>(head_dim));
    if (flip_first)
        tq_rotate_kernel<true><<<grid, head_dim, shmem, stream>>>(
            d_X, d_Xp, num_heads, head_dim, d_signs, norm);
    else
        tq_rotate_kernel<false><<<grid, head_dim, shmem, stream>>>(
            d_X, d_Xp, num_heads, head_dim, d_signs, norm);
}

} // namespace

void launch_tq_project(const float* d_X, float* d_Xp,
                       int num_tokens, int num_heads, int head_dim,
                       const uint32_t* d_sign_bits, cudaStream_t stream) {
    launch_rotate(d_X, d_Xp, num_tokens, num_heads, head_dim, d_sign_bits,
                  /*flip_first=*/true, stream);
}

void launch_tq_unproject(const float* d_Yp, float* d_Y,
                         int num_tokens, int num_heads, int head_dim,
                         const uint32_t* d_sign_bits, cudaStream_t stream) {
    launch_rotate(d_Yp, d_Y, num_tokens, num_heads, head_dim, d_sign_bits,
                  /*flip_first=*/false, stream);
}

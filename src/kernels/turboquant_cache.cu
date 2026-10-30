#include "turboquant_cache.cuh"
#include "turboquant_project.cuh"   // fwht_shared

#include <cmath>

using blackwell::tq::CodecDesc;
using blackwell::tq::fwht_shared;
using blackwell::tq::tq_encode;
using blackwell::tq::tq_pack_word;
using blackwell::tq::tq_sign_of;

namespace {

// Block-wide sum. The tail is a serial walk over the per-warp partials rather
// than a second shuffle round: nwarp <= 32, every thread needs the SAME total
// (the RMS must be bit-identical across the block or the codes disagree with
// the stored scale), and this way the broadcast is free.
__device__ __forceinline__ float block_reduce_sum(float v, float* __restrict__ s_red,
                                                  int nwarp) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    if ((threadIdx.x & 31) == 0) s_red[threadIdx.x >> 5] = v;
    __syncthreads();
    float total = 0.0f;
    for (int w = 0; w < nwarp; ++w) total += s_red[w];
    return total;
}

// grid (kv_heads, 2, num_tokens) -- blockIdx.y picks the plane, so K and V are
// one launch; block head_dim, one thread per coordinate from end to end.
__global__ void tq_kv_append_kernel(const float* __restrict__ K,
                                    const float* __restrict__ V,
                                    uint32_t* __restrict__ k_codes,
                                    uint32_t* __restrict__ v_codes,
                                    float* __restrict__ k_scale,
                                    float* __restrict__ v_scale,
                                    float* __restrict__ exact_k,
                                    float* __restrict__ exact_v,
                                    int start_pos, int kv_heads, int head_dim,
                                    int max_seq_len, int sink, int recent,
                                    CodecDesc kc, CodecDesc vc,
                                    const uint32_t* __restrict__ signs, float norm) {
    const int h     = static_cast<int>(blockIdx.x);
    const int plane = static_cast<int>(blockIdx.y);   // 0 == K, 1 == V
    const int tok   = static_cast<int>(blockIdx.z);
    const int tid   = static_cast<int>(threadIdx.x);
    const int t     = start_pos + tok;

    // References, not copies: the descriptors are launch parameters, so they
    // live in constant parameter space and a copy would risk a local-memory
    // spill of ~100 bytes per thread.
    const CodecDesc& c  = plane ? vc : kc;
    const float* src    = plane ? V : K;
    uint32_t* codes     = plane ? v_codes : k_codes;
    float* scales       = plane ? v_scale : k_scale;
    float* exact        = plane ? exact_v : exact_k;

    extern __shared__ float smem[];
    float* s_x      = smem;                                           // head_dim
    float* s_red    = s_x + head_dim;                                 // 32 (nwarp used)
    uint8_t* s_code = reinterpret_cast<uint8_t*>(s_red + 32);         // head_dim bytes

    // 1. sign flip + butterflies, entirely in shared.
    const size_t in_row = (static_cast<size_t>(tok) * kv_heads + h) * head_dim;
    s_x[tid] = src[in_row + tid] * tq_sign_of(signs, tid);
    fwht_shared(s_x, head_dim, tid);
    const float y = s_x[tid] * norm;         // the projected coordinate

    // 2. the row's RMS -- the codebook is designed for a unit second moment.
    const float sumsq = block_reduce_sum(y * y, s_red, head_dim >> 5);
    const float sigma = fmaxf(sqrtf(sumsq / static_cast<float>(head_dim)), 1e-8f);

    // 3. round to nearest level. Note the scale is stored in fp32 and used in
    //    fp32 here, so encoder and decoder agree exactly at the cell
    //    boundaries -- the reason this needs no fp16 rounding dance.
    s_code[tid] = static_cast<uint8_t>(tq_encode(y / sigma, c));

    // 4. the exact window keeps the projected row verbatim. The ring slot does
    //    not depend on the reader's `pos`, so a writer can fill it blind -- EXCEPT
    //    that a chunk wider than `recent` would have two of its own tokens
    //    aliasing one slot, and the winner between concurrent blocks is
    //    undefined. Only the chunk's last `recent` tokens write the ring, which
    //    is exactly the set still inside the window once the chunk is resident,
    //    and they occupy distinct slots. The sink region never aliases.
    if (exact) {
        const int window = sink + recent;
        const int last = start_pos + static_cast<int>(gridDim.z) - 1;
        if (t < sink)
            exact[(static_cast<size_t>(h) * window + t) * head_dim + tid] = y;
        if (recent > 0 && t > last - recent)
            exact[(static_cast<size_t>(h) * window + sink + (t % recent)) * head_dim + tid] = y;
    }

    __syncthreads();                         // every code written before packing

    // 5. pack: one thread assembles one uint32 word of this row.
    const int wpr = (head_dim * c.bits) >> 5;
    if (tid < wpr)
        codes[(static_cast<size_t>(h) * max_seq_len + t) * wpr + tid] =
            tq_pack_word(&s_code[tid * c.codes_per_word], c);
    if (tid == 0)
        scales[static_cast<size_t>(h) * max_seq_len + t] = sigma;
}

} // namespace

void launch_tq_kv_append(const float* d_K, const float* d_V,
                         uint32_t* d_k_codes, uint32_t* d_v_codes,
                         float* d_k_scale, float* d_v_scale,
                         float* d_exact_k, float* d_exact_v,
                         int start_pos, int num_tokens,
                         int kv_heads, int head_dim, int max_seq_len,
                         int sink, int recent,
                         blackwell::tq::CodecDesc k_codec,
                         blackwell::tq::CodecDesc v_codec,
                         const uint32_t* d_sign_bits,
                         cudaStream_t stream) {
    const dim3 grid(static_cast<unsigned>(kv_heads), 2u, static_cast<unsigned>(num_tokens));
    const size_t shmem = (static_cast<size_t>(head_dim) + 32) * sizeof(float)
                         + static_cast<size_t>(head_dim);
    const float norm = 1.0f / std::sqrt(static_cast<float>(head_dim));
    tq_kv_append_kernel<<<grid, head_dim, shmem, stream>>>(
        d_K, d_V, d_k_codes, d_v_codes, d_k_scale, d_v_scale, d_exact_k, d_exact_v,
        start_pos, kv_heads, head_dim, max_seq_len, sink, recent,
        k_codec, v_codec, d_sign_bits, norm);
}

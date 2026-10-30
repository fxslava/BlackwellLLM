#include "turboquant_attention.cuh"
#include "turboquant_project.cuh"   // fwht_shared
#include "attention.cuh"            // blackwell::attn::kSplitKMaxSplits / select_split_k

#include <algorithm>
#include <cmath>
#include <cuda_bf16.h>
#include <math_constants.h>

using blackwell::tq::CodecDesc;
using blackwell::tq::fwht_shared;
using blackwell::tq::tq_sign_of;
using blackwell::tq::window_slot;

namespace {

// bf16 truncation for parity with the PyTorch bf16 reference (mirrors
// full_attention.cu, whose output this one replaces).
__device__ __forceinline__ float tq_cast_bf16(float v) {
    return __bfloat162float(__float2bfloat16(v));
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return v;   // valid in lane 0
}

// ---------------------------------------------------------------------------
// Phase 1: one block per (query head, context slice).
//
// KB / VB are the code widths as template parameters, not runtime fields: the
// per-lane code count 32/KB has to be a compile-time bound or the q register
// chunk below lands in local memory, which costs more than the four
// instantiations the launcher dispatches over.
// ---------------------------------------------------------------------------
template <int KB, int VB>
__global__ void tq_decode_partial_kernel(const float* __restrict__ Qp,
                                         const uint32_t* __restrict__ k_codes,
                                         const uint32_t* __restrict__ v_codes,
                                         const float* __restrict__ k_scale,
                                         const float* __restrict__ v_scale,
                                         const float* __restrict__ exact_k,
                                         const float* __restrict__ exact_v,
                                         float* __restrict__ part_acc,
                                         float* __restrict__ part_m,
                                         float* __restrict__ part_l,
                                         int pos, int kv_heads, int head_dim,
                                         int max_seq_len, int sink, int recent,
                                         int splits, float exact_scale, float code_scale,
                                         CodecDesc kc, CodecDesc vc) {
    constexpr int kCpwK = 32 / KB;              // codes per packed word, K plane
    constexpr int kCpwV = 32 / VB;
    constexpr uint32_t kMaskK = (1u << KB) - 1u;
    constexpr uint32_t kMaskV = (1u << VB) - 1u;

    const int qh  = static_cast<int>(blockIdx.x);
    const int sp  = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int nwarp = static_cast<int>(blockDim.x) >> 5;
    const int lane  = tid & 31;
    const int warp  = tid >> 5;
    const int kvh   = qh / (static_cast<int>(gridDim.x) / kv_heads);

    const int n_ctx   = pos + 1;
    const int slice   = (n_ctx + splits - 1) / splits;
    const int t_begin = sp * slice;
    const int t_end   = min(n_ctx, t_begin + slice);

    extern __shared__ float smem[];
    float* s_q     = smem;                  // head_dim
    float* s_score = s_q + head_dim;        // one per warp (<= 32)

    s_q[tid] = Qp[static_cast<size_t>(qh) * head_dim + tid];
    __syncthreads();

    const int wpr_k = (head_dim * KB) >> 5;
    const int wpr_v = (head_dim * VB) >> 5;
    const size_t window = static_cast<size_t>(sink + recent);

    // Query chunk for the CODE path: lane `l` owns the coordinates packed in
    // word `l`, so it holds exactly those q values. Lanes past wpr_k get zeros,
    // which is also what makes their (never-stored) code 0 harmless -- lut[0]
    // is not zero, but it is multiplied by a zero query.
    float qreg[kCpwK];
    #pragma unroll
    for (int j = 0; j < kCpwK; ++j) {
        const int c = lane * kCpwK + j;
        qreg[j] = (c < head_dim) ? s_q[c] : 0.0f;
    }

    float m = -CUDART_INF_F;   // running max
    float lsum = 0.0f;         // running denominator
    float acc = 0.0f;          // this thread's output channel

    for (int base = t_begin; base < t_end; base += nwarp) {
        // --- scores: one token per warp, so every branch below is warp-uniform ---
        const int t = base + warp;
        if (t < t_end) {
            const int slot = window_slot(t, pos, sink, recent);
            float s = 0.0f;
            if (slot >= 0) {
                // Exact (unquantized) token. Strided over lanes and read from
                // shared, which keeps BOTH the global row and the q access
                // conflict-free; the dot product does not care about order.
                const float* row = exact_k + (static_cast<size_t>(kvh) * window + slot)
                                             * head_dim;
                for (int c = lane; c < head_dim; c += 32) s += s_q[c] * row[c];
                s = warp_reduce_sum(s) * exact_scale;
            } else {
                const uint32_t w = (lane < wpr_k)
                    ? k_codes[(static_cast<size_t>(kvh) * max_seq_len + t) * wpr_k + lane]
                    : 0u;
                #pragma unroll
                for (int j = 0; j < kCpwK; ++j)
                    s += qreg[j] * kc.lut[(w >> (j * KB)) & kMaskK];
                // code_scale carries the key debias gain (see turboquant_codec.cuh).
                s = warp_reduce_sum(s)
                    * k_scale[static_cast<size_t>(kvh) * max_seq_len + t] * code_scale;
            }
            if (lane == 0) s_score[warp] = s;
        }
        __syncthreads();

        // --- accumulate the tile: one output channel per thread ---
        const int n_tile = min(nwarp, t_end - base);
        for (int i = 0; i < n_tile; ++i) {
            const int ti = base + i;
            const float s = s_score[i];
            const float m_new = fmaxf(m, s);
            const float corr  = expf(m - m_new);   // 0 on the first token (m == -inf)
            const float p     = expf(s - m_new);

            const int slot = window_slot(ti, pos, sink, recent);
            float v;
            if (slot >= 0) {
                v = exact_v[(static_cast<size_t>(kvh) * window + slot) * head_dim + tid];
            } else {
                const uint32_t w =
                    v_codes[(static_cast<size_t>(kvh) * max_seq_len + ti) * wpr_v
                            + tid / kCpwV];
                v = vc.lut[(w >> ((tid % kCpwV) * VB)) & kMaskV]
                    * v_scale[static_cast<size_t>(kvh) * max_seq_len + ti];
            }

            lsum = lsum * corr + p;
            acc  = acc * corr + p * v;
            m    = m_new;
        }
        __syncthreads();   // s_score is rewritten by the next tile
    }

    const size_t sl = static_cast<size_t>(qh) * splits + sp;
    part_acc[sl * head_dim + tid] = acc;
    if (tid == 0) {
        part_m[sl] = m;
        part_l[sl] = lsum;
    }
}

// ---------------------------------------------------------------------------
// Phase 2: rescale the slices by the global log-sum-exp, then apply P^T.
// An empty or all-masked slice carries m == -inf and l == 0, so its correction
// factor is exactly 0 and it drops out without a special case.
// ---------------------------------------------------------------------------
__global__ void tq_decode_reduce_kernel(const float* __restrict__ part_acc,
                                        const float* __restrict__ part_m,
                                        const float* __restrict__ part_l,
                                        float* __restrict__ O, int splits, int head_dim,
                                        const uint32_t* __restrict__ signs, float norm) {
    const int qh  = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const size_t base = static_cast<size_t>(qh) * splits;

    float m = -CUDART_INF_F;
    for (int s = 0; s < splits; ++s) m = fmaxf(m, part_m[base + s]);

    float l_tot = 0.0f, acc = 0.0f;
    for (int s = 0; s < splits; ++s) {
        const float corr = expf(part_m[base + s] - m);
        l_tot += part_l[base + s] * corr;
        acc   += part_acc[(base + s) * head_dim + tid] * corr;
    }

    extern __shared__ float s_o[];
    s_o[tid] = acc / l_tot;                 // context, still in the projected basis
    fwht_shared(s_o, head_dim, tid);        // the one inverse rotation per layer per step
    O[static_cast<size_t>(qh) * head_dim + tid] =
        tq_cast_bf16(s_o[tid] * tq_sign_of(signs, tid) * norm);
}

template <int KB, int VB>
void launch_partial(const float* d_Qp, const uint32_t* d_k_codes, const uint32_t* d_v_codes,
                    const float* d_k_scale, const float* d_v_scale,
                    const float* d_exact_k, const float* d_exact_v,
                    float* part_acc, float* part_m, float* part_l,
                    int pos, int q_heads, int kv_heads, int head_dim, int max_seq_len,
                    int sink, int recent, int splits, float exact_scale, float code_scale,
                    CodecDesc kc, CodecDesc vc, cudaStream_t stream) {
    const dim3 grid(static_cast<unsigned>(q_heads), static_cast<unsigned>(splits));
    const size_t shmem = (static_cast<size_t>(head_dim) + 32) * sizeof(float);
    tq_decode_partial_kernel<KB, VB><<<grid, head_dim, shmem, stream>>>(
        d_Qp, d_k_codes, d_v_codes, d_k_scale, d_v_scale, d_exact_k, d_exact_v,
        part_acc, part_m, part_l, pos, kv_heads, head_dim, max_seq_len, sink, recent,
        splits, exact_scale, code_scale, kc, vc);
}

} // namespace

void launch_tq_full_attention_decode(const float* d_Qp,
                                     const uint32_t* d_k_codes,
                                     const uint32_t* d_v_codes,
                                     const float* d_k_scale,
                                     const float* d_v_scale,
                                     const float* d_exact_k,
                                     const float* d_exact_v,
                                     float* d_O, float* d_scratch, int splits,
                                     int pos, int q_heads, int kv_heads,
                                     int head_dim, int max_seq_len,
                                     int sink, int recent,
                                     blackwell::tq::CodecDesc k_codec,
                                     blackwell::tq::CodecDesc v_codec,
                                     const uint32_t* d_sign_bits,
                                     cudaStream_t stream) {
    const int n_ctx = pos + 1;

    // Clamp the request, then re-derive the split count from the slice width it
    // implies, so the grid never carries an empty slice.
    int s = std::min(std::max(splits, 1),
                     std::min(blackwell::attn::kSplitKMaxSplits, n_ctx));
    const int slice = (n_ctx + s - 1) / s;
    s = (n_ctx + slice - 1) / slice;

    float* part_acc = d_scratch;
    float* part_m   = d_scratch + static_cast<size_t>(q_heads) * s * head_dim;
    float* part_l   = part_m + static_cast<size_t>(q_heads) * s;

    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const float exact_scale = inv_sqrt_d;
    // The ONE place the key debias gain enters: folded into the softmax scale of
    // the compressed tokens, never into the stored scale.
    const float code_scale = inv_sqrt_d * k_codec.key_gain;

    const int kb = k_codec.bits, vb = v_codec.bits;
    if (kb == 4 && vb == 2)
        launch_partial<4, 2>(d_Qp, d_k_codes, d_v_codes, d_k_scale, d_v_scale,
                             d_exact_k, d_exact_v, part_acc, part_m, part_l, pos,
                             q_heads, kv_heads, head_dim, max_seq_len, sink, recent,
                             s, exact_scale, code_scale, k_codec, v_codec, stream);
    else if (kb == 4 && vb == 4)
        launch_partial<4, 4>(d_Qp, d_k_codes, d_v_codes, d_k_scale, d_v_scale,
                             d_exact_k, d_exact_v, part_acc, part_m, part_l, pos,
                             q_heads, kv_heads, head_dim, max_seq_len, sink, recent,
                             s, exact_scale, code_scale, k_codec, v_codec, stream);
    else if (kb == 2 && vb == 2)
        launch_partial<2, 2>(d_Qp, d_k_codes, d_v_codes, d_k_scale, d_v_scale,
                             d_exact_k, d_exact_v, part_acc, part_m, part_l, pos,
                             q_heads, kv_heads, head_dim, max_seq_len, sink, recent,
                             s, exact_scale, code_scale, k_codec, v_codec, stream);
    else
        launch_partial<2, 4>(d_Qp, d_k_codes, d_v_codes, d_k_scale, d_v_scale,
                             d_exact_k, d_exact_v, part_acc, part_m, part_l, pos,
                             q_heads, kv_heads, head_dim, max_seq_len, sink, recent,
                             s, exact_scale, code_scale, k_codec, v_codec, stream);

    const size_t shmem = static_cast<size_t>(head_dim) * sizeof(float);
    tq_decode_reduce_kernel<<<q_heads, head_dim, shmem, stream>>>(
        part_acc, part_m, part_l, d_O, s, head_dim, d_sign_bits,
        1.0f / std::sqrt(static_cast<float>(head_dim)));
}

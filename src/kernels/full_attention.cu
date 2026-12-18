#include "full_attention.cuh"
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cuda_bf16.h>

// ============================================================================
// Qwen3.5 hybrid full-attention kernels. See full_attention.cuh for the contract.
// ============================================================================

// bf16 truncation for parity with the PyTorch bf16 reference (mirrors attention.cu).
__inline__ __device__ float fa_cast_bf16(float v) {
    return __bfloat162float(__float2bfloat16(v));
}

__inline__ __device__ float fa_warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_xor_sync(0xFFFFFFFF, v, off);
    return v;
}

// Block-wide sum broadcast to every thread. blockDim.x is a multiple of 32 and
// <= 256 (8 warps). s_warp must hold blockDim.x/32 floats.
__inline__ __device__ float fa_block_reduce_sum(float v, float* s_warp, int nwarp) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    v = fa_warp_reduce_sum(v);
    if (lane == 0) s_warp[wid] = v;
    __syncthreads();

    float w = (threadIdx.x < nwarp) ? s_warp[lane] : 0.0f;
    if (wid == 0) w = fa_warp_reduce_sum(w);

    __shared__ float s_final;
    if (threadIdx.x == 0) s_final = w;
    __syncthreads();
    return s_final;
}

// ---------------------------------------------------------------------------
// q_proj de-interleave: [num_heads, 2*head_dim] -> Q + gate (per head)
// ---------------------------------------------------------------------------
// grid.x == num_heads, grid.y == num_tokens (1 on the decode path, where every
// token offset below is 0). The de-interleave depends on neither position nor
// any other token, so the batched launch is bitwise the per-token sweep.
__global__ void qg_split_kernel(const float* __restrict__ QG,
                                float* __restrict__ Q,
                                float* __restrict__ gate,
                                int head_dim) {
    const int h = blockIdx.x;
    const int d = threadIdx.x;             // blockDim.x == head_dim
    const size_t tok = blockIdx.y;
    QG   += tok * (size_t)gridDim.x * 2 * head_dim;   // gridDim.x IS num_heads
    Q    += tok * (size_t)gridDim.x * head_dim;
    gate += tok * (size_t)gridDim.x * head_dim;
    const int src = h * 2 * head_dim + d;
    const int dst = h * head_dim + d;
    Q[dst]    = QG[src];
    gate[dst] = QG[src + head_dim];
}

void launch_qg_split(const float* d_QG, float* d_Q, float* d_gate,
                     int num_heads, int head_dim) {
    qg_split_kernel<<<num_heads, head_dim>>>(d_QG, d_Q, d_gate, head_dim);
}

void launch_qg_split_batched(const float* d_QG, float* d_Q, float* d_gate,
                             int num_heads, int head_dim, int num_tokens,
                             cudaStream_t stream) {
    if (num_heads <= 0 || num_tokens <= 0) return;
    const dim3 grid(static_cast<unsigned>(num_heads), static_cast<unsigned>(num_tokens));
    qg_split_kernel<<<grid, head_dim, 0, stream>>>(d_QG, d_Q, d_gate, head_dim);
}

// ---------------------------------------------------------------------------
// Partial rotate_half RoPE, in place over the first rotary_dim channels.
// ---------------------------------------------------------------------------
// grid.x == num_heads, grid.y == num_tokens: row (t, head) is rotated for logical
// position pos + t (grid.y == 1 leaves pos and the offset exactly as the decode
// path passes them). A row's rotation reads and writes only itself, so batching
// is bitwise -- every lane computes the same angle from the same ladder.
__global__ void rope_partial_kernel(float* __restrict__ X, int pos,
                                    int head_dim, int rotary_dim, float rope_theta,
                                    RopeScaling scaling) {
    const int head = blockIdx.x;
    const int k = threadIdx.x;             // 0 .. rotary_dim/2 - 1
    const int half = rotary_dim / 2;
    if (k >= half) return;

    const int token = blockIdx.y;          // gridDim.x IS num_heads
    X  += (size_t)token * gridDim.x * head_dim;
    pos += token;

    float* cur = X + head * head_dim;

    // inv_freq[k] = theta^-(2k/rotary_dim); HF builds cos/sin from this base.
    float freq = __fdividef(1.0f,
        powf(rope_theta, __fdividef((float)(2 * k), (float)rotary_dim)));
    freq = apply_rope_scaling(freq, scaling);
    const float angle = pos * freq;
    float s, c;
    sincosf(angle, &s, &c);

    const float x0 = cur[k];
    const float x1 = cur[k + half];
    cur[k]        = x0 * c - x1 * s;
    cur[k + half] = x0 * s + x1 * c;
}

void launch_rope_partial_inplace(float* d_X, int pos, int num_heads,
                                 int head_dim, int rotary_dim, float rope_theta,
                                 RopeScaling scaling) {
    rope_partial_kernel<<<num_heads, rotary_dim / 2>>>(d_X, pos, head_dim, rotary_dim, rope_theta, scaling);
}

void launch_rope_partial_inplace_batched(float* d_X, int start_pos, int num_tokens,
                                         int num_heads, int head_dim, int rotary_dim,
                                         float rope_theta, RopeScaling scaling,
                                         cudaStream_t stream) {
    if (num_tokens <= 0 || num_heads <= 0 || rotary_dim < 2) return;
    const dim3 grid(static_cast<unsigned>(num_heads), static_cast<unsigned>(num_tokens));
    rope_partial_kernel<<<grid, rotary_dim / 2, 0, stream>>>(
        d_X, start_pos, head_dim, rotary_dim, rope_theta, scaling);
}

// ---------------------------------------------------------------------------
// Partial INTERLEAVED RoPE (GLM-4). Deliberately written next to the half-split
// kernel above: the two differ in exactly one place -- which two channels a
// thread loads -- and that is the whole GLM-4 delta. The frequency ladder,
// the scaling hook and the rotation itself are character-for-character the same.
// ---------------------------------------------------------------------------
__device__ __forceinline__ void rope_interleaved_pair(float* __restrict__ row,
                                                      int j, float angle) {
    float s, c;
    sincosf(angle, &s, &c);
    // The adjacent couple. Half-split reads (j, j + rotary_dim/2) instead.
    const float x0 = row[2 * j];
    const float x1 = row[2 * j + 1];
    row[2 * j]     = x0 * c - x1 * s;
    row[2 * j + 1] = x0 * s + x1 * c;
}

// inv_freq[j] = rope_theta^-(2j/rotary_dim): the ladder is indexed by the PAIR,
// and the pair count is rotary_dim/2 under either pairing, so this expression is
// shared with rope_partial_kernel verbatim.
__device__ __forceinline__ float rope_pair_freq(int j, int rotary_dim,
                                                float rope_theta, RopeScaling scaling) {
    float freq = __fdividef(1.0f,
        powf(rope_theta, __fdividef((float)(2 * j), (float)rotary_dim)));
    return apply_rope_scaling(freq, scaling);
}

// grid.x == q_heads + kv_heads: heads [0, q_heads) index d_Q, the rest d_K.
__global__ void rope_interleaved_partial_qk_kernel(float* __restrict__ Q,
                                                   float* __restrict__ K,
                                                   int pos, int q_heads,
                                                   int head_dim, int rotary_dim,
                                                   float rope_theta,
                                                   RopeScaling scaling) {
    const int head = blockIdx.x;
    const int j    = threadIdx.x;              // 0 .. rotary_dim/2 - 1
    if (j >= rotary_dim / 2) return;

    float* row = (head < q_heads) ? (Q + (size_t)head * head_dim)
                                  : (K + (size_t)(head - q_heads) * head_dim);
    rope_interleaved_pair(row, j, pos * rope_pair_freq(j, rotary_dim, rope_theta, scaling));
}

// grid = (num_tokens, num_heads); row t sits at logical position start_pos + t.
__global__ void rope_interleaved_partial_batched_kernel(float* __restrict__ X,
                                                        int start_pos, int num_heads,
                                                        int head_dim, int rotary_dim,
                                                        float rope_theta,
                                                        RopeScaling scaling) {
    const int token = blockIdx.x;
    const int head  = blockIdx.y;
    const int j     = threadIdx.x;
    if (j >= rotary_dim / 2) return;

    float* row = X + ((size_t)token * num_heads + head) * head_dim;
    rope_interleaved_pair(
        row, j, (start_pos + token) * rope_pair_freq(j, rotary_dim, rope_theta, scaling));
}

void launch_rope_interleaved_partial_inplace(
    float* d_Q, float* d_K, int pos,
    size_t q_heads, size_t kv_heads,
    size_t head_dim, size_t rotary_dim,
    float rope_theta, RopeScaling scaling, cudaStream_t stream)
{
    const unsigned heads   = static_cast<unsigned>(q_heads + kv_heads);
    const unsigned threads = static_cast<unsigned>(rotary_dim / 2);
    if (heads == 0 || threads == 0) return;
    rope_interleaved_partial_qk_kernel<<<heads, threads, 0, stream>>>(
        d_Q, d_K, pos, static_cast<int>(q_heads), static_cast<int>(head_dim),
        static_cast<int>(rotary_dim), rope_theta, scaling);
}

void launch_rope_interleaved_partial_inplace_batched(
    float* d_X, int start_pos, size_t num_tokens, size_t num_heads,
    size_t head_dim, size_t rotary_dim,
    float rope_theta, RopeScaling scaling, cudaStream_t stream)
{
    const unsigned threads = static_cast<unsigned>(rotary_dim / 2);
    if (num_tokens == 0 || num_heads == 0 || threads == 0) return;
    const dim3 grid(static_cast<unsigned>(num_tokens), static_cast<unsigned>(num_heads));
    rope_interleaved_partial_batched_kernel<<<grid, threads, 0, stream>>>(
        d_X, start_pos, static_cast<int>(num_heads), static_cast<int>(head_dim),
        static_cast<int>(rotary_dim), rope_theta, scaling);
}

// ---------------------------------------------------------------------------
// KV append (no rotation): write full head_dim of K and V into the cache slot.
// ---------------------------------------------------------------------------
// grid.x == kv_heads, grid.y == num_tokens: row t lands in slot pos + t. Every
// (head, token) writes a distinct slot, so a whole chunk appends in one launch
// with no aliasing -- byte for byte what the per-token sweep wrote.
__global__ void kv_append_kernel(const float* __restrict__ K,
                                 const float* __restrict__ V,
                                 float* __restrict__ K_cache,
                                 float* __restrict__ V_cache,
                                 int pos, int head_dim, int max_seq_len) {
    const int kvh = blockIdx.x;
    const int d = threadIdx.x;             // blockDim.x == head_dim
    const int token = blockIdx.y;          // gridDim.x IS kv_heads
    K += (size_t)token * gridDim.x * head_dim;
    V += (size_t)token * gridDim.x * head_dim;
    const size_t slot = ((size_t)kvh * max_seq_len + pos + token) * head_dim + d;
    K_cache[slot] = K[kvh * head_dim + d];
    V_cache[slot] = V[kvh * head_dim + d];
}

void launch_kv_append(const float* d_K, const float* d_V,
                      float* d_K_cache, float* d_V_cache,
                      int pos, int kv_heads, int head_dim, int max_seq_len) {
    kv_append_kernel<<<kv_heads, head_dim>>>(d_K, d_V, d_K_cache, d_V_cache,
                                             pos, head_dim, max_seq_len);
}

void launch_kv_append_batched(const float* d_K, const float* d_V,
                              float* d_K_cache, float* d_V_cache,
                              int start_pos, int kv_heads, int head_dim,
                              int max_seq_len, int num_tokens, cudaStream_t stream) {
    if (kv_heads <= 0 || num_tokens <= 0) return;
    const dim3 grid(static_cast<unsigned>(kv_heads), static_cast<unsigned>(num_tokens));
    kv_append_kernel<<<grid, head_dim, 0, stream>>>(d_K, d_V, d_K_cache, d_V_cache,
                                                    start_pos, head_dim, max_seq_len);
}

// ---------------------------------------------------------------------------
// Decode attention with online softmax. One block per (query head, token), one
// thread per head channel (blockDim.x == head_dim).
//
// grid.y == num_tokens: block (qh, t) attends over 0..pos+t. That is the ONLY
// thing the token index changes -- the scan order, the running max and the
// rescale sequence are per block, so a block's result is bit-identical to the
// single-token launch at the same position. What makes a whole chunk legal in
// ONE launch is that the chunk's K/V is appended FIRST: token t then reads slots
// 0..pos+t, all of them already final, and stopping there IS the causal mask.
// A prefill chunk therefore has no serialization here, only 16x fewer blocks
// than it deserves if it is swept per token.
// ---------------------------------------------------------------------------
__global__ void full_attention_decode_kernel(const float* __restrict__ Q,
                                             const float* __restrict__ K_cache,
                                             const float* __restrict__ V_cache,
                                             float* __restrict__ O, int pos,
                                             int kv_heads, int head_dim,
                                             int max_seq_len, float scale, bool fp32_activations) {
    const int qh = blockIdx.x;
    const int tid = threadIdx.x;
    const int nwarp = blockDim.x >> 5;
    const int gqa = gridDim.x / kv_heads;   // gridDim.x IS q_heads
    const int kvh = qh / gqa;

    const int token = blockIdx.y;
    Q   += (size_t)token * gridDim.x * head_dim;
    O   += (size_t)token * gridDim.x * head_dim;
    pos += token;

    const float q_val = Q[qh * head_dim + tid];

    float m = -CUDART_INF_F;
    float l = 0.0f;
    float acc = 0.0f;

    extern __shared__ float s_warp[];      // nwarp floats

    for (int t = 0; t <= pos; ++t) {
        __syncthreads();                   // protect s_warp reuse across iterations
        const size_t koff = ((size_t)kvh * max_seq_len + t) * head_dim + tid;
        const float score = fa_block_reduce_sum(q_val * K_cache[koff], s_warp, nwarp) * scale;

        const float m_prev = m;
        if (score > m) m = score;
        const float exp_score = expf(score - m);
        const float exp_prev = expf(m_prev - m);

        l = l * exp_prev + exp_score;
        acc = acc * exp_prev + exp_score * V_cache[koff];
    }

    O[qh * head_dim + tid] = fp32_activations ? acc / l : fa_cast_bf16(acc / l);
}

void launch_full_attention_decode(const float* d_Q, const float* d_K_cache,
                                  const float* d_V_cache, float* d_O, int pos,
                                  int q_heads, int kv_heads, int head_dim,
                                  int max_seq_len,
                                  bool fp32_activations) {
    const float scale = 1.0f / std::sqrt((float)head_dim);
    const int nwarp = head_dim >> 5;
    full_attention_decode_kernel<<<q_heads, head_dim, nwarp * sizeof(float)>>>(
        d_Q, d_K_cache, d_V_cache, d_O, pos, kv_heads, head_dim, max_seq_len, scale, fp32_activations);
}

void launch_full_attention_decode_batched(const float* d_Q, const float* d_K_cache,
                                          const float* d_V_cache, float* d_O,
                                          int start_pos, int q_heads, int kv_heads,
                                          int head_dim, int max_seq_len,
                                          int num_tokens, cudaStream_t stream,
                                          bool fp32_activations) {
    if (q_heads <= 0 || num_tokens <= 0) return;
    const float scale = 1.0f / std::sqrt((float)head_dim);
    const int nwarp = head_dim >> 5;
    const dim3 grid(static_cast<unsigned>(q_heads), static_cast<unsigned>(num_tokens));
    full_attention_decode_kernel<<<grid, head_dim, nwarp * sizeof(float), stream>>>(
        d_Q, d_K_cache, d_V_cache, d_O, start_pos, kv_heads, head_dim, max_seq_len, scale, fp32_activations);
}

// ---------------------------------------------------------------------------
// Output gating: O[i] *= sigmoid(gate[i]).
// ---------------------------------------------------------------------------
__global__ void gate_sigmoid_mul_kernel(float* __restrict__ O,
                                        const float* __restrict__ gate, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    O[i] = O[i] * (1.0f / (1.0f + expf(-gate[i])));
}

void launch_gate_sigmoid_mul(float* d_O, const float* d_gate, int n) {
    const int threads = 256;
    const int blocks = (n + threads - 1) / threads;
    gate_sigmoid_mul_kernel<<<blocks, threads>>>(d_O, d_gate, n);
}

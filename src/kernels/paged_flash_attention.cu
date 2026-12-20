#include "paged_flash_attention.cuh"
#include <math_constants.h>
#include <cmath>

using blackwell::paging::kv_t;
using blackwell::paging::PAGE_SIZE;

// One CTA per (query, head). The same reduction order applies to every row,
// including single-token and multi-sequence decode. Each warp scans a disjoint
// subset of the causal prefix. Merge UNNORMALIZED partials at a common maximum.
// Keep the post-RoPE FP32 operands intact all the way through QK and PV.
constexpr int kWarps = 8;
constexpr int kChannels = 4;  // head_dim <= 128

__global__ void paged_flash_attention_kernel(
    const float* __restrict__ Q, const kv_t* __restrict__ K,
    const kv_t* __restrict__ V, float* __restrict__ O,
    const int32_t* tables, const int32_t* lengths, int stride,
    int start, int kv_heads, int dim, float scale)
{
    const int b = blockIdx.z;
    const int row = lengths ? b : blockIdx.y;
    const int pos = lengths ? lengths[b] - 1 : start + row;
    const int head = blockIdx.x;
    const int kvh = head / (gridDim.x / kv_heads);
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const size_t base = ((size_t)row * gridDim.x + head) * dim;
    const int32_t* table = tables + (size_t)b * stride;
    float q[kChannels] = {}, acc[kChannels] = {};
    #pragma unroll
    for (int i = 0; i < kChannels; ++i) {
        const int d = lane + 32 * i;
        if (d < dim) q[i] = Q[base + d];
    }
    float m = -CUDART_INF_F, l = 0.f;
    for (int t = warp; t <= pos; t += kWarps) {
        const int page = table[t / PAGE_SIZE];
        const size_t off = (((size_t)page * kv_heads + kvh) * PAGE_SIZE + t % PAGE_SIZE) * dim;
        float dot = 0.f;
        #pragma unroll
        for (int i = 0; i < kChannels; ++i) {
            const int d = lane + 32 * i;
            if (d < dim) dot += q[i] * K[off + d];
        }
        #pragma unroll
        for (int delta = 16; delta; delta /= 2)
            dot += __shfl_xor_sync(0xffffffff, dot, delta);
        const float score = dot * scale;
        const float next = fmaxf(m, score);
        const float corr = expf(m - next), p = expf(score - next);
        l = l * corr + p;
        m = next;
        #pragma unroll
        for (int i = 0; i < kChannels; ++i) {
            const int d = lane + 32 * i;
            if (d < dim) acc[i] = acc[i] * corr + p * V[off + d];
        }
    }

    __shared__ float maxima[kWarps], sums[kWarps], values[kWarps][128];
    if (!lane) {
        maxima[warp] = m;
        sums[warp] = l;
    }
    #pragma unroll
    for (int i = 0; i < kChannels; ++i)
        values[warp][lane + 32 * i] = acc[i];
    __syncthreads();
    const int d = threadIdx.x;
    if (d >= dim) return;
    float peak = maxima[0];
    for (int w = 1; w < kWarps; ++w) peak = fmaxf(peak, maxima[w]);
    float den = 0.f, num = 0.f;
    for (int w = 0; w < kWarps; ++w) {
        const float factor = expf(maxima[w] - peak);
        den += factor * sums[w];
        num += factor * values[w][d];
    }
    // Same output rounding as continuous attention. No rounding of KV.
    O[base + d] = __bfloat162float(__float2bfloat16(num / den));
}

// ============================================================================
// // KV append + Copy-on-Write
// ============================================================================
__global__ void paged_kv_append_kernel(
    const float* __restrict__ K, const float* __restrict__ V,
    kv_t* __restrict__ k_pool_layer, kv_t* __restrict__ v_pool_layer,
    int page, int slot, int num_kv_heads, int head_dim)
{
    const int kvh = blockIdx.x;
    const int d   = threadIdx.x;
    if (d >= head_dim) return;
    const size_t off =
        (((size_t)page * num_kv_heads + kvh) * PAGE_SIZE + slot) * head_dim + d;
    k_pool_layer[off] = (kv_t)K[kvh * head_dim + d];
    v_pool_layer[off] = (kv_t)V[kvh * head_dim + d];
}

// Batched append: token blockIdx.y (logical pos start_pos + y) -> its page slot,
// resolved through the shared block table. One thread per head_dim channel.
__global__ void paged_kv_append_batched_kernel(
    const float* __restrict__ K, const float* __restrict__ V,
    kv_t* __restrict__ k_pool_layer, kv_t* __restrict__ v_pool_layer,
    const int32_t* __restrict__ block_table, int start_pos,
    int num_kv_heads, int head_dim)
{
    const int kvh = blockIdx.x;
    const int t   = blockIdx.y;
    const int d   = threadIdx.x;
    if (d >= head_dim) return;

    const int pos  = start_pos + t;
    const int page = block_table[pos / PAGE_SIZE];
    const int slot = pos % PAGE_SIZE;

    const size_t src = ((size_t)t * num_kv_heads + kvh) * head_dim + d;
    const size_t dst =
        (((size_t)page * num_kv_heads + kvh) * PAGE_SIZE + slot) * head_dim + d;
    k_pool_layer[dst] = (kv_t)K[src];
    v_pool_layer[dst] = (kv_t)V[src];
}

// Multi-sequence append: row blockIdx.y (== sequence b) lands at the slot its
// control plane reserved this step, (d_pages[b], d_slots[b]). One thread per
// head_dim channel. The sequence-aware sibling of paged_kv_append_batched_kernel
// (which walks ONE sequence's consecutive positions through a shared block table).
__global__ void paged_kv_append_batched_seqs_kernel(
    const float* __restrict__ K, const float* __restrict__ V,
    kv_t* __restrict__ k_pool_layer, kv_t* __restrict__ v_pool_layer,
    const int32_t* __restrict__ pages, const int32_t* __restrict__ slots,
    int num_kv_heads, int head_dim)
{
    const int kvh = blockIdx.x;
    const int b   = blockIdx.y;
    const int d   = threadIdx.x;
    if (d >= head_dim) return;

    const int page = pages[b];
    const int slot = slots[b];

    const size_t src = ((size_t)b * num_kv_heads + kvh) * head_dim + d;
    const size_t dst =
        (((size_t)page * num_kv_heads + kvh) * PAGE_SIZE + slot) * head_dim + d;
    k_pool_layer[dst] = (kv_t)K[src];
    v_pool_layer[dst] = (kv_t)V[src];
}

__global__ void cow_copy_page_kernel(
    kv_t* __restrict__ k_pool, kv_t* __restrict__ v_pool,
    int src_page, int dst_page, int total_pages, int per_page)
{
    const int layer  = blockIdx.y;
    const size_t base = (size_t)layer * total_pages * per_page;
    const size_t s = base + (size_t)src_page * per_page;
    const size_t d = base + (size_t)dst_page * per_page;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < per_page;
             i += gridDim.x * blockDim.x) {
        k_pool[d + i] = k_pool[s + i];
        v_pool[d + i] = v_pool[s + i];
    }
}

// ============================================================================
// Launchers
// ============================================================================
void launch_paged_flash_attention_decode(
    const float* d_Q, const kv_t* d_k_pool_layer, const kv_t* d_v_pool_layer,
    float* d_O, const int32_t* d_block_table, int seq_len,
    int num_q_heads, int num_kv_heads, int head_dim, cudaStream_t stream) {
    launch_paged_flash_attention_prefill(d_Q, d_k_pool_layer, d_v_pool_layer, d_O,
        d_block_table, seq_len, 1, num_q_heads, num_kv_heads, head_dim, stream);
}

void launch_paged_flash_attention_prefill(
    const float* d_Q, const kv_t* d_k_pool_layer, const kv_t* d_v_pool_layer,
    float* d_O, const int32_t* d_block_table, int seq_len, int num_q_tokens,
    int num_q_heads, int num_kv_heads, int head_dim, cudaStream_t stream) {
    dim3 grid(num_q_heads, num_q_tokens);
    paged_flash_attention_kernel<<<grid, 32 * kWarps, 0, stream>>>(
        d_Q, d_k_pool_layer, d_v_pool_layer, d_O, d_block_table, nullptr, 0,
        seq_len - num_q_tokens, num_kv_heads, head_dim, 1.f / std::sqrt((float)head_dim));
}

void launch_paged_kv_append(
    const float* d_K, const float* d_V, kv_t* d_k_pool_layer, kv_t* d_v_pool_layer,
    int page, int slot, int num_kv_heads, int head_dim, cudaStream_t stream) {
    paged_kv_append_kernel<<<num_kv_heads, head_dim, 0, stream>>>(
        d_K, d_V, d_k_pool_layer, d_v_pool_layer, page, slot, num_kv_heads, head_dim);
}

void launch_paged_kv_append_batched(
    const float* d_K, const float* d_V, kv_t* d_k_pool_layer, kv_t* d_v_pool_layer,
    const int32_t* d_block_table, int start_pos, int num_tokens,
    int num_kv_heads, int head_dim, cudaStream_t stream) {
    dim3 grid(num_kv_heads, num_tokens);
    paged_kv_append_batched_kernel<<<grid, head_dim, 0, stream>>>(
        d_K, d_V, d_k_pool_layer, d_v_pool_layer, d_block_table, start_pos,
        num_kv_heads, head_dim);
}

void launch_paged_kv_append_batched_seqs(
    const float* d_K, const float* d_V, kv_t* d_k_pool_layer, kv_t* d_v_pool_layer,
    const int32_t* d_pages, const int32_t* d_slots, int batch_size,
    int num_kv_heads, int head_dim, cudaStream_t stream) {
    dim3 grid(num_kv_heads, batch_size);
    paged_kv_append_batched_seqs_kernel<<<grid, head_dim, 0, stream>>>(
        d_K, d_V, d_k_pool_layer, d_v_pool_layer, d_pages, d_slots,
        num_kv_heads, head_dim);
}

void launch_batched_paged_flash_attention_decode(
    const float* d_Q, const kv_t* d_k_pool_layer, const kv_t* d_v_pool_layer,
    float* d_O, const int32_t* d_block_tables, const int32_t* d_seq_lens,
    int batch_size, int block_table_stride, int num_q_heads, int num_kv_heads,
    int head_dim, cudaStream_t stream) {
    const float scale = 1.0f / std::sqrt((float)head_dim);
    // blockIdx.z carries the batch: every sequence's single query tile runs
    // concurrently, each over its own block-table row and seq_len.
    dim3 grid(num_q_heads, 1, batch_size);
    paged_flash_attention_kernel<<<grid, 32 * kWarps, 0, stream>>>(
        d_Q, d_k_pool_layer, d_v_pool_layer, d_O, d_block_tables, d_seq_lens,
        block_table_stride, 0, num_kv_heads, head_dim, scale);
}

void launch_cow_copy_page(
    kv_t* d_k_pool, kv_t* d_v_pool, int src_page, int dst_page,
    int num_layers, int total_pages, int num_kv_heads, int head_dim,
    cudaStream_t stream) {
    const int per_page = num_kv_heads * PAGE_SIZE * head_dim;
    dim3 grid(64, num_layers);
    cow_copy_page_kernel<<<grid, 256, 0, stream>>>(
        d_k_pool, d_v_pool, src_page, dst_page, total_pages, per_page);
}

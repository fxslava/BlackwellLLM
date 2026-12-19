// Private standalone benchmark TU. Do not link q4_paged_attention.cu twice.
// Include the original dispatch for direct parity checks through 4096.
#ifndef BLACKWELL_QSA_RESEARCH
#include "../../src/kernels/q4_paged_attention.cu"
#endif

namespace blackwell::qwen4 {
namespace {

// Long physical-order control derived from paged_attend<false> at 084fd39.
// Extend the mask and move the per-head FP32 weights to caller storage.
// Global scratch traffic changes cost, so time the original independently.
__global__ void physical_reference(PagedAttention op, float* scratch) {
    const int row = blockIdx.y, h = blockIdx.x, d = threadIdx.x;
    const int pos = op.start + row, base = (row*16+h)*256;
    const int head_offset = (h / 8) * 256;
    __shared__ unsigned mask[65536/32];
    for (int i = d; i <= pos/32; i += 256) mask[i] = 0;
    if (!valid_pages<false>(op)) {
        if (d == 0) atomicExch(op.invalid.data, 1);
        return;
    }
    // The validation barrier also completes mask initialization.
    for (int j = d; j < 2051; j += 256) {
        const int id = op.ids.data[row*2051+j];
        if (id >= 0 && id <= pos) atomicOr(mask+id/32, 1u << (id%32));
    }
    __syncthreads();

    // Preserve native_attend's physical order and warp reduction. One
    // denominator spans the selected positions across all pages.
    float* const weight = scratch + (row*16+h)*op.capacity;
    const int lane = d % 32;
    for (int t = d/32; t <= pos; t += 8) {
        if (!(mask[t/32] & (1u << (t%32)))) {
            if (!lane) weight[t] = -CUDART_INF_F;
            continue;
        }
        float dot = 0;
        for (int j = lane; j < 256; j += 32)
            dot += op.q.data[base+j] * read_element<false>(op, t, head_offset+j);
        for (int delta = 16; delta; delta /= 2)
            dot += __shfl_down_sync(0xffffffffu, dot, delta);
        if (!lane) weight[t] = bf16(dot) / 16.f;
    }
    __syncthreads();
    using Reduce = cub::BlockReduce<float, 256>;
    __shared__ typename Reduce::TempStorage storage;
    __shared__ float peak, denominator;
    float high = -CUDART_INF_F;
    for (int t = d; t <= pos; t += 256) high = fmaxf(high, weight[t]);
    high = Reduce(storage).Reduce(high, Maximum{});
    if (d == 0) peak = high;
    __syncthreads();
    float sum = 0;
    for (int t = d; t <= pos; t += 256) {
        weight[t] = weight[t] == -CUDART_INF_F ? 0.f : expf(weight[t] - peak);
        sum += weight[t];
    }
    sum = Reduce(storage).Sum(sum);
    if (d == 0) denominator = sum;
    __syncthreads();
    for (int t = d; t <= pos; t += 256)
        weight[t] = denominator > 0 ? bf16(__fdiv_rn(weight[t], denominator)) : 0.f;
    __syncthreads();

    float acc = 0;
    // Visit pages in physical token order. Keep the one denominator and
    // accumulator. Only the payload reader changes at a page boundary.
    const int element = 512 + head_offset + d;
    for (int first = 0, index = 0; first <= pos; ++index) {
        const auto page = op.pages.data[index];
        const int rows = min(op.page_rows, pos+1-first);
        const auto* data = static_cast<const __nv_bfloat16*>(page.data);
        for (int r = 0; r < rows; ++r) {
            const float w = weight[first+r];
            if (w != 0.f) acc += w * __bfloat162float(data[r*1024+element]);
        }
        first += rows;
    }
    const float g = bf16(__frcp_rn(1.f + expf(-op.gate.data[base+d])));
    op.output.data[base+d] = bf16(bf16(acc) * g);
}

} // namespace
} // namespace blackwell::qwen4

// Caller validates original BF16 prefill, 1..64 queries, capacity 4..65536,
// disjoint leased spans including 16*tokens*capacity floats of scratch, and
// checks launch errors and device status before consuming the tile.
void physical(blackwell::qwen4::PagedAttention op, float* scratch, cudaStream_t stream) {
    blackwell::qwen4::physical_reference<<<dim3(16,op.tokens),256,0,stream>>>(op, scratch);
}

#include "compact.cuh"

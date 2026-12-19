#pragma once
#include <cub/block/block_scan.cuh>

// Included after physical.cu's original BF16 reference in this private TU.
namespace blackwell::qwen4 {
namespace {

// One record per query. All 65536 uint16 token values are legal. Only the
// rank count (at most 2051) can carry an invalid-table sentinel.
struct alignas(4) CompactRow {
    unsigned short ids[2051];     // distinct, ascending physical positions
    unsigned short offsets[257];  // CSR offsets by physical position mod 256
    unsigned short ranks[2051];   // ascending indices into ids for each residue
};
static_assert(sizeof(CompactRow) == 8720);

__global__ void compact_selection(PagedAttention op, CompactRow* rows) {
    const int row = blockIdx.x, d = threadIdx.x, pos = op.start + row;
    CompactRow& out = rows[row];
    __shared__ unsigned mask[65536/32];
    for (int i = d; i < 65536/32; i += 256) mask[i] = 0;
    if (!valid_pages<false>(op)) {
        if (d == 0) {
            atomicExch(op.invalid.data, 1);
            out.offsets[256] = 0xffff;
        }
        return;
    }
    for (int j = d; j < 2051; j += 256) {
        const int id = op.ids.data[row*2051+j];
        if (id >= 0 && id <= pos) atomicOr(mask+id/32, 1u << (id%32));
    }
    __syncthreads();

    // Thread d owns 256 consecutive physical positions for the prefix scan.
    // The rank of a set bit is its word base plus the popcount below it.
    using Scan = cub::BlockScan<int, 256>;
    __shared__ typename Scan::TempStorage storage;
    __shared__ unsigned short base[65536/32];
    int count = 0;
    for (int j = 0; j < 8; ++j) count += __popc(mask[d*8+j]);
    int start;
    Scan(storage).ExclusiveSum(count, start);
    for (int j = 0; j < 8; ++j) {
        base[d*8+j] = static_cast<unsigned short>(start);
        start += __popc(mask[d*8+j]);
    }
    __syncthreads();

    // Transpose ownership to physical positions d, d+256, ... . This scan
    // allocates disjoint slices in ranks for the original softmax threads.
    const unsigned bit = 1u << (d%32);
    count = 0;
    for (int t = d; t <= pos; t += 256) count += (mask[t/32] & bit) != 0;
    Scan(storage).ExclusiveSum(count, start);
    out.offsets[d] = static_cast<unsigned short>(start);
    if (d == 255) out.offsets[256] = static_cast<unsigned short>(start + count);
    for (int t = d; t <= pos; t += 256) {
        const unsigned word = mask[t/32];
        if (!(word & bit)) continue;
        const int rank = base[t/32] + __popc(word & (bit - 1));
        out.ids[rank] = static_cast<unsigned short>(t);
        out.ranks[start++] = static_cast<unsigned short>(rank);
    }
}

__global__ void compact_attend(PagedAttention op, const CompactRow* rows) {
    const int row = blockIdx.y, h = blockIdx.x, d = threadIdx.x;
    const int base = (row*16+h)*256, head_offset = (h / 8) * 256;
    const CompactRow& selected = rows[row];
    const int count = selected.offsets[256];
    if (count == 0xffff) return;
    __shared__ unsigned short ids[2051], ranks[2051];
    __shared__ float weight[2051];
    for (int i = d; i < count; i += 256) {
        ids[i] = selected.ids[i];
        ranks[i] = selected.ranks[i];
    }
    const int first = selected.offsets[d], end = selected.offsets[d+1];
    __syncthreads();

    const int lane = d % 32;
    for (int i = d/32; i < count; i += 8) {
        const int t = ids[i];
        float dot = 0;
        for (int j = lane; j < 256; j += 32)
            dot += op.q.data[base+j] * read_element<false>(op, t, head_offset+j);
        for (int delta = 16; delta; delta /= 2)
            dot += __shfl_down_sync(0xffffffffu, dot, delta);
        if (!lane) weight[i] = bf16(dot) / 16.f;
    }
    __syncthreads();

    using Reduce = cub::BlockReduce<float, 256>;
    __shared__ typename Reduce::TempStorage storage;
    __shared__ float peak, denominator;
    float high = -CUDART_INF_F;
    for (int j = first; j < end; ++j) high = fmaxf(high, weight[ranks[j]]);
    high = Reduce(storage).Reduce(high, Maximum{});
    if (d == 0) peak = high;
    __syncthreads();
    float sum = 0;
    for (int j = first; j < end; ++j) {
        const int i = ranks[j];
        weight[i] = weight[i] == -CUDART_INF_F ? 0.f : expf(weight[i] - peak);
        sum += weight[i];
    }
    sum = Reduce(storage).Sum(sum);
    if (d == 0) denominator = sum;
    __syncthreads();
    for (int i = d; i < count; i += 256)
        weight[i] = denominator > 0 ? bf16(__fdiv_rn(weight[i], denominator)) : 0.f;
    __syncthreads();

    float acc = 0;
    const int element = 512 + head_offset + d;
    for (int i = 0; i < count; ++i) {
        const float w = weight[i];
        if (w != 0.f) acc += w * read_element<false>(op, ids[i], element);
    }
    const float g = bf16(__frcp_rn(1.f + expf(-op.gate.data[base+d])));
    op.output.data[base+d] = bf16(bf16(acc) * g);
}

} // namespace
} // namespace blackwell::qwen4

// Same caller obligations as physical(). Requires 8720*tokens disjoint bytes
// of scratch (558080 bytes at 64 queries), borrowed through stream completion.
void compact(blackwell::qwen4::PagedAttention op, float* scratch, cudaStream_t stream) {
    auto* rows = reinterpret_cast<blackwell::qwen4::CompactRow*>(scratch);
    blackwell::qwen4::compact_selection<<<op.tokens,256,0,stream>>>(op, rows);
    if (cudaPeekAtLastError() != cudaSuccess) return;
    blackwell::qwen4::compact_attend<<<dim3(16,op.tokens),256,0,stream>>>(op, rows);
}

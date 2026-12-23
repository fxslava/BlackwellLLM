#pragma once
#include <type_traits>
#include <cub/block/block_scan.cuh>
#include <cub/block/block_radix_sort.cuh>

// Included in the paged BF16 attention translation unit.
namespace blackwell::qwen4 {
namespace {

// Each CSR rank is at most 2050, so its upper nibble can carry the
// corresponding physical ID's high bits. A compact record covers 2^20
// positions without increasing scratch or changing the short path layout.
struct alignas(4) CompactRow {
    unsigned short ids[2051];     // low 16 bits of distinct ascending positions
    unsigned short offsets[257];  // CSR offsets by physical position mod 256
    unsigned short ranks[2051];   // low 12 bits are ranks by residue
    __device__ int id(int i) const { return ids[i] | ((ranks[i] & 0xf000) << 4); }
    __device__ int rank(int i) const { return ranks[i] & 0xfff; }
};
static_assert(sizeof(CompactRow) == 8720);

template<bool Dynamic = false>
__global__ void compact_selection(PagedAttention op, CompactRow* rows, bool spill = false,
                               const int* position = nullptr) {
    const int row = blockIdx.x, d = threadIdx.x, pos = (Dynamic ? *position : op.start) + row;
    CompactRow& out = rows[row];
    __shared__ unsigned mask[65536/32];
    for (int i = d; i < 65536/32; i += 256) mask[i] = 0;
    // The overflow path supplies absent rows in a separate validated buffer.
    // The ordinary sparse path must cover every selected physical position.
    bool bad = false;
    if (op.sparse) {
        for (int j = d; j < 2051; j += 256) {
            const int id = op.ids.data[row*2051+j];
            if (id < 0 || id > pos) continue;
            const auto page = op.pages.data[id / op.page_rows];
            bad |= (!page.data && !spill) || page.format != kv::Format::bf16 ||
                   page.rows <= id % op.page_rows || page.rows > op.page_rows ||
                   reinterpret_cast<uintptr_t>(page.data) % alignof(__nv_bfloat16);
        }
    }
    if (op.sparse ? __syncthreads_or(bad) : !valid_pages<false>(op)) {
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

// For a long prefix, sort just the 2051 support IDs. A second sort
// groups their ascending physical ranks by residue, preserving the original
// thread-local denominator order. Neither scan depends on the context size.
template<bool Dynamic = false>
__global__ void long_selection(PagedAttention op, CompactRow* rows, bool spill = false,
                               const int* position = nullptr) {
    constexpr int items = 9;
    constexpr unsigned sentinel = 1u << 20;
    using Sort = cub::BlockRadixSort<unsigned,256,items>;
    using Scan = cub::BlockScan<int,256>;
    __shared__ union {
        typename Sort::TempStorage sort;
        typename Scan::TempStorage scan;
    } work;
    __shared__ unsigned sorted[256*items], ids[2051];
    __shared__ int counts[256];
    const int row = blockIdx.x, d = threadIdx.x, pos = (Dynamic ? *position : op.start) + row;
    CompactRow& out = rows[row];
    bool bad = pos >= int(sentinel);
    unsigned keys[items];
    counts[d] = 0;
    for (int i=0; i<items; ++i) {
        const int j = items*d+i;
        const int id = j<2051 ? op.ids.data[row*2051+j] : -1;
        keys[i] = sentinel;
        if (id<0 || id>pos) continue;
        keys[i] = unsigned(id);
        if (op.sparse) {
            const auto page = op.pages.data[id / op.page_rows];
            bad |= (!page.data && !spill) || page.format != kv::Format::bf16 ||
                   page.rows <= id % op.page_rows || page.rows > op.page_rows ||
                   reinterpret_cast<uintptr_t>(page.data) % alignof(__nv_bfloat16);
        }
    }
    if (__syncthreads_or(bad) || (!op.sparse && !valid_pages<false>(op))) {
        if (!d) {
            atomicExch(op.invalid.data,1);
            out.offsets[256] = 0xffff;
        }
        return;
    }
    Sort(work.sort).Sort(keys,0,21);
    for (int i=0; i<items; ++i) sorted[d*items+i] = keys[i];
    __syncthreads();
    int count = 0;
    for (int i=0; i<items; ++i) {
        const int j = d*items+i;
        if (keys[i]==sentinel || (j && keys[i]==sorted[j-1])) keys[i] = sentinel;
        else ++count;
    }
    int start;
    Scan(work.scan).ExclusiveSum(count,start);
    __syncthreads();
    for (int i=0; i<items; ++i) {
        const unsigned id = keys[i];
        if (id==sentinel) continue;
        ids[start] = id;
        atomicAdd(counts+(id&255),1);
        keys[i] = ((id&255)<<12) | unsigned(start++);
    }
    __syncthreads();
    Sort(work.sort).Sort(keys,0,21);
    __syncthreads();
    int offset, total;
    Scan(work.scan).ExclusiveSum(counts[d],offset,total);
    out.offsets[d] = static_cast<unsigned short>(offset);
    if (!d) out.offsets[256] = static_cast<unsigned short>(total);
    for (int i=0; i<items; ++i) {
        const int j = d*items+i;
        if (j>=total) break;
        out.ids[j] = static_cast<unsigned short>(ids[j]);
        out.ranks[j] = static_cast<unsigned short>(((ids[j]>>16)<<12) | (keys[i]&0xfff));
    }
}

inline void launch_selection(PagedAttention op, CompactRow* rows, cudaStream_t stream, bool spill=false) {
    if (op.start+op.tokens<=65536)
        compact_selection<<<op.tokens,256,0,stream>>>(op,rows,spill);
    else
        long_selection<<<op.tokens,256,0,stream>>>(op,rows,spill);
}

// A resolved row is borrowed from the already validated, leased BF16 table.
// The pointed specialization spends an extra 2051*(8-2) shared bytes per CTA
// to move the page quotient, remainder and descriptor lookup out of QK and PV.
// Keep the original specialization as the occupancy and timing control.
__device__ inline float compact_value(const PagedAttention& op, int id, int element) {
    return read_element<false>(op, id, element);
}

__device__ inline float compact_value(const PagedAttention&, const __nv_bfloat16* row, int element) {
    return __bfloat162float(row[element]);
}

template<bool Pointed, bool Spill = false>
__global__ void compact_attend(PagedAttention op, const CompactRow* rows,
                               const __nv_bfloat16* missing = nullptr) {
    const int row = blockIdx.y, h = blockIdx.x, d = threadIdx.x;
    const int base = (row*16+h)*256, head_offset = (h / 8) * 256;
    const CompactRow& selected = rows[row];
    const int count = selected.offsets[256];
    if (count == 0xffff) return;
    using Key = std::conditional_t<Pointed, const __nv_bfloat16*, int>;
    __shared__ Key keys[2051];
    __shared__ unsigned short ranks[2051];
    __shared__ float weight[2051];
    for (int i = d; i < count; i += 256) {
        const int id = selected.id(i);
        if constexpr (Pointed) {
            const int page = id / op.page_rows;
            const int within = id - page * op.page_rows;
            const auto* data = static_cast<const __nv_bfloat16*>(op.pages.data[page].data);
            if constexpr (Spill) keys[i] = data ? data + within*1024 : missing + i*1024;
            else keys[i] = data + within*1024;
        } else {
            keys[i] = id;
        }
        ranks[i] = selected.rank(i);
    }
    const int first = selected.offsets[d], end = selected.offsets[d+1];
    __syncthreads();

    const int lane = d % 32;
    for (int i = d/32; i < count; i += 8) {
        const Key key = keys[i];
        float dot = 0;
        for (int j = lane; j < 256; j += 32)
            dot += op.q.data[base+j] * compact_value(op, key, head_offset+j);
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
        if (w != 0.f) acc += w * compact_value(op, keys[i], element);
    }
    const float g = bf16(__frcp_rn(1.f + expf(-op.gate.data[base+d])));
    op.output.data[base+d] = bf16(bf16(acc) * g);
}

} // namespace
} // namespace blackwell::qwen4

// Same caller obligations as physical(). Requires 8720*tokens disjoint bytes
// of scratch (558080 bytes at 64 queries), borrowed through stream completion.
template<bool Pointed>
static void launch_compact(blackwell::qwen4::PagedAttention op, float* scratch, cudaStream_t stream) {
    auto* rows = reinterpret_cast<blackwell::qwen4::CompactRow*>(scratch);
    blackwell::qwen4::launch_selection(op,rows,stream);
    if (cudaPeekAtLastError() != cudaSuccess) return;
    blackwell::qwen4::compact_attend<Pointed><<<dim3(16,op.tokens),256,0,stream>>>(op, rows);
}

void compact(blackwell::qwen4::PagedAttention op, float* scratch, cudaStream_t stream) {
    launch_compact<false>(op, scratch, stream);
}

void pointed(blackwell::qwen4::PagedAttention op, float* scratch, cudaStream_t stream) {
    launch_compact<true>(op, scratch, stream);
}

namespace blackwell::qwen4 {
// The graph's position is validated on the host. Read only the live
// descriptor prefix, one page per 16 rows. The kernel boundary publishes
// the staged pointers before any attention block can dereference them.
namespace {
__global__ void stage_page_views(kv::PageView* table, const kv::PageView* mapped,
                                 const int* position) {
    const int count = 1+*position/16;
    for (int i=blockDim.x*blockIdx.x+threadIdx.x; i<count; i+=blockDim.x*gridDim.x)
        table[i] = mapped[i];
}
}

cudaError_t decode_descriptors(kv::PageView* table, const kv::PageView* mapped,
                               const int* position, cudaStream_t stream) {
    stage_page_views<<<8,128,0,stream>>>(table,mapped,position);
    return cudaGetLastError();
}

// Captured only with sparse BF16 pages. The table address is fixed but
// the payloads are leased anew after each CPU page decision.
void decode_pointed(PagedAttention op, float* scratch, const int* position, cudaStream_t stream) {
    auto* rows = reinterpret_cast<CompactRow*>(scratch);
    if (op.capacity <= 65536)
        compact_selection<true><<<1,256,0,stream>>>(op,rows,false,position);
    else
        long_selection<true><<<1,256,0,stream>>>(op,rows,false,position);
    if (cudaPeekAtLastError() != cudaSuccess) return;
    compact_attend<true><<<16,256,0,stream>>>(op,rows);
}

void spill_pointed(PagedAttention op, float* scratch, const __nv_bfloat16* missing) {
    auto* rows = reinterpret_cast<CompactRow*>(scratch);
    launch_selection(op,rows,nullptr,true);
    if (cudaPeekAtLastError() != cudaSuccess) return;
    compact_attend<true,true><<<16,256>>>(op, rows, missing);
}
} // namespace blackwell::qwen4

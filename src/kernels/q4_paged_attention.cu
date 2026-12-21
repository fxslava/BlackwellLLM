#include "q4_paged_attention.cuh"
#include "q4_activation.h"
#include "kv_int8.cuh"
#include <cub/block/block_reduce.cuh>
#include <math_constants.h>

namespace blackwell::qwen4 {
namespace {
using activation::bf16;

template<bool Dynamic = false>
__global__ void append_bf16(const float* k, const float* v, __nv_bfloat16* row,
                            int rows = 0, const int* position = nullptr) {
    if constexpr (Dynamic) row += (*position % rows) * 1024;
    const int d = threadIdx.x;
    row[d] = __float2bfloat16_rn(k[d]);
    row[512+d] = __float2bfloat16_rn(v[d]);
}

// Check the entire descriptor table, even when a page is absent from the
// current selection. No payload may be touched before all threads agree.
template<bool Decode>
__device__ bool valid_pages(const PagedAttention& op) {
    bool bad = false;
    for (int i = threadIdx.x; i < int(op.pages.count); i += 256) {
        const auto page = op.pages.data[i];
        const int remaining = op.start + op.tokens - i * op.page_rows;
        const int needed = remaining < op.page_rows ? remaining : op.page_rows;
        const auto p = reinterpret_cast<uintptr_t>(page.data);
        if (!p || page.rows < needed || page.rows > op.page_rows) {
            bad = true;
        } else if (page.format == kv::Format::bf16) {
            bad |= p % alignof(__nv_bfloat16) || size_t(page.rows) > (UINTPTR_MAX - p) / 2048;
        } else if (Decode && page.format == kv::Format::int8) {
            bad |= page.rows != op.page_rows || p % alignof(kv::Int8Row) ||
                   size_t(page.rows) > (UINTPTR_MAX - p) / sizeof(kv::Int8Row);
        } else {
            bad = true;
        }
    }
    return !__syncthreads_or(bad);
}

// Every lane in the warp reads the same token. Reconstruct only selected
// elements and keep the original-only specialization for all prompt rows.
template<bool Decode>
__device__ inline float read_element(const PagedAttention& op, int t, int element) {
    const int index = t / op.page_rows;
    const int row = t - index * op.page_rows;
    const auto page = op.pages.data[index];
    if constexpr (Decode) {
        if (page.format == kv::Format::int8)
            return kv::read_int8(static_cast<const kv::Int8Row*>(page.data)[row], element);
    }
    return __bfloat162float(static_cast<const __nv_bfloat16*>(page.data)[row*1024+element]);
}

struct Maximum {
    __device__ float operator()(float a, float b) const { return fmaxf(a, b); }
};

template<bool Decode>
__global__ void paged_attend(PagedAttention op) {
    const int row = blockIdx.y, h = blockIdx.x, d = threadIdx.x;
    const int pos = op.start + row, base = (row*16+h)*256;
    const int head_offset = (h / 8) * 256;
    __shared__ unsigned mask[4096/32];
    if (d < 128) mask[d] = 0;
    if (!valid_pages<Decode>(op)) {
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
    __shared__ float weight[4096];
    const int lane = d % 32;
    for (int t = d/32; t <= pos; t += 8) {
        if (!(mask[t/32] & (1u << (t%32)))) {
            if (!lane) weight[t] = -CUDART_INF_F;
            continue;
        }
        float dot = 0;
        for (int j = lane; j < 256; j += 32)
            dot += op.q.data[base+j] * read_element<Decode>(op, t, head_offset+j);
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
        if constexpr (Decode) {
            if (page.format == kv::Format::int8) {
                const auto* data = static_cast<const kv::Int8Row*>(page.data);
                for (int r = 0; r < rows; ++r) {
                    const float w = weight[first+r];
                    if (w != 0.f) acc += w * kv::read_int8(data[r], element);
                }
                first += rows;
                continue;
            }
        }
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

cudaError_t paged_active_blocks(kv::Phase phase, int* blocks) noexcept {
    if (!blocks) return cudaErrorInvalidValue;
    if (phase == kv::Phase::decode)
        return cudaOccupancyMaxActiveBlocksPerMultiprocessor(blocks,paged_attend<true>,256,0);
    if (phase == kv::Phase::prefill)
        return cudaOccupancyMaxActiveBlocksPerMultiprocessor(blocks,paged_attend<false>,256,0);
    return cudaErrorInvalidValue;
}

cudaError_t launch_append_bf16(MixView<const float> k, MixView<const float> v,
    MixView<__nv_bfloat16> row, cudaStream_t stream) noexcept {
    if (!valid(k,512) || !valid(v,512) || !valid(row,1024) || !disjoint(k,v,row))
        return cudaErrorInvalidValue;
    append_bf16<<<1,512,0,stream>>>(k.data, v.data, row.data);
    return cudaGetLastError();
}

// Ring row = ((p / page_rows) % stride) * page_rows + p % page_rows.
cudaError_t decode_append(const float* k, const float* v, __nv_bfloat16* ring, int rows,
                          const int* position, cudaStream_t stream) {
    if (!k || !v || !ring || !position || rows<1) return cudaErrorInvalidValue;
    append_bf16<true><<<1,512,0,stream>>>(k,v,ring,rows,position);
    return cudaGetLastError();
}

cudaError_t launch_paged_attention(PagedAttention op, cudaStream_t stream) noexcept {
    const int t = op.tokens;
    if (op.capacity < 4 || op.capacity > 4096 || op.start < 0 ||
        op.start >= op.capacity || t < 1 || t > 64 || t > op.capacity - op.start ||
        op.page_rows <= 0 ||
        (op.phase != kv::Phase::prefill && !(op.phase == kv::Phase::decode && t == 1)))
        return cudaErrorInvalidValue;
    const int pages = 1 + (op.start + t - 1) / op.page_rows;
    if (!valid(op.pages,pages) || !valid(op.q,t*4096) || !valid(op.ids,t*2051) ||
        !valid(op.gate,t*4096) || !valid(op.output,t*4096) || !valid(op.invalid,1) ||
        !disjoint(op.pages,op.q,op.ids,op.gate,op.output,op.invalid))
        return cudaErrorInvalidValue;
    if (op.phase == kv::Phase::decode)
        paged_attend<true><<<16,256,0,stream>>>(op);
    else
        paged_attend<false><<<dim3(16,t),256,0,stream>>>(op);
    return cudaGetLastError();
}

} // namespace blackwell::qwen4

#ifdef BLACKWELL_QSA_RESEARCH
#include "../../research/qsa_prefill/physical.cu"
#endif
#ifdef BLACKWELL_Q4_WIDE_KERNELS
#include "q4_compact.cuh"
#include "q4_intra.cuh"
#include "q4_tensor.cuh"
#endif

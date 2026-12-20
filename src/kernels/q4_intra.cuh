#pragma once

// Eight-head SIMT reuse for full QSA query slices. Include after q4_compact.cuh.
namespace blackwell::qwen4 {
namespace {

// A rank's eight rounded dots become its eight rounded probabilities.
// Store dots *before* scaling to avoid introducing another rounding step.
struct alignas(16) IntraHeads {
    unsigned short bits[8];

    __device__ float get(int h) const {
        return __bfloat162float(__ushort_as_bfloat16(bits[h]));
    }

    __device__ void put(int h, float value) {
        bits[h] = __bfloat16_as_ushort(__float2bfloat16_rn(value));
    }
};

__device__ inline const __nv_bfloat16* intra_row(
    const PagedAttention& op, int id, int kv_head) {
    const int page = id / op.page_rows;
    return static_cast<const __nv_bfloat16*>(op.pages.data[page].data)
        + (id - page * op.page_rows) * 1024 + kv_head * 256;
}

__device__ inline float intra_exp(float score, float peak) {
    return score == -CUDART_INF_F ? 0.f : expf(score - peak);
}

// One CTA owns exactly one token and one KV head. No replication of a
// selected K or V across the eight associated Q heads. No split-K reduction.
__global__ void intra_attend(PagedAttention op, const CompactRow* rows) {
    const int row = blockIdx.y, kv_head = blockIdx.x, d = threadIdx.x;
    const int base = (row * 16 + kv_head * 8) * 256;
    const CompactRow& selected = rows[row];
    const int count = selected.offsets[256];
    if (count == 0xffff) return;

    __shared__ IntraHeads weights[2051];
    __shared__ unsigned short ranks[2051];
    for (int i = d; i < count; i += 256) ranks[i] = selected.ranks[i];
    const int first = selected.offsets[d], end = selected.offsets[d+1];

    // Keep the original eight products per lane, with independent head
    // accumulators. Each warp loads a coalesced K once and consumes it here.
    const int lane = d % 32;
    float q[8][8];
    #pragma unroll
    for (int h = 0; h < 8; ++h) {
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            q[h][j] = op.q.data[base + h*256 + j*32 + lane];
    }
    for (int i = d/32; i < count; i += 8) {
        const auto* key = intra_row(op, selected.ids[i], kv_head);
        float dot[8] = {};
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float k = __bfloat162float(key[j*32 + lane]);
            #pragma unroll
            for (int h = 0; h < 8; ++h)
                dot[h] += q[h][j] * k;
        }
        #pragma unroll
        for (int delta = 16; delta; delta /= 2) {
            #pragma unroll
            for (int h = 0; h < 8; ++h)
                dot[h] += __shfl_down_sync(0xffffffffu, dot[h], delta);
        }
        if (!lane) {
            IntraHeads result;
            #pragma unroll
            for (int h = 0; h < 8; ++h) result.put(h, dot[h]);
            weights[i] = result;
        }
    }
    __syncthreads();

    // Each thread visits the same physical position residues as pointed().
    // Keep the original CUB reductions. Recompute the same FP32 exponential
    // after normalization rather than storing its numerator in BF16.
    using Reduce = cub::BlockReduce<float, 256>;
    __shared__ typename Reduce::TempStorage storage;
    __shared__ float peak, denominator;
    #pragma unroll 1
    for (int h = 0; h < 8; ++h) {
        float high = -CUDART_INF_F;
        for (int j = first; j < end; ++j)
            high = fmaxf(high, weights[ranks[j]].get(h) / 16.f);
        high = Reduce(storage).Reduce(high, Maximum{});
        if (d == 0) peak = high;
        __syncthreads();

        float sum = 0;
        for (int j = first; j < end; ++j)
            sum += intra_exp(weights[ranks[j]].get(h) / 16.f, peak);
        sum = Reduce(storage).Sum(sum);
        if (d == 0) denominator = sum;
        __syncthreads();

        for (int i = d; i < count; i += 256) {
            const float value = intra_exp(weights[i].get(h) / 16.f, peak);
            weights[i].put(h, denominator > 0 ? __fdiv_rn(value, denominator) : 0.f);
        }
        __syncthreads();
    }

    // Resolve each V row once per CTA. Tile only the addresses. Each thread
    // keeps eight ordered FP32 accumulators alive across every tile boundary.
    constexpr int tile = 512;
    __shared__ const __nv_bfloat16* values[tile];
    float acc[8] = {};
    for (int start = 0; start < count; start += tile) {
        const int length = min(tile, count - start);
        for (int i = d; i < length; i += 256)
            values[i] = intra_row(op, selected.ids[start+i], kv_head) + 512;
        __syncthreads();
        #pragma unroll 4
        for (int i = 0; i < length; ++i) {
            const float v = __bfloat162float(values[i][d]);
            const IntraHeads prob = weights[start+i];
            #pragma unroll
            for (int h = 0; h < 8; ++h) {
                const float w = prob.get(h);
                if (w != 0.f) acc[h] += w * v;
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int h = 0; h < 8; ++h) {
        const int j = base + h*256 + d;
        const float g = bf16(__frcp_rn(1.f + expf(-op.gate.data[j])));
        op.output.data[j] = bf16(bf16(acc[h]) * g);
    }
}

} // namespace
} // namespace blackwell::qwen4

// Same validated BF16 views, invalid status, leases, scratch extent and
// caller-side launch checks as pointed(). No added global workspace.
void intra(blackwell::qwen4::PagedAttention op, float* scratch, cudaStream_t stream) {
    auto* rows = reinterpret_cast<blackwell::qwen4::CompactRow*>(scratch);
    blackwell::qwen4::compact_selection<<<op.tokens,256,0,stream>>>(op, rows);
    if (cudaPeekAtLastError() != cudaSuccess) return;
    blackwell::qwen4::intra_attend<<<dim3(2,op.tokens),256,0,stream>>>(op, rows);
}

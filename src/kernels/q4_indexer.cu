#include "q4_indexer.cuh"
#include <algorithm>
#include "q4_activation.h"
#include "rmsnorm.cuh"
#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_reduce.cuh>
#include <math_constants.h>

namespace blackwell::qwen4 {
namespace {
using activation::bf16;

bool geometry(int p, int t, int c) {
    return c >= 4 && c <= 4096 && p >= 0 && p < c && t > 0 && t <= c - p;
}

// Only the first new group can need rows from the previous append.
__global__ void pool_keys(Indexer op, bool native) {
    const int group = op.start / 4 + blockIdx.x;
    const int d = threadIdx.x;
    float sum = 0;
    for (int j = 0; j < 4; ++j) {
        const int row = group * 4 + j - op.start;
        sum += row < 0 ? op.tail.data[j*128+d] : op.projected.data[row*640+512+d];
    }
    op.keys.data[group*128+d] = native ? bf16(sum * 0.25f) : sum * 0.25f;
}

// Writes the new tail only after all users of the old one have finished.
// An append within a single incomplete group retains earlier raw rows.
template<bool Dynamic = false>
__global__ void split_rows(Indexer op, const int* position = nullptr) {
    const int start = Dynamic ? *position : op.start;
    const int row = blockIdx.x;
    const int d = threadIdx.x;
    for (int h = 0; h < 4; ++h)
        op.queries.data[row*512+h*128+d] = op.projected.data[row*640+h*128+d];
    const int pos = start + row;
    if (pos / 4 == (start + op.tokens) / 4)
        op.tail.data[(pos%4)*128+d] = op.projected.data[row*640+512+d];
}

// Query positions advance by one, pooled keys by four. Round the frequency
// ladder to FP32 before scaling the absolute text position.
template<bool Dynamic = false, bool PublishKey = false>
__global__ void index_rope(float* rows, int first, int step, int width, bool native,
                           const int* position = nullptr, float* keys = nullptr) {
    if constexpr (Dynamic) first = PublishKey ? (*position / 4) * 4 : *position;
    const int d = threadIdx.x;
    const int pos = first + step * blockIdx.y;
    float* row = rows + (blockIdx.y * gridDim.x + blockIdx.x) * width;
    const float freq = __frcp_rn(static_cast<float>(pow(1.0e7, double(d)/32.0)));
    // Round the angle first. Fast-math sincosf loses phase at long prefixes.
    const float angle = __fmul_rn(float(pos), freq);
    double sd, cd;
    sincos(double(angle), &sd, &cd);
    const float s = float(sd), c = float(cd);
    const float a = row[d], b = row[d+32];
    if constexpr (PublishKey) {
        // This one pooled key was normalized in query scratch. Publish
        // both untouched quarters and rotate directly into the key plane.
        float* key = keys + (first / 4) * 128;
        key[d+64] = row[d+64];
        key[d+96] = row[d+96];
        row = key;
    }
    if (native) {
        // Upstream stores the phase, each product, and the sum in BF16.
        row[d] = bf16(bf16(a*bf16(c)) - bf16(b*bf16(s)));
        row[d+32] = bf16(bf16(b*bf16(c)) + bf16(a*bf16(s)));
    } else {
        row[d] = a*c - b*s;
        row[d+32] = b*c + a*s;
    }
}

template<bool Dynamic = false>
__global__ void group_scores(Indexer op, const int* position = nullptr) {
    const int start = Dynamic ? *position : op.start;
    const int g = blockIdx.x;
    const int row = blockIdx.y;
    const int lane = threadIdx.x;
    float* score = op.scores.data + row*(op.capacity/4) + g;
    if (g >= (start + row + 1)/4) {
        if (lane == 0) *score = -CUDART_INF_F;
        return;
    }
    float total = 0;
    for (int h = 0; h < 4; ++h) {
        float dot = 0;
        for (int d = lane; d < 128; d += 32)
            dot += op.queries.data[row*512+h*128+d] * op.keys.data[g*128+d];
        for (int delta = 16; delta; delta /= 2)
            dot += __shfl_down_sync(0xffffffffu, dot, delta);
        total += fmaxf(0.0f, dot);
    }
    if (lane == 0) *score = total * 0.08838834764831844f; // 1/sqrt(128)
}

template<bool Dynamic = false>
__global__ void select_groups(Indexer op, const int* position = nullptr) {
    const int start = Dynamic ? *position : op.start;
    // Stable sort in ascending input group order fixes the tie policy.
    using Sort = cub::BlockRadixSort<float, 256, 4, int>;
    __shared__ typename Sort::TempStorage storage;
    const int row = blockIdx.x;
    const int end = start + row + 1;
    const int groups = op.capacity/4;
    int group[4];
    float score[4];
    for (int i = 0; i < 4; ++i) {
        const int g = threadIdx.x * 4 + i;
        group[i] = g;
        score[i] = g < groups ? op.scores.data[row*groups+g] : -CUDART_INF_F;
    }
    Sort(storage).SortDescending(score, group);
    int* ids = op.ids.data + row*2051;
    for (int i = 0; i < 4; ++i) {
        const int rank = threadIdx.x * 4 + i;
        if (rank < 512)
            for (int j = 0; j < 4; ++j)
                ids[rank*4+j] = rank < end/4 ? group[i]*4+j : -1;
    }
    const int j = threadIdx.x;
    if (j < 3) ids[2048+j] = j < end%4 ? end/4*4+j : -1;
}

__device__ void mark_selected(SelectedAttention op, unsigned* mask) {
    const int row = blockIdx.y, d = threadIdx.x;
    const int pos = op.start + row;
    if (d < 128) mask[d] = 0;
    __syncthreads();
    for (int j = d; j < 2051; j += 256) {
        const int id = op.ids.data[row*2051+j];
        if (id >= 0 && id <= pos) atomicOr(mask+id/32, 1u << (id%32));
    }
    __syncthreads();
}

__global__ void attend(SelectedAttention op) {
    const int row = blockIdx.y, h = blockIdx.x, d = threadIdx.x;
    const int pos = op.start + row;
    const int i = (row*16+h)*256+d;
    __shared__ unsigned mask[4096/32];
    mark_selected(op, mask);

    // Same online softmax recurrence as full_attention_decode, with a
    // physical-order selection mask and token-major KV instead of head-major.
    using Reduce = cub::BlockReduce<float, 256>;
    __shared__ typename Reduce::TempStorage storage;
    __shared__ float score;
    const float query = op.q.data[i];
    float peak = -CUDART_INF_F, denominator = 0, acc = 0;
    for (int t = 0; t <= pos; ++t) {
        if (!(mask[t/32] & (1u << (t%32)))) continue;
        const int idx = (t*2+h/8)*256+d;
        const float dot = Reduce(storage).Sum(query * op.k.data[idx]);
        if (d == 0) score = dot / 16.0f;
        __syncthreads();
        const float next = fmaxf(peak, score);
        const float old = expf(peak-next), weight = expf(score-next);
        denominator = denominator * old + weight;
        acc = acc * old + weight * op.v.data[idx];
        peak = next;
        __syncthreads();
    }
    op.output.data[i] = denominator > 0 ? acc / denominator : 0;
}

// The native attention path materializes rounded probabilities before
// multiplying V. A running online numerator would skip this cast.
struct Maximum {
    __device__ float operator()(float a, float b) const { return fmaxf(a, b); }
};

__global__ void native_attend(SelectedAttention op, const float* gate) {
    const int row = blockIdx.y, h = blockIdx.x, d = threadIdx.x;
    const int pos = op.start + row, base = (row*16+h)*256;
    __shared__ unsigned mask[4096/32];
    mark_selected(op, mask);

    // One warp per score, scaling by 1/sqrt(256) after the BF16 dot.
    __shared__ float weight[4096];
    const int lane = d % 32;
    for (int t = d/32; t <= pos; t += 8) {
        if (!(mask[t/32] & (1u << (t%32)))) {
            if (!lane) weight[t] = -CUDART_INF_F;
            continue;
        }
        float dot = 0;
        for (int j = lane; j < 256; j += 32)
            dot += op.q.data[base+j] * op.k.data[(t*2+h/8)*256+j];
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
    for (int t = 0; t <= pos; ++t)
        if (weight[t] != 0.f) acc += weight[t] * op.v.data[(t*2+h/8)*256+d];
    const float g = bf16(__frcp_rn(1.f + expf(-gate[base+d])));
    op.output.data[base+d] = bf16(bf16(acc) * g);
}

} // namespace

cudaError_t launch_native_qk(MixView<float> rows, MixView<const __nv_bfloat16> norm,
    int heads, int position, cudaStream_t stream) noexcept {
    if ((heads != 2 && heads != 16) || position < 0 || position >= 4096 ||
        !valid(rows, heads*256) || !valid(norm, 256) || overlaps(rows, norm))
        return cudaErrorInvalidValue;
    launch_grouped_rmsnorm_fp32(rows.data, rows.data, norm.data, heads, 1, 256, 1e-6f, stream, true);
    if (auto e = cudaGetLastError(); e != cudaSuccess) return e;
    index_rope<<<heads,32,0,stream>>>(rows.data, position, 1, 256, true);
    return cudaGetLastError();
}

static cudaError_t prepare_indexer(Indexer op, cudaStream_t stream, bool native) noexcept {
    const int t = op.tokens, groups = op.capacity/4;
    if (!valid(op.projected, t*640) || !valid(op.q_norm, 128) || !valid(op.k_norm, 128) ||
        !valid(op.queries, t*512) || !valid(op.keys, groups*128) || !valid(op.tail, 3*128) ||
        !valid(op.scores, t*groups) || !valid(op.ids, t*2051) ||
        !disjoint(op.projected, op.q_norm, op.k_norm, op.queries, op.keys, op.tail, op.scores, op.ids))
        return cudaErrorInvalidValue;

    const int first = op.start/4;
    const int count = (op.start+t)/4 - first;
    if (count) {
        pool_keys<<<count,128,0,stream>>>(op, native);
        if (auto e = cudaGetLastError(); e != cudaSuccess) return e;
        float* keys = op.keys.data + first*128;
        launch_grouped_rmsnorm_fp32(keys, keys, op.k_norm.data, count, 1, 128, 1e-6f, stream, native);
        if (auto e = cudaGetLastError(); e != cudaSuccess) return e;
        index_rope<<<dim3(1,count),32,0,stream>>>(keys, first*4, 4, 128, native);
        if (auto e = cudaGetLastError(); e != cudaSuccess) return e;
    }
    split_rows<<<t,128,0,stream>>>(op);
    if (auto e = cudaGetLastError(); e != cudaSuccess) return e;
    auto* q = op.queries.data;
    launch_grouped_rmsnorm_fp32(q, q, op.q_norm.data, t*4, 1, 128, 1e-6f, stream, native);
    if (auto e = cudaGetLastError(); e != cudaSuccess) return e;
    index_rope<<<dim3(4,t),32,0,stream>>>(q, op.start, 1, 128, native);
    if (auto e = cudaGetLastError(); e != cudaSuccess) return e;
    return cudaSuccess;
}

cudaError_t launch_indexer(Indexer op, cudaStream_t stream, bool native) noexcept {
    if (!geometry(op.start, op.tokens, op.capacity)) return cudaErrorInvalidValue;
    if (auto e = prepare_indexer(op,stream,native); e != cudaSuccess) return e;
    const int t = op.tokens, groups = op.capacity/4;
    group_scores<<<dim3(groups,t),32,0,stream>>>(op);
    if (auto e = cudaGetLastError(); e != cudaSuccess) return e;
    select_groups<<<t,256,0,stream>>>(op);
    return cudaGetLastError();
}

cudaError_t launch_selected_attention(SelectedAttention op, cudaStream_t stream,
    MixView<const float> native_gate) noexcept {
    if (!geometry(op.start, op.tokens, op.capacity)) return cudaErrorInvalidValue;
    if (!valid(op.q, op.tokens*4096) || !valid(op.k, op.capacity*512) ||
        !valid(op.v, op.capacity*512) || !valid(op.ids, op.tokens*2051) ||
        !valid(op.output, op.tokens*4096) ||
        !disjoint(op.q, op.k, op.v, op.ids, op.output))
        return cudaErrorInvalidValue;
    if (native_gate.data || native_gate.count) {
        if (!valid(native_gate, op.tokens*4096) ||
            !disjoint(native_gate, op.q, op.k, op.v, op.ids, op.output))
            return cudaErrorInvalidValue;
        native_attend<<<dim3(16,op.tokens),256,0,stream>>>(op, native_gate.data);
    } else attend<<<dim3(16,op.tokens),256,0,stream>>>(op);
    return cudaGetLastError();
}

} // namespace blackwell::qwen4

#ifdef BLACKWELL_Q4_WIDE_KERNELS
#include "q4_wide_index.cuh"
#endif

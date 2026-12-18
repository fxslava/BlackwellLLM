#include "q4_indexer.cuh"
#include "rmsnorm.cuh"
#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_reduce.cuh>
#include <math_constants.h>

namespace blackwell::qwen4 {
namespace {

bool geometry(int p, int t, int c) {
    return c >= 4 && c <= 4096 && p >= 0 && p < c && t > 0 && t <= c - p;
}

// Only the first new group can need rows from the previous append.
__global__ void pool_keys(Indexer op) {
    const int group = op.start / 4 + blockIdx.x;
    const int d = threadIdx.x;
    float sum = 0;
    for (int j = 0; j < 4; ++j) {
        const int row = group * 4 + j - op.start;
        sum += row < 0 ? op.tail.data[j*128+d] : op.projected.data[row*640+512+d];
    }
    op.keys.data[group*128+d] = sum * 0.25f;
}

// Writes the new tail only after all users of the old one have finished.
// An append within a single incomplete group retains earlier raw rows.
__global__ void split_rows(Indexer op) {
    const int row = blockIdx.x;
    const int d = threadIdx.x;
    for (int h = 0; h < 4; ++h)
        op.queries.data[row*512+h*128+d] = op.projected.data[row*640+h*128+d];
    const int pos = op.start + row;
    if (pos / 4 == (op.start + op.tokens) / 4)
        op.tail.data[(pos%4)*128+d] = op.projected.data[row*640+512+d];
}

// Query positions advance by one, pooled keys by four. Round the frequency
// ladder to FP32 before scaling the absolute text position.
__global__ void index_rope(float* rows, int first, int step) {
    const int d = threadIdx.x;
    const int pos = first + step * blockIdx.y;
    float* row = rows + (blockIdx.y * gridDim.x + blockIdx.x) * 128;
    const float freq = __frcp_rn(static_cast<float>(pow(1.0e7, double(d)/32.0)));
    // Round the angle first. Fast-math sincosf loses phase at long prefixes.
    const float angle = __fmul_rn(float(pos), freq);
    double sd, cd;
    sincos(double(angle), &sd, &cd);
    const float s = float(sd), c = float(cd);
    const float a = row[d], b = row[d+32];
    row[d] = a*c - b*s;
    row[d+32] = b*c + a*s;
}

__global__ void group_scores(Indexer op) {
    const int g = blockIdx.x;
    const int row = blockIdx.y;
    const int lane = threadIdx.x;
    float* score = op.scores.data + row*(op.capacity/4) + g;
    if (g >= (op.start + row + 1)/4) {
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

__global__ void select_groups(Indexer op) {
    // Stable sort in ascending input group order fixes the tie policy.
    using Sort = cub::BlockRadixSort<float, 256, 4, int>;
    __shared__ typename Sort::TempStorage storage;
    const int row = blockIdx.x;
    const int end = op.start + row + 1;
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

__global__ void attend(SelectedAttention op) {
    const int row = blockIdx.y, h = blockIdx.x, d = threadIdx.x;
    const int pos = op.start + row;
    const int i = (row*16+h)*256+d;
    __shared__ unsigned mask[4096/32];
    if (d < 128) mask[d] = 0;
    __syncthreads();
    for (int j = d; j < 2051; j += 256) {
        const int id = op.ids.data[row*2051+j];
        if (id >= 0 && id <= pos) atomicOr(mask+id/32, 1u << (id%32));
    }
    __syncthreads();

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

} // namespace

cudaError_t launch_indexer(Indexer op, cudaStream_t stream) noexcept {
    if (!geometry(op.start, op.tokens, op.capacity)) return cudaErrorInvalidValue;
    const int t = op.tokens, groups = op.capacity/4;
    if (!valid(op.projected, t*640) || !valid(op.q_norm, 128) || !valid(op.k_norm, 128) ||
        !valid(op.queries, t*512) || !valid(op.keys, groups*128) || !valid(op.tail, 3*128) ||
        !valid(op.scores, t*groups) || !valid(op.ids, t*2051) ||
        !disjoint(op.projected, op.q_norm, op.k_norm, op.queries, op.keys, op.tail, op.scores, op.ids))
        return cudaErrorInvalidValue;

    const int first = op.start/4;
    const int count = (op.start+t)/4 - first;
    if (count) {
        pool_keys<<<count,128,0,stream>>>(op);
        if (auto e = cudaGetLastError(); e != cudaSuccess) return e;
        float* keys = op.keys.data + first*128;
        launch_grouped_rmsnorm_fp32(keys, keys, op.k_norm.data, count, 1, 128, 1e-6f, stream);
        if (auto e = cudaGetLastError(); e != cudaSuccess) return e;
        index_rope<<<dim3(1,count),32,0,stream>>>(keys, first*4, 4);
        if (auto e = cudaGetLastError(); e != cudaSuccess) return e;
    }
    split_rows<<<t,128,0,stream>>>(op);
    if (auto e = cudaGetLastError(); e != cudaSuccess) return e;
    auto* q = op.queries.data;
    launch_grouped_rmsnorm_fp32(q, q, op.q_norm.data, t*4, 1, 128, 1e-6f, stream);
    if (auto e = cudaGetLastError(); e != cudaSuccess) return e;
    index_rope<<<dim3(4,t),32,0,stream>>>(q, op.start, 1);
    if (auto e = cudaGetLastError(); e != cudaSuccess) return e;
    group_scores<<<dim3(groups,t),32,0,stream>>>(op);
    if (auto e = cudaGetLastError(); e != cudaSuccess) return e;
    select_groups<<<t,256,0,stream>>>(op);
    return cudaGetLastError();
}

cudaError_t launch_selected_attention(SelectedAttention op, cudaStream_t stream) noexcept {
    if (!geometry(op.start, op.tokens, op.capacity)) return cudaErrorInvalidValue;
    if (!valid(op.q, op.tokens*4096) || !valid(op.k, op.capacity*512) ||
        !valid(op.v, op.capacity*512) || !valid(op.ids, op.tokens*2051) ||
        !valid(op.output, op.tokens*4096) ||
        !disjoint(op.q, op.k, op.v, op.ids, op.output))
        return cudaErrorInvalidValue;
    attend<<<dim3(16,op.tokens),256,0,stream>>>(op);
    return cudaGetLastError();
}

} // namespace blackwell::qwen4

// Standalone research TU only. Reuse the private arithmetic without changing
// any production geometry, dispatch or build targets.
#pragma once
#ifndef BLACKWELL_QSA_RESEARCH
#include "../../src/kernels/q4_indexer.cu"
#endif

namespace blackwell::qwen4 {
// Incremental stable merge. All retained equal scores precede the next
// batch, whose IDs are also in ascending order. Invisible groups are -inf.
__global__ void select_groups_long(Indexer op) {
    using Sort = cub::BlockRadixSort<float, 256, 4, int>;
    __shared__ typename Sort::TempStorage storage;
    const int row = blockIdx.x, n = op.start + row + 1;
    const int groups = op.capacity / 4;
    int group[4];
    float score[4];
    for (int first = 0; first < groups; first += 512) {
        for (int i = 0; i < 4; ++i) {
            const int rank = threadIdx.x * 4 + i;
            if (first && rank < 512) continue;
            const int g = first + rank - 512;
            group[i] = g;
            score[i] = g >= 0 && g < groups ? op.scores.data[row*groups+g] : -CUDART_INF_F;
        }
        Sort(storage).SortDescending(score, group);
        __syncthreads();
    }
    int* ids = op.ids.data + row*2051;
    for (int i = 0; i < 4; ++i) {
        const int rank = threadIdx.x * 4 + i;
        if (rank < 512)
            for (int j = 0; j < 4; ++j)
                ids[rank*4+j] = rank < n/4 ? group[i]*4+j : -1;
    }
    const int j = threadIdx.x;
    if (j < 3) ids[2048+j] = j < n%4 ? n/4*4+j : -1;
}
} // namespace blackwell::qwen4

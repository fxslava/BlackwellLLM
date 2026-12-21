// Tiled pooled-key scorer for the BF16 QSA indexer.
#pragma once

namespace blackwell::qwen4::score_detail {
constexpr int rows = 8, groups = 16;

// Each warp keeps one four-head query in registers for the whole tile.
// The block loads each 128-wide pooled key once for all eight warps.
template<bool Dynamic = false>
__global__ void score_tile(Indexer op, const int* position = nullptr) {
    const int start = Dynamic ? *position : op.start;
    __shared__ float keys[groups][128];
    const int first = blockIdx.x * groups;
    const int row0 = blockIdx.y * rows;
    const int row = row0 + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int stride = op.capacity / 4;
    const int last = min(op.tokens, row0 + rows);
    const int live = (start + last) / 4;
    // A replay grid is fixed at capture. Radix reads only the visible
    // scores, while the short merge also reads masked entries up to 1024.
    if constexpr (Dynamic) {
        if (start >= 4096 && first >= live) return;
    }
    for (int i = threadIdx.x; i < groups * 128; i += rows * 32)
        if (first + i / 128 < live)
            keys[i / 128][i % 128] = op.keys.data[first * 128 + i];
    __syncthreads();
    if (row >= op.tokens) return;

    float query[4][4];
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            query[h][j] = op.queries.data[row * 512 + h * 128 + lane + j * 32];
    }

    // Keep group_scores' per-lane products, shuffle tree, head order and
    // final scale. Only the original stable selector ranks the results.
    const int visible = (start + row + 1) / 4;
    #pragma unroll 2
    for (int i = 0; i < groups; ++i) {
        const int group = first + i;
        if (group >= stride) continue;
        float score = -CUDART_INF_F;
        if (group < visible) {
            float total = 0;
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                float dot = 0;
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    dot += query[h][j] * keys[i][lane + j * 32];
                for (int delta = 16; delta; delta /= 2)
                    dot += __shfl_down_sync(0xffffffffu, dot, delta);
                total += fmaxf(0.0f, dot);
            }
            score = total * 0.08838834764831844f;
        }
        if (lane == 0) op.scores.data[row * stride + group] = score;
    }
}
} // namespace blackwell::qwen4::score_detail

// Caller supplies validated disjoint views, completed keys and prepared
// queries, checks launch errors, and keeps the inputs live until completion.
inline void tiled_score(blackwell::qwen4::Indexer op, cudaStream_t stream) {
    using namespace blackwell::qwen4::score_detail;
    // Long ranking reads only complete 512-group batches up to this tile.
    const int extent = op.capacity<=4096 ? op.capacity/4 :
        (std::min)(op.capacity/4,512*(1+(op.start+op.tokens)/2048));
    const dim3 grid((extent + groups - 1) / groups, (op.tokens + rows - 1) / rows);
    score_tile<<<grid, rows * 32, 0, stream>>>(op);
}

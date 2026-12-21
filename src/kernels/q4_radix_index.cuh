#pragma once
#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_scan.cuh>
#include "q4_indexer.cuh"

namespace blackwell::qwen4 {

// Requires >=512 complete groups per row. Visible scores are nonnegative
// sums of rectified dot products. Their
// unsigned bit order is their numeric order. Find the 512th score, then
// compact winners in group order before a single stable descending sort.
// No changes to the score matrix or arithmetic are permitted here.
template<bool Dynamic = false>
__global__ void select_groups_radix(Indexer op, const int* position = nullptr) {
    const int start = Dynamic ? *position : op.start;
    using Sort = cub::BlockRadixSort<float,256,2,int>;
    using Scan = cub::BlockScan<unsigned,256>;
    __shared__ typename Scan::TempStorage scan;
    __shared__ typename Sort::TempStorage storage;
    __shared__ unsigned hist[8][256], prefix, needed;
    __shared__ int ties[8], higher[8], winners[512];
    const int row = blockIdx.x, n = start+row+1, count = n/4;
    const auto* scores = op.scores.data+row*(op.capacity/4);
    const int t = threadIdx.x, warp = t/32, lane = t%32;
    if (t==0) { prefix = 0; needed = 512; }
    for (int shift=24; shift>=0; shift-=8) {
        for (int w=0; w<8; ++w) hist[w][t] = 0;
        __syncthreads();
        const unsigned mask = shift==24 ? 0u : ~0u<<(shift+8);
        const unsigned match = prefix;
        for (int g=t; g<count; g+=256) {
            const unsigned key = __float_as_uint(scores[g]);
            if ((key&mask)==match)
                atomicAdd(&hist[warp][(key>>shift)&255],1u);
        }
        __syncthreads();
        unsigned total = 0;
        for (int w=0; w<8; ++w) total += hist[w][255-t];
        unsigned larger;
        Scan(scan).ExclusiveSum(total,larger);
        const unsigned k = needed;
        __syncthreads();
        if (larger<k && k<=larger+total) {
            prefix = match | (unsigned(255-t)<<shift);
            needed = k-larger;
        }
        __syncthreads();
    }

    // Adjacent warps own adjacent ranges. Clip only ties, never higher
    // scores, even when all groups are equal or a tie spans several warps.
    const int span = ((count+255)/256)*32;
    const int stop = min(count,(warp+1)*span);
    int above = 0, equal = 0;
    for (int i=warp*span; i<stop; i+=32) {
        const int g = i+lane;
        const unsigned key = g<count ? __float_as_uint(scores[g]) : 0;
        above += __popc(__ballot_sync(~0u,g<count && key>prefix));
        equal += __popc(__ballot_sync(~0u,g<count && key==prefix));
    }
    if (!lane) { higher[warp] = above; ties[warp] = equal; }
    __syncthreads();
    above = equal = 0;
    for (int w=0; w<warp; ++w) { above += higher[w]; equal += ties[w]; }
    const int limit = int(needed);
    const unsigned prior = (1u<<lane)-1;
    for (int i=warp*span; i<stop; i+=32) {
        const int g = i+lane;
        const unsigned key = g<count ? __float_as_uint(scores[g]) : 0;
        const unsigned hi = __ballot_sync(~0u,g<count && key>prefix);
        const unsigned eq = __ballot_sync(~0u,g<count && key==prefix);
        const int before = equal+__popc(eq&prior);
        if (g<count && (key>prefix || (key==prefix && before<limit)))
            winners[above+__popc(hi&prior)+min(limit,before)] = g;
        above += __popc(hi);
        equal += __popc(eq);
    }
    __syncthreads();
    int group[2] = {winners[t*2],winners[t*2+1]};
    float score[2] = {scores[group[0]],scores[group[1]]};
    Sort(storage).SortDescending(score,group);
    int* ids = op.ids.data+row*2051;
    for (int i=0; i<2; ++i)
        for (int j=0; j<4; ++j) ids[(t*2+i)*4+j] = group[i]*4+j;
    if (t<3) ids[2048+t] = t<n%4 ? n/4*4+t : -1;
}

} // namespace blackwell::qwen4

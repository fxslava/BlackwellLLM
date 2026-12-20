#pragma once
#include "q4_indexer.cuh"
#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_scan.cuh>
#include <math_constants.h>

// Isolated operator study. A margin screen is not a proof of exact support.
// Keep the full strict path authoritative unless all groups are rescored.
namespace blackwell::qwen4::wave6 {
struct Refinement {
    int* groups;      // [tokens,limit], ascending logical IDs
    float* exact;     // [tokens,limit], strict SIMT scores
    float* ceiling;   // [tokens], upper bound on omitted TC scores
    float* margin;    // [tokens], recomputed rank 512 minus that ceiling
};

namespace refine_impl {
// Nonnegative finite visible scores, visible >= 512. Eight independent
// warp histograms reduce contention on the identical high exponent bytes.
static __global__ void shortlist(Indexer op, int limit, Refinement tmp) {
    using Scan = cub::BlockScan<unsigned,256>;
    __shared__ Scan::TempStorage scan;
    __shared__ unsigned hist[8][256], cut, need;
    __shared__ int2 sizes[8];
    const int row = blockIdx.x, t = threadIdx.x, lane = t%32, warp = t/32;
    const int count = (op.start+row+1)/4;
    auto* out = tmp.groups + row*limit;
    const auto* score = op.scores.data + row*(op.capacity/4);
    if (count <= limit) {
        for (int j=t; j<limit; j+=256) out[j] = j<count ? j : -1;
        if (!t) tmp.ceiling[row] = -CUDART_INF_F;
        return;
    }
    if (!t) { cut = 0; need = limit; }
    for (int shift=24; shift>=0; shift-=8) {
        for (int w=0; w<8; ++w) hist[w][t] = 0;
        __syncthreads();
        const unsigned mask = shift==24 ? 0u : ~0u<<(shift+8);
        const unsigned match = cut;
        for (int i=t; i<count; i+=256) {
            unsigned bits = __float_as_uint(score[i]);
            if ((bits & mask)==match) atomicAdd(&hist[warp][(bits>>shift)&255],1u);
        }
        __syncthreads();
        unsigned bin = 0, prior;
        for (int w=0; w<8; ++w) bin += hist[w][255-t];
        Scan(scan).ExclusiveSum(bin,prior);
        const unsigned rank = need;
        __syncthreads();
        if (rank>prior && rank<=prior+bin) {
            cut = match | (unsigned(255-t)<<shift);
            need = rank-prior;
        }
        __syncthreads();
    }
    if (!t) tmp.ceiling[row] = __uint_as_float(cut);

    // Warp intervals follow logical ID order. Keep all larger values and
    // the first 'need' equal values, compacting in that same order.
    const int span = ((count+255)/256)*32;
    const int stop = min(count,(warp+1)*span);
    int gt = 0, eq = 0;
    for (int base=warp*span; base<stop; base+=32) {
        const int i = base+lane;
        const unsigned x = i<count ? __float_as_uint(score[i]) : 0;
        gt += __popc(__ballot_sync(~0u,i<count && x>cut));
        eq += __popc(__ballot_sync(~0u,i<count && x==cut));
    }
    if (!lane) sizes[warp] = make_int2(gt,eq);
    __syncthreads();
    gt = eq = 0;
    for (int w=0; w<warp; ++w) { gt += sizes[w].x; eq += sizes[w].y; }
    const unsigned before = (1u<<lane)-1;
    for (int base=warp*span; base<stop; base+=32) {
        const int i = base+lane;
        const unsigned x = i<count ? __float_as_uint(score[i]) : 0;
        const unsigned high = __ballot_sync(~0u,i<count && x>cut);
        const unsigned tie = __ballot_sync(~0u,i<count && x==cut);
        const int earlier = eq+__popc(tie & before);
        if (i<count && (x>cut || (x==cut && earlier<int(need))))
            out[gt+__popc(high & before)+min(earlier,int(need))] = i;
        gt += __popc(high);
        eq += __popc(tie);
    }
}

// One warp per candidate. Preserve the lane partition, four products
// per lane, shuffle tree, head order and final scale from q4_score.cuh.
static __global__ void rescore(Indexer op, int limit, Refinement tmp) {
    const int row = blockIdx.y, lane = threadIdx.x%32;
    const int slot = row*limit+blockIdx.x*8+threadIdx.x/32;
    const int group = tmp.groups[slot];
    if (group < 0) {
        if (!lane) tmp.exact[slot] = -CUDART_INF_F;
        return;
    }
    float total = 0;
    #pragma unroll
    for (int h=0; h<4; ++h) {
        float dot = 0;
        #pragma unroll
        for (int d=lane; d<128; d+=32)
            dot += op.queries.data[row*512+h*128+d]*op.keys.data[group*128+d];
        for (int delta=16; delta; delta/=2)
            dot += __shfl_down_sync(~0u,dot,delta);
        total += fmaxf(0.f,dot);
    }
    if (!lane) tmp.exact[slot] = total*0.08838834764831844f;
}

template<int Items>
static __global__ void finish(Indexer op, int limit, Refinement tmp) {
    using Sort = cub::BlockRadixSort<float,256,Items,int>;
    __shared__ typename Sort::TempStorage sort;
    const int row = blockIdx.x, end = op.start+row+1;
    float values[Items];
    int ids[Items];
    for (int i=0; i<Items; ++i) {
        int j = threadIdx.x*Items+i;
        values[i] = j<limit ? tmp.exact[row*limit+j] : -CUDART_INF_F;
        ids[i] = j<limit ? tmp.groups[row*limit+j] : -1;
    }
    Sort(sort).SortDescending(values,ids);
    int* result = op.ids.data+row*2051;
    for (int i=0; i<Items; ++i) {
        const int rank = threadIdx.x*Items+i;
        if (rank==511) tmp.margin[row] = values[i]-tmp.ceiling[row];
        if (rank<512)
            for (int j=0; j<4; ++j) result[rank*4+j] = ids[i]*4+j;
    }
    int t = threadIdx.x;
    if (t<3) result[2048+t] = t<end%4 ? end/4*4+t : -1;
}
} // namespace refine_impl

// Caller owns all validated disjoint views until stream completion.
[[nodiscard]] inline cudaError_t refine(Indexer op, int limit, Refinement tmp,
                                        cudaStream_t stream = nullptr) noexcept {
    if (op.tokens<1 || op.tokens>64 || op.start<2047 || op.capacity>1048576 ||
        op.capacity<2048 || op.start>op.capacity-op.tokens || !tmp.groups ||
        !tmp.exact || !tmp.ceiling || !tmp.margin ||
        (limit!=512 && limit!=640 && limit!=1024 && limit!=2048))
        return cudaErrorInvalidValue;
    refine_impl::shortlist<<<op.tokens,256,0,stream>>>(op,limit,tmp);
    if (auto e=cudaGetLastError(); e!=cudaSuccess) return e;
    refine_impl::rescore<<<dim3(limit/8,op.tokens),256,0,stream>>>(op,limit,tmp);
    if (auto e=cudaGetLastError(); e!=cudaSuccess) return e;
    if (limit<=1024) refine_impl::finish<4><<<op.tokens,256,0,stream>>>(op,limit,tmp);
    else refine_impl::finish<8><<<op.tokens,256,0,stream>>>(op,limit,tmp);
    return cudaGetLastError();
}
} // namespace blackwell::qwen4::wave6

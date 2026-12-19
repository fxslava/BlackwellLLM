#pragma once
#include <mma.h>

// Standalone Golden experiment. The native rotated inputs already lie on
// the BF16 grid. MMA changes the FP32 dot reduction tree, so this path is
// a comparison bound only. Never dispatch it from the connected decoder.
namespace blackwell::qwen4::tc_index {
namespace w = nvcuda::wmma;
using B = __nv_bfloat16;
using A = w::fragment<w::matrix_a,16,16,16,B,w::row_major>;
using K = w::fragment<w::matrix_b,16,16,16,B,w::col_major>;
using Acc = w::fragment<w::accumulator,16,16,16,float>;
constexpr int warps = 8, rows = warps*4, groups = 64;
constexpr int slice = 64, pitch = slice+8;

// Cooperatively load one 64-channel slice. The leading dimension remains
// a multiple of eight BF16 values and each 16-row WMMA base is aligned.
// The last live key is bounded by the most recent query in this tile.
template<int Height>
__device__ inline void stage(B* dst, const float* src, int first, int live, int channel) {
    const int d = threadIdx.x % slice;
    #pragma unroll 4
    for (int i = threadIdx.x/slice; i < Height; i += warps*32/slice) {
        const int row = first+i;
        dst[i*pitch+d] = __float2bfloat16_rn(row < live ? src[row*128+channel+d] : 0.f);
    }
}

// A warp owns four consecutive queries (16 heads) against all 64 groups.
// Each query fragment feeds four MMAs. Each shared key tile feeds all
// eight warps. Only the aggregated FP32 score is written to global memory.
__global__ void score_tensor_tile(Indexer op) {
    const int warp = threadIdx.x/32, lane = threadIdx.x%32;
    const int first = blockIdx.x*groups, row0 = blockIdx.y*rows;
    const int stride = op.capacity/4;
    const int last = min(op.tokens,row0+rows);
    const int live = (op.start+last)/4;
    if (first >= live) {
        for (int i = threadIdx.x; i < (last-row0)*groups; i += warps*32) {
            const int g = first+i%groups;
            if (g < stride) op.scores.data[(row0+i/groups)*stride+g] = -CUDART_INF_F;
        }
        return;
    }

    __shared__ __align__(32) B query[rows*4*pitch], key[groups*pitch];
    __shared__ __align__(32) float dots[warps][16*16];
    Acc acc[groups/16];
    #pragma unroll
    for (int j = 0; j < groups/16; ++j) w::fill_fragment(acc[j],0.f);
    #pragma unroll
    for (int k = 0; k < 128; k += slice) {
        if (k) __syncthreads();
        stage<rows*4>(query,op.queries.data,row0*4,last*4,k);
        stage<groups>(key,op.keys.data,first,live,k);
        __syncthreads();
        #pragma unroll
        for (int d = 0; d < slice; d += 16) {
            A a;
            w::load_matrix_sync(a,query+warp*16*pitch+d,pitch);
            #pragma unroll
            for (int j = 0; j < groups/16; ++j) {
                K b;
                w::load_matrix_sync(b,key+j*16*pitch+d,pitch);
                w::mma_sync(acc[j],a,b,acc[j]);
            }
        }
    }

    // Store through a warp-private plane instead of assuming fragment
    // register layout. Each half warp aggregates one four-head query.
    #pragma unroll
    for (int j = 0; j < groups/16; ++j) {
        w::store_matrix_sync(dots[warp],acc[j],16,w::mem_row_major);
        __syncwarp();
        const int g = first+j*16+lane%16;
        #pragma unroll
        for (int i = lane/16; i < 4; i += 2) {
            const int row = row0+warp*4+i;
            if (row >= last || g >= stride) continue;
            float total = 0.f;
            #pragma unroll
            for (int h = 0; h < 4; ++h)
                total += fmaxf(0.f,dots[warp][(i*4+h)*16+lane%16]);
            op.scores.data[row*stride+g] = g < (op.start+row+1)/4
                ? total*0.08838834764831844f : -CUDART_INF_F;
        }
        __syncwarp();
    }
}
} // namespace blackwell::qwen4::tc_index

// Same validated prepared views and caller-stream lifetime as tiled_score.
// No additional global storage. The stable selector is shared unchanged.
inline void tensor_index(blackwell::qwen4::Indexer op, cudaStream_t stream) {
    namespace tc = blackwell::qwen4::tc_index;
    const dim3 grid((op.capacity/4+tc::groups-1)/tc::groups,
                    (op.tokens+tc::rows-1)/tc::rows);
    tc::score_tensor_tile<<<grid,tc::warps*32,0,stream>>>(op);
}

#pragma once
#include "intra.cuh"
#include "tensor_attention.cuh"

// Standalone comparison only. Merge two neighbouring physical selections,
// share each useful K and V across all participating heads and both queries,
// and retain separate probability vectors in each query's original order.
namespace blackwell::qwen4::pair_detail {
constexpr int missing = 65535; // applies to compact ranks only
struct Entry {
    unsigned short id;
    unsigned short rank[2];
};
struct Pair {
    int count;
    Entry list[2 * 2051];
};
struct Workspace {
    tc_attention::Workspace tc;
    Pair pairs[32];
};
static_assert(sizeof(Workspace) <= 6 * 1024 * 1024);
static_assert(tc_attention::slice % 2 == 0);

// Build two physical bitmaps. Each thread owns 256 physical positions.
// Three prefix scans produce disjoint union offsets and the two private
// rank offsets. A coincident bit never changes the ordering of either row.
__global__ void cross_merge(PagedAttention op, Workspace* w) {
    const int d = threadIdx.x, row = blockIdx.x * 2;
    auto& pair = w->pairs[blockIdx.x];
    const int n[2] = {w->tc.selection[row].offsets[256],
                      row+1 < op.tokens ? w->tc.selection[row+1].offsets[256] : 0};
    if (n[0] == missing || n[1] == missing) {
        if (!d) pair.count = -1;
        return;
    }
    __shared__ unsigned bits[2][2048];
    for (int i = d; i < 2048; i += 256) bits[0][i] = bits[1][i] = 0;
    __syncthreads();
    for (int q = 0; q < 2; ++q) {
        for (int i = d; i < n[q]; i += 256) {
            const unsigned id = w->tc.selection[row+q].ids[i];
            atomicOr(bits[q]+id/32, 1u << (id%32));
        }
    }
    __syncthreads();
    int a = 0, b = 0, total = 0;
    for (int j = d*8; j < d*8+8; ++j) {
        a += __popc(bits[0][j]);
        b += __popc(bits[1][j]);
        total += __popc(bits[0][j] | bits[1][j]);
    }
    using Scan = cub::BlockScan<int,256>;
    __shared__ typename Scan::TempStorage storage;
    int x, y, out;
    Scan(storage).ExclusiveSum(a,x);
    __syncthreads();
    Scan(storage).ExclusiveSum(b,y);
    __syncthreads();
    Scan(storage).ExclusiveSum(total,out);
    if (d == 255) pair.count = out+total;
    for (int j = d*8; j < d*8+8; ++j) {
        const unsigned p = bits[0][j], q = bits[1][j];
        for (unsigned word = p | q; word; word &= word-1) {
            const unsigned bit = word & (0u-word);
            Entry e;
            e.id = static_cast<unsigned short>(32*j+__ffs(bit)-1);
            e.rank[0] = static_cast<unsigned short>(p & bit ? x++ : missing);
            e.rank[1] = static_cast<unsigned short>(q & bit ? y++ : missing);
            pair.list[out++] = e;
        }
    }
}

// Split just the independent K rows. Every dot keeps its original warp,
// eight products per lane, and shuffles. Private residuals skip absent heads.
constexpr int splits = 4;
__global__ void cross_qk(PagedAttention op, Workspace* w, int start) {
    const int d = threadIdx.x, lane = d % 32, kv = blockIdx.y;
    const int local = 2*blockIdx.z, row = start+local;
    const Pair& pair = w->pairs[row/2];
    if (pair.count <= 0) return;
    float query[2][8][8];
    #pragma unroll
    for (int t = 0; t < 2; ++t) {
        #pragma unroll
        for (int h = 0; h < 8; ++h) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int idx = ((row+t)*16+kv*8+h)*256+j*32+lane;
                query[t][h][j] = row+t < op.tokens ? op.q.data[idx] : 0.f;
            }
        }
    }
    for (int i = 8*blockIdx.x+d/32; i < pair.count; i += splits*8) {
        const Entry e = pair.list[i];
        const auto* key = intra_row(op,e.id,kv);
        float k[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) k[j] = __bfloat162float(key[j*32+lane]);
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            if (e.rank[t] == missing) continue;
            #pragma unroll
            for (int h = 0; h < 8; ++h) {
                float dot = 0;
                #pragma unroll
                for (int j = 0; j < 8; ++j) dot += query[t][h][j] * k[j];
                #pragma unroll
                for (int delta = 16; delta; delta /= 2)
                    dot += __shfl_down_sync(0xffffffffu,dot,delta);
                if (!lane)
                    w->tc.plane[local+t][kv*8+h][e.rank[t]] = __float2bfloat16_rn(dot);
            }
        }
    }
}

// Cache a tile of V addresses and staged probabilities. Accumulators stay
// in registers for the entire union, with no reassociation across tiles.
__global__ void cross_pv(PagedAttention op, const Workspace* w, int start) {
    const int d = threadIdx.x, kv = blockIdx.x;
    const int local = 2*blockIdx.y, row = start+local;
    const Pair& pair = w->pairs[row/2];
    if (pair.count < 0) return;
    constexpr int tile = 256;
    __shared__ tc_attention::Row values[tile];
    __shared__ IntraHeads prob[2][tile];
    float acc[2][8] = {};
    for (int i = 0; i < pair.count; i += tile) {
        const int length = min(tile,pair.count-i);
        if (d < length) {
            const Entry e = pair.list[i+d];
            values[d] = intra_row(op,e.id,kv)+512;
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                IntraHeads p{};
                if (e.rank[t] != missing) {
                    #pragma unroll
                    for (int h = 0; h < 8; ++h)
                        p.bits[h] = __bfloat16_as_ushort(w->tc.plane[local+t][kv*8+h][e.rank[t]]);
                }
                prob[t][d] = p;
            }
        }
        __syncthreads();
        for (int j = 0; j < length; ++j) {
            const float v = __bfloat162float(values[j][d]);
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                const IntraHeads p = prob[t][j];
                #pragma unroll
                for (int h = 0; h < 8; ++h) {
                    const float weight = p.get(h);
                    if (weight != 0.f) acc[t][h] += weight*v;
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int t = 0; t < 2; ++t) {
        if (row+t >= op.tokens) continue;
        #pragma unroll
        for (int h = 0; h < 8; ++h)
            tc_attention::emit(op,((row+t)*16+kv*8+h)*256+d,acc[t][h]);
    }
}
} // namespace blackwell::qwen4::pair_detail

// 1..64 queries. Same preconditions as pointed(), with 32-byte aligned
// scratch for pair_detail::Workspace, exclusively leased through completion.
void cross_pair(blackwell::qwen4::PagedAttention op, float* scratch, cudaStream_t stream) {
    using namespace blackwell::qwen4;
    using namespace blackwell::qwen4::pair_detail;
    auto* w = reinterpret_cast<Workspace*>(scratch);
    compact_selection<<<op.tokens,256,0,stream>>>(op,w->tc.selection);
    if (cudaPeekAtLastError() != cudaSuccess) return;
    cross_merge<<<(op.tokens+1)/2,256,0,stream>>>(op,w);
    if (cudaPeekAtLastError() != cudaSuccess) return;
    constexpr int slice = tc_attention::slice;
    for (int start = 0; start < op.tokens; start += slice) {
        const int n = op.tokens-start < slice ? op.tokens-start : slice;
        cross_qk<<<dim3(splits,2,(n+1)/2),256,0,stream>>>(op,w,start);
        if (cudaPeekAtLastError() != cudaSuccess) return;
        tc_attention::tensor_normalize<<<dim3(16,n),256,0,stream>>>(&w->tc,start);
        if (cudaPeekAtLastError() != cudaSuccess) return;
        cross_pv<<<dim3(2,(n+1)/2),256,0,stream>>>(op,w,start);
        if (cudaPeekAtLastError() != cudaSuccess) return;
    }
}

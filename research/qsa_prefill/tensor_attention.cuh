#pragma once
#include <mma.h>

// Standalone research TU after compact.cuh. Both paths deliberately test
// changed FP32 reduction trees and are ineligible for automatic dispatch.
// The hybrid changes QK alone. The second version also changes PV.
namespace blackwell::qwen4::tc_attention {
namespace w = nvcuda::wmma;
using B = __nv_bfloat16;
using Row = const B*;
using A = w::fragment<w::matrix_a,8,32,16,B,w::row_major>;
using Acc = w::fragment<w::accumulator,8,32,16,float>;
constexpr int stride = 2080;  // 2051 rounded up for 32-column QK
constexpr int slice = 32;
constexpr int warps = 4;

// The caller leases all row payloads and this 32-byte aligned workspace
// until completion. Reuse the same rounded-dot/probability plane between
// consecutive 32-query slices on the caller's stream.
struct alignas(32) Workspace {
    CompactRow selection[64];
    Row positions[64][stride];
    B plane[slice][16][stride];
};
static_assert(sizeof(Workspace) == 3752960);

__global__ void tensor_addresses(PagedAttention op, Workspace* work) {
    const int row = blockIdx.x;
    const auto& selection = work->selection[row];
    const int count = selection.offsets[256];
    if (count == 0xffff) return;
    for (int i = threadIdx.x; i < count; i += blockDim.x) {
        const int id = selection.ids[i], page = id / op.page_rows;
        const auto* payload = static_cast<Row>(op.pages.data[page].data);
        work->positions[row][i] = payload + (id - page*op.page_rows)*1024;
    }
}

// Eight adjacent BF16 elements per lane. Valid pages need only BF16
// alignment, so a valid unaligned page is loaded elementwise.
__device__ inline void gather8(B* dst, Row src, int element) {
    if (!src) {
        *reinterpret_cast<uint4*>(dst) = make_uint4(0,0,0,0);
    } else if ((reinterpret_cast<uintptr_t>(src) & 15u) == 0) {
        *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src + element);
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) dst[i] = src[element+i];
    }
}

// One warp computes all eight query heads against 32 selected rows.
// Gather 64 consecutive K elements per row into the column-major B view.
// Projected Q is already on the native BF16 grid.
__global__ void tensor_qk(PagedAttention op, Workspace* work, int start) {
    const int local = blockIdx.z, row = start+local, kv = blockIdx.y;
    const int warp = threadIdx.x/32, lane = threadIdx.x%32;
    const int first = blockIdx.x*warps*32;
    const int count = work->selection[row].offsets[256];
    if (count == 0xffff || first >= count) return;
    __shared__ __align__(32) B query[8*256];
    __shared__ __align__(32) B keys[warps][32*64];
    __shared__ __align__(32) float result[warps][8*32];
    for (int i = threadIdx.x; i < 8*256; i += warps*32)
        query[i] = __float2bfloat16_rn(op.q.data[(row*16+kv*8)*256+i]);
    __syncthreads();
    const int column = first + warp*32;
    if (column >= count) return;
    Row rows[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int j = column + i*4 + lane/8;
        rows[i] = j < count ? work->positions[row][j] : nullptr;
    }
    Acc acc;
    w::fill_fragment(acc,0.f);
    #pragma unroll
    for (int k = 0; k < 256; k += 64) {
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            gather8(keys[warp]+i*256+lane*8,rows[i],kv*256+k+(lane%8)*8);
        __syncwarp();
        #pragma unroll
        for (int j = 0; j < 64; j += 16) {
            A a;
            w::fragment<w::matrix_b,8,32,16,B,w::col_major> b;
            w::load_matrix_sync(a,query+k+j,256);
            w::load_matrix_sync(b,keys[warp]+j,64);
            w::mma_sync(acc,a,b,acc);
        }
        __syncwarp();
    }
    w::store_matrix_sync(result[warp],acc,32,w::mem_row_major);
    __syncwarp();
    #pragma unroll
    for (int h = 0; h < 8; ++h)
        work->plane[local][kv*8+h][column+lane] =
            __float2bfloat16_rn(result[warp][h*32+lane]);
}

// Preserve the physical-residue ownership and CUB reduction of the
// pointer reference. Only selected ranks participate in normalization.
// Store BF16 probabilities at the native post-division boundary.
__global__ void tensor_normalize(Workspace* work, int start) {
    const int local = blockIdx.y, d = threadIdx.x;
    const auto& selection = work->selection[start+local];
    const int count = selection.offsets[256];
    if (count == 0xffff) return;
    const int first = selection.offsets[d], end = selection.offsets[d+1];
    B* plane = work->plane[local][blockIdx.x];
    using Reduce = cub::BlockReduce<float,256>;
    __shared__ typename Reduce::TempStorage storage;
    __shared__ unsigned short ranks[2051];
    __shared__ float weight[2051], peak, denominator;
    for (int i = d; i < count; i += 256) {
        ranks[i] = selection.ranks[i];
        weight[i] = __bfloat162float(plane[i])/16.f;
    }
    __syncthreads();
    float high = -CUDART_INF_F;
    for (int j = first; j < end; ++j) high = fmaxf(high,weight[ranks[j]]);
    high = Reduce(storage).Reduce(high,Maximum{});
    if (d == 0) peak = high;
    __syncthreads();
    float sum = 0;
    for (int j = first; j < end; ++j) {
        const int i = ranks[j];
        weight[i] = weight[i] == -CUDART_INF_F ? 0.f : expf(weight[i]-peak);
        sum += weight[i];
    }
    sum = Reduce(storage).Sum(sum);
    if (d == 0) denominator = sum;
    __syncthreads();
    for (int i = d; i < (count+15)/16*16; i += 256)
        plane[i] = __float2bfloat16_rn(i < count && denominator > 0
                                     ? __fdiv_rn(weight[i],denominator) : 0.f);
}

__device__ inline void emit(PagedAttention op, int at, float value) {
    const float g = bf16(__frcp_rn(1.f+expf(-op.gate.data[at])));
    op.output.data[at] = bf16(bf16(value)*g);
}

// Staged hybrid control. Preserve the reference's serial physical V order.
__global__ void hybrid_pv(PagedAttention op, const Workspace* work, int start) {
    const int local = blockIdx.y, row = start+local, h = blockIdx.x, d = threadIdx.x;
    const int count = work->selection[row].offsets[256];
    if (count == 0xffff) return;
    __shared__ Row ptr[2051];
    __shared__ float weights[2051];
    for (int i = d; i < count; i += 256) {
        ptr[i] = work->positions[row][i];
        weights[i] = __bfloat162float(work->plane[local][h][i]);
    }
    __syncthreads();
    float acc = 0;
    for (int i = 0; i < count; ++i)
        if (weights[i] != 0.f) acc += weights[i]*__bfloat162float(ptr[i][512+(h/8)*256+d]);
    emit(op,(row*16+h)*256+d,acc);
}

// Warp accumulators stay in registers over all compact 16-row K tiles.
// Each valid V element is fetched once for its eight query heads.
__global__ void tensor_pv(PagedAttention op, const Workspace* work, int start) {
    const int local = blockIdx.z, row = start+local, kv = blockIdx.y;
    const int warp = threadIdx.x/32, lane = threadIdx.x%32;
    const int first = (blockIdx.x*warps+warp)*32;
    const int count = work->selection[row].offsets[256];
    if (count == 0xffff) return;
    __shared__ __align__(32) B values[warps][16*32];
    __shared__ __align__(32) float result[warps][8*32];
    Acc acc;
    w::fill_fragment(acc,0.f);
    for (int k = 0; k < count; k += 16) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int j = k+i*8+lane/4;
            const Row src = j < count ? work->positions[row][j] : nullptr;
            gather8(values[warp]+i*256+lane*8,src,512+kv*256+first+(lane%4)*8);
        }
        __syncwarp();
        A a;
        w::fragment<w::matrix_b,8,32,16,B,w::row_major> b;
        w::load_matrix_sync(a,work->plane[local][kv*8]+k,stride);
        w::load_matrix_sync(b,values[warp],32);
        w::mma_sync(acc,a,b,acc);
        __syncwarp();
    }
    w::store_matrix_sync(result[warp],acc,32,w::mem_row_major);
    __syncwarp();
    #pragma unroll
    for (int h = 0; h < 8; ++h)
        emit(op,(row*16+kv*8+h)*256+first+lane,result[warp][h*32+lane]);
}
} // namespace blackwell::qwen4::tc_attention

// Same private geometry and status contract as pointed. Requires a 32-byte
// aligned 3752960-byte disjoint workspace. No implicit fallback.
void tensor_attention(blackwell::qwen4::PagedAttention op, float* scratch,
                      cudaStream_t stream, bool use_tensor_pv) {
    using namespace blackwell::qwen4::tc_attention;
    auto* work = reinterpret_cast<Workspace*>(scratch);
    blackwell::qwen4::compact_selection<<<op.tokens,256,0,stream>>>(op,work->selection);
    if (cudaPeekAtLastError() != cudaSuccess) return;
    tensor_addresses<<<op.tokens,256,0,stream>>>(op,work);
    if (cudaPeekAtLastError() != cudaSuccess) return;
    for (int start = 0; start < op.tokens; start += slice) {
        const int n = op.tokens-start < slice ? op.tokens-start : slice;
        constexpr int tiles = (stride+warps*32-1)/(warps*32);
        tensor_qk<<<dim3(tiles,2,n),warps*32,0,stream>>>(op,work,start);
        if (cudaPeekAtLastError() != cudaSuccess) return;
        tensor_normalize<<<dim3(16,n),256,0,stream>>>(work,start);
        if (cudaPeekAtLastError() != cudaSuccess) return;
        if (use_tensor_pv)
            tensor_pv<<<dim3(8/warps,2,n),warps*32,0,stream>>>(op,work,start);
        else
            hybrid_pv<<<dim3(16,n),256,0,stream>>>(op,work,start);
        if (cudaPeekAtLastError() != cudaSuccess) return;
    }
}

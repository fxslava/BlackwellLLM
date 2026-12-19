#pragma once
#include "tensor_attention.cuh"
#include <cuda_pipeline_primitives.h>

// One query, one KV head and all eight Q heads. Independent bounds for
// changing the QK tree, the PV tree or both. No automatic dispatch.
namespace blackwell::qwen4::transpose_detail {
using tc_attention::B;
using tc_attention::Row;
using tc_attention::Workspace;
constexpr int qwarps = 4;
constexpr int vwarps = 2;

// The explicitly requested 16x8x16 instruction. A lane owns rows g and
// g+8 of A, column g of B, and columns 2*t,2*t+1 of both output rows.
// Each 32-bit operand holds two consecutive BF16 reduction elements.
struct Acc {
    float x[4];
    __device__ __forceinline__ void add(unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                        unsigned b0, unsigned b1) {
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(x[0]), "+f"(x[1]), "+f"(x[2]), "+f"(x[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }
};

__device__ __forceinline__ unsigned pair(B a, B b) {
    return unsigned(__bfloat16_as_ushort(a)) | (unsigned(__bfloat16_as_ushort(b)) << 16);
}

// Shared pitch = 36 words. Consecutive QK row groups then start four
// banks apart. Each warp has two private slots with no block-level waits.
struct alignas(16) Tile {
    B data[16][72];
    __device__ __forceinline__ void stage(const Row* addresses, int rows, int element) {
        const int lane = threadIdx.x % 32;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = lane/8 + 4*i, c = 8*(lane%8);
            const Row src = r < rows ? addresses[r] : nullptr;
            if (src && (reinterpret_cast<uintptr_t>(src) & 15u) == 0) {
                __pipeline_memcpy_async(data[r]+c, src+element+c, 16);
            } else {
                // Legal BF16 pages need only two-byte alignment. Padding
                // reads no descriptor or KV row outside the active set.
                tc_attention::gather8(data[r]+c, src, element+c);
            }
        }
        __syncwarp();
        __pipeline_commit();
    }
    __device__ __forceinline__ unsigned along(int row, int d) const {
        return *reinterpret_cast<const unsigned*>(data[row]+d);
    }
    __device__ __forceinline__ unsigned across(int row, int d) const {
        return pair(data[row][d], data[row+1][d]);
    }
};

__global__ void transposed_qk(PagedAttention op, Workspace* work, int start) {
    const int local = blockIdx.z, row = start+local, kv = blockIdx.y;
    const int warp = threadIdx.x/32, lane = threadIdx.x%32, g = lane/4, t = lane%4;
    const int first = (blockIdx.x*qwarps+warp)*16;
    const int count = work->selection[row].offsets[256];
    if (count == 0xffff || first >= count) return;
    const Row* rows = work->positions[row]+first;
    __shared__ Tile smem[qwarps][2];
    Tile* stage = smem[warp];
    stage[0].stage(rows,count-first,kv*256);
    Acc score{};
    const float* query = op.q.data + (row*16+kv*8+g)*256 + 2*t;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (k < 3) stage[(k+1)%2].stage(rows,count-first,kv*256+(k+1)*64);
        __pipeline_wait_prior(k < 3 ? 1 : 0);
        __syncwarp();
        const Tile& keys = stage[k%2];
        #pragma unroll
        for (int j = 0; j < 64; j += 16) {
            const float* q = query + k*64+j;
            const unsigned b0 = pair(__float2bfloat16_rn(q[0]), __float2bfloat16_rn(q[1]));
            const unsigned b1 = pair(__float2bfloat16_rn(q[8]), __float2bfloat16_rn(q[9]));
            const int d = j+2*t;
            score.add(keys.along(g,d),keys.along(g+8,d),
                      keys.along(g,d+8),keys.along(g+8,d+8),b0,b1);
        }
        __syncwarp();
    }
    // Write directly to the shared comparison harness' head-major plane.
    // The global normalization ignores positions beyond count.
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        work->plane[local][kv*8+2*t+j%2][first+g+(j/2)*8] = __float2bfloat16_rn(score.x[j]);
}

// Control for isolating PV. Preserve the pointer kernel's per-lane
// physical QK reduction, including score rounding before scaling.
__global__ void ordered_qk(PagedAttention op, Workspace* work, int start) {
    const int local = blockIdx.z, row = start+local, kv = blockIdx.y;
    const int i = blockIdx.x*8+threadIdx.x/32, lane = threadIdx.x%32;
    const int count = work->selection[row].offsets[256];
    if (count == 0xffff || i >= count) return;
    Row key = work->positions[row][i] + kv*256;
    float k[8];
    #pragma unroll
    for (int j=0; j<8; ++j) k[j] = __bfloat162float(key[lane+j*32]);
    for (int h = kv*8; h < kv*8+8; ++h) {
        const float* q = op.q.data + (row*16+h)*256;
        float dot = 0;
        #pragma unroll
        for (int j=0; j<8; ++j) dot += q[lane+j*32]*k[j];
        for (int delta=16; delta; delta/=2) dot += __shfl_down_sync(0xffffffffu,dot,delta);
        if (!lane) work->plane[local][h][i] = __float2bfloat16_rn(dot);
    }
}

__global__ void transposed_pv(PagedAttention op, const Workspace* work, int start) {
    const int local = blockIdx.z, row = start+local, kv = blockIdx.y;
    const int warp = threadIdx.x/32, lane = threadIdx.x%32, g = lane/4, t = lane%4;
    const int first = (blockIdx.x*vwarps+warp)*64;
    const int count = work->selection[row].offsets[256];
    if (count == 0xffff) return;
    const Row* rows = work->positions[row];
    const B* probability = work->plane[local][kv*8+g] + 2*t;
    const int element = 512+kv*256+first;
    __shared__ Tile smem[vwarps][2];
    Tile* stage = smem[warp];
    Acc output[4]{};
    if (count) stage[0].stage(rows,count,element);
    for (int i = 0; i < count; i += 16) {
        const int slot = (i/16)%2;
        const bool more = i+16 < count;
        if (more) stage[1-slot].stage(rows+i+16,count-i-16,element);
        __pipeline_wait_prior(more ? 1 : 0);
        __syncwarp();
        // V is still stored as [token,channel]. Pair adjacent tokens
        // inside A fragments without materializing a V transpose.
        const Tile& v = stage[slot];
        const B* p = probability+i;
        const unsigned b0 = pair(p[0],p[1]), b1 = pair(p[8],p[9]);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int d = j*16+g;
            output[j].add(v.across(2*t,d),v.across(2*t,d+8),
                          v.across(2*t+8,d),v.across(2*t+8,d+8),b0,b1);
        }
        __syncwarp();
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int h = kv*8 + 2*t + i%2;
            const int d = first + j*16 + g + (i/2)*8;
            tc_attention::emit(op,(row*16+h)*256+d,output[j].x[i]);
        }
    }
}
} // namespace blackwell::qwen4::transpose_detail

// Caller supplies the same validated views and leased workspace as
// tensor_attention. Mode bits 1 and 2 enable transposed QK and PV.
void transposed(blackwell::qwen4::PagedAttention op, float* scratch,
                cudaStream_t stream, int mode) {
    using namespace blackwell::qwen4::transpose_detail;
    namespace tc = blackwell::qwen4::tc_attention;
    if (mode < 1 || mode > 3) {
        cudaMemsetAsync(op.invalid.data,1,sizeof(int),stream);
        return;
    }
    auto* work = reinterpret_cast<Workspace*>(scratch);
    blackwell::qwen4::compact_selection<<<op.tokens,256,0,stream>>>(op,work->selection);
    if (cudaPeekAtLastError() != cudaSuccess) return;
    tc::tensor_addresses<<<op.tokens,256,0,stream>>>(op,work);
    if (cudaPeekAtLastError() != cudaSuccess) return;
    for (int start = 0; start < op.tokens; start += tc::slice) {
        const int n = op.tokens-start < tc::slice ? op.tokens-start : tc::slice;
        if (mode & 1)
            transposed_qk<<<dim3((2051+16*qwarps-1)/(16*qwarps),2,n),qwarps*32,0,stream>>>(op,work,start);
        else
            ordered_qk<<<dim3((2051+7)/8,2,n),256,0,stream>>>(op,work,start);
        if (cudaPeekAtLastError() != cudaSuccess) return;
        tc::tensor_normalize<<<dim3(16,n),256,0,stream>>>(work,start);
        if (cudaPeekAtLastError() != cudaSuccess) return;
        if (mode & 2)
            transposed_pv<<<dim3(4/vwarps,2,n),vwarps*32,0,stream>>>(op,work,start);
        else
            tc::hybrid_pv<<<dim3(16,n),256,0,stream>>>(op,work,start);
        if (cudaPeekAtLastError() != cudaSuccess) return;
    }
}

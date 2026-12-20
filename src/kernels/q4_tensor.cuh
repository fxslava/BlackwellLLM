#pragma once
#include <cuda_pipeline_primitives.h>

// Included after compact_selection. BF16 m16n8k16 instructions change the
// accumulation tree, so this backend requires explicit opt-in. The native
// selector and BF16 rounding boundaries remain shared with reference QSA.
namespace blackwell::qwen4::tensor_detail {
using B = __nv_bfloat16;
using Row = const B*;
constexpr int qwarps = 4;
constexpr int vwarps = 2;
constexpr int slice = 32;
struct Plane { B head[16][2064]; };
static_assert(sizeof(Plane) == 66048);

// Each lane resolves its four rows once, then reuses them across all 256
// channels. No position-pointer buffer or preprocessing dispatch is needed.
struct Gather {
    Row address[4];
    __device__ void resolve(const PagedAttention& op, const CompactRow& ids, int start, int count) {
        #pragma unroll
        for (int i=0; i<4; ++i) {
            const int j = start+(threadIdx.x%32)/8+4*i;
            address[i] = j<count ? intra_row(op,ids.ids[j],0) : nullptr;
        }
    }
};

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
    __device__ __forceinline__ void stage(const Gather& rows, int element) {
        const int lane = threadIdx.x % 32;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = lane/8 + 4*i, c = 8*(lane%8);
            const Row src = rows.address[i];
            if (src && (reinterpret_cast<uintptr_t>(src) & 15u) == 0) {
                __pipeline_memcpy_async(data[r]+c, src+element+c, 16);
            } else {
                // Legal BF16 pages need only two-byte alignment. Padding
                // reads no descriptor or KV row outside the active set.
                gather8(data[r]+c, src, element+c);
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

__global__ void qk(PagedAttention op, const CompactRow* selection, Plane* scores, int start) {
    const int local = blockIdx.z, row = start+local, kv = blockIdx.y;
    const int warp = threadIdx.x/32, lane = threadIdx.x%32, g = lane/4, t = lane%4;
    const int first = (blockIdx.x*qwarps+warp)*16;
    const int count = selection[row].offsets[256];
    if (count == 0xffff || first >= count) return;
    Gather rows;
    rows.resolve(op,selection[row],first,count);
    __shared__ Tile smem[qwarps][2];
    Tile* stage = smem[warp];
    stage[0].stage(rows,kv*256);
    Acc score{};
    const float* query = op.q.data + (row*16+kv*8+g)*256 + 2*t;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (k < 3) stage[(k+1)%2].stage(rows,kv*256+(k+1)*64);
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
    // Write directly to the compact head-major plane.
    // The global normalization ignores positions beyond count.
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        scores[local].head[kv*8+2*t+j%2][first+g+(j/2)*8] = __float2bfloat16_rn(score.x[j]);
}

// Preserve the physical-residue ownership and CUB reduction of the
// pointer reference. Only selected ranks participate in normalization.
// Store BF16 probabilities at the native post-division boundary.
__global__ void normalize(const CompactRow* rows, Plane* scores, int start) {
    const int local = blockIdx.y, d = threadIdx.x;
    const auto& selection = rows[start+local];
    const int count = selection.offsets[256];
    if (count == 0xffff) return;
    const int first = selection.offsets[d], end = selection.offsets[d+1];
    B* plane = scores[local].head[blockIdx.x];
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

__global__ void pv(PagedAttention op, const CompactRow* selection, const Plane* scores, int start) {
    const int local = blockIdx.z, row = start+local, kv = blockIdx.y;
    const int warp = threadIdx.x/32, lane = threadIdx.x%32, g = lane/4, t = lane%4;
    const int first = (blockIdx.x*vwarps+warp)*64;
    const int count = selection[row].offsets[256];
    if (count == 0xffff) return;
    Gather rows;
    const B* probability = scores[local].head[kv*8+g] + 2*t;
    const int element = 512+kv*256+first;
    __shared__ Tile smem[vwarps][2];
    Tile* stage = smem[warp];
    Acc output[4]{};
    if (count) {
        rows.resolve(op,selection[row],0,count);
        stage[0].stage(rows,element);
    }
    for (int i = 0; i < count; i += 16) {
        const int slot = (i/16)%2;
        const bool more = i+16 < count;
        if (more) {
            rows.resolve(op,selection[row],i+16,count);
            stage[1-slot].stage(rows,element);
        }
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
            emit(op,(row*16+h)*256+d,output[j].x[i]);
        }
    }
}
} // namespace blackwell::qwen4::tensor_detail

// Scratch is leased on the execution stream like intra(). The plane spans
// only selected ranks and is recycled after each group of 32 queries.
void tensor_prefill(blackwell::qwen4::PagedAttention op, float* scratch, cudaStream_t stream) {
    using namespace blackwell::qwen4::tensor_detail;
    auto* rows = reinterpret_cast<blackwell::qwen4::CompactRow*>(scratch);
    auto* scores = reinterpret_cast<Plane*>(rows+op.tokens);
    blackwell::qwen4::compact_selection<<<op.tokens,256,0,stream>>>(op,rows);
    if (cudaPeekAtLastError() != cudaSuccess) return;
    for (int start = 0; start < op.tokens; start += slice) {
        const int n = op.tokens-start < slice ? op.tokens-start : slice;
        const int support = op.start+start+n < 2051 ? op.start+start+n : 2051;
        const int tiles = (support+16*qwarps-1)/(16*qwarps);
        qk<<<dim3(tiles,2,n),qwarps*32,0,stream>>>(op,rows,scores,start);
        if (cudaPeekAtLastError() != cudaSuccess) return;
        normalize<<<dim3(16,n),256,0,stream>>>(rows,scores,start);
        if (cudaPeekAtLastError() != cudaSuccess) return;
        pv<<<dim3(4/vwarps,2,n),vwarps*32,0,stream>>>(op,rows,scores,start);
        if (cudaPeekAtLastError() != cudaSuccess) return;
    }
}

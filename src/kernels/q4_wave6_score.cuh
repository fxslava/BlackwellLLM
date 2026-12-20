#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cuda_pipeline_primitives.h>
#include <math_constants.h>

// Isolated operator study. Native Q and K are widened BF16. Packing recovers
// those bits, whereas MMA changes dot association. Never substitute this
// score for the strict selector input without a proven refinement step.
namespace blackwell::qwen4::wave6 {
namespace score_impl {
using B = __nv_bfloat16;

static __global__ void pack_bf16(const float* src, B* dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16_rn(src[i]);
}

// Each row contains sixteen 16-byte segments. XOR permutes the low three
// segment bits so that ldmatrix can visit eight rows without bank conflicts.
__device__ __forceinline__ int offset(int row, int segment) {
    return row * 128 + (segment ^ (row & 7)) * 8;
}

template<int Rows>
__device__ __forceinline__ void stage(B* dst, const B* src, int first, int live) {
    #pragma unroll
    for (int i = threadIdx.x; i < Rows * 16; i += 256) {
        const int row = first + i / 16;
        const int col = i % 16;
        // Never reference incomplete pooled keys, including on partial tiles.
        __pipeline_memcpy_async(dst + offset(i / 16, col),
            row < live ? src + row * 128 + col * 8 : src, 16, row < live ? 0 : 16);
    }
}

__device__ __forceinline__ uint4 load_a(const B* src, int row, int k, int lane) {
    const auto addr = __cvta_generic_to_shared(src + offset(row + lane % 16, 2*k + lane/16));
    uint4 a;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w) : "r"(unsigned(addr)));
    return a;
}

__device__ __forceinline__ uint2 load_b(const B* src, int row, int k, int lane) {
    const auto addr = __cvta_generic_to_shared(src + offset(row + lane % 8, 2*k + (lane/8)%2));
    uint2 b;
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
        : "=r"(b.x), "=r"(b.y) : "r"(unsigned(addr)));
    return b;
}

__device__ __forceinline__ void mma(float4& c, uint4 a, uint2 b) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c.x), "+f"(c.y), "+f"(c.z), "+f"(c.w)
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
}

// M = 64 pooled keys, N = 32 queries x 4 heads. Each warp covers 32 x 32.
// Adjacent lanes hold the two head pairs for one query and grouped key.
static __global__ void score_mma(const B* q, const B* k, float* scores,
                                 int start, int tokens, int stride) {
    __shared__ __align__(16) unsigned short storage[192*128];
    B* keys = reinterpret_cast<B*>(storage);
    B* queries = keys + 64*128;
    const int first = blockIdx.x * 64;
    const int row0 = blockIdx.y * 32;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int m = (warp % 2) * 32, n = (warp / 2) * 32;
    stage<64>(keys, k, first, (start + tokens) / 4);
    stage<128>(queries, q, row0 * 4, tokens * 4);
    __pipeline_commit();
    __pipeline_wait_prior(0);
    __syncthreads();

    float4 accum[2][4] = {};
    #pragma unroll
    for (int d = 0; d < 8; ++d) {
        uint4 a[2];
        #pragma unroll
        for (int i = 0; i < 2; ++i) a[i] = load_a(keys, m + i*16, d, lane);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint2 b = load_b(queries, n + j*8, d, lane);
            #pragma unroll
            for (int i = 0; i < 2; ++i) mma(accum[i][j], a[i], b);
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int row = row0 + n/4 + j*2 + (lane%4)/2;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            float4 c = accum[i][j];
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int group = first + m + i*16 + h*8 + lane/4;
                const float a = fmaxf(0.f, h ? c.z : c.x);
                const float b = fmaxf(0.f, h ? c.w : c.y);
                const float c2 = __shfl_xor_sync(0xffffffffu, a, 1);
                const float c3 = __shfl_xor_sync(0xffffffffu, b, 1);
                if (!(lane & 1) && group < stride && row < tokens)
                    scores[row*stride + group] = group < (start+row+1)/4
                        ? (((a+b)+c2)+c3)*0.08838834764831844f : -CUDART_INF_F;
            }
        }
    }
}
} // namespace score_impl

// Disjoint, live device views. Pack only newly formed groups after rotation.
[[nodiscard]] inline cudaError_t pack(const float* src, __nv_bfloat16* dst, int elements,
                                     cudaStream_t stream = nullptr) noexcept {
    if (!src || !dst || elements < 1 || elements > 262144*128) return cudaErrorInvalidValue;
    score_impl::pack_bf16<<<(elements+255)/256,256,0,stream>>>(src, dst, elements);
    return cudaGetLastError();
}

// Packed, 16-byte aligned Q[tokens,4,128], K[capacity/4,128] and disjoint
// FP32 scores[tokens,capacity/4]. No tensor larger than this slice is needed.
[[nodiscard]] inline cudaError_t score(const __nv_bfloat16* queries, const __nv_bfloat16* keys,
                                      float* scores, int start, int tokens, int capacity,
                                      cudaStream_t stream = nullptr) noexcept {
    if (!queries || !keys || !scores || (reinterpret_cast<uintptr_t>(queries) & 15u) ||
        (reinterpret_cast<uintptr_t>(keys) & 15u) || start < 0 || tokens < 1 || tokens > 64 ||
        capacity < 4 || capacity > 1048576 || start > capacity - tokens)
        return cudaErrorInvalidValue;
    const dim3 grid((capacity/4+63)/64, (tokens+31)/32);
    score_impl::score_mma<<<grid,256,0,stream>>>(queries, keys, scores, start, tokens, capacity/4);
    return cudaGetLastError();
}
} // namespace blackwell::qwen4::wave6

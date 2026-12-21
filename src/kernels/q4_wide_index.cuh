#pragma once
#include "q4_wide.h"
#include "q4_score.cuh"
#include "q4_long_index.cuh"
#include "q4_radix_index.cuh"

namespace blackwell::qwen4 {
cudaError_t connected_qk(float* data, const __nv_bfloat16* norm, int heads, int position, int rows) {
    if (!data || !norm || (heads != 2 && heads != 16) || position < 0 ||
        rows < 1 || rows > 64 || position > 1048576 - rows) return cudaErrorInvalidValue;
    launch_grouped_rmsnorm_fp32(data,data,norm,heads*rows,1,256,1e-6f,nullptr,true);
    if (auto e = cudaGetLastError(); e != cudaSuccess) return e;
    index_rope<<<dim3(heads,rows),32>>>(data,position,1,256,true);
    return cudaGetLastError();
}

cudaError_t connected_indexer(Indexer op, bool tiled) {
#ifndef BLACKWELL_QSA_RESEARCH
    if (!tiled) return cudaErrorInvalidValue;
#endif
    if (op.capacity < 4 || op.capacity > 1048576 || op.start < 0 ||
        op.tokens < 1 || op.tokens > 64 || op.start > op.capacity-op.tokens)
        return cudaErrorInvalidValue;
    {
        QSA_RANGE("QSA.index_prepare");
        if (auto e = prepare_indexer(op,nullptr,true); e != cudaSuccess) return e;
    }
    {
        QSA_RANGE("QSA.score");
        if (tiled) tiled_score(op,nullptr);
        else group_scores<<<dim3(op.capacity/4,op.tokens),32>>>(op);
        if (auto e = cudaGetLastError(); e != cudaSuccess) return e;
    }
    {
        QSA_RANGE("QSA.select");
        if (op.capacity <= 4096) select_groups<<<op.tokens,256>>>(op);
        else if (op.start >= 4096) select_groups_radix<<<op.tokens,256>>>(op);
        else select_groups_long<<<op.tokens,256>>>(op);
        return cudaGetLastError();
    }
}

namespace {
// Four independent projections use the same normalized input. Preserve
// half_gemv_warp_kernel lane assignments, accumulation, shuffle tree and
// rounding. A Q/G head's two 256-row halves go straight to their consumers.
__global__ void qsa_project(const float* __restrict__ x, const __nv_bfloat16* qg_weight,
        const __nv_bfloat16* k_weight, const __nv_bfloat16* v_weight, const __nv_bfloat16* index_weight,
        float* q, float* gate, float* k, float* v, float* index) {
    constexpr int width = 2048;
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int lane = threadIdx.x % 32;
    const auto* w = row < 8192 ? qg_weight + row * width :
                    row < 8704 ? k_weight + (row - 8192) * width :
                    row < 9216 ? v_weight + (row - 8704) * width :
                                 index_weight + (row - 9216) * width;
    float dot = 0.f;
    #pragma unroll 16
    for (int j = lane; j < width; j += 32)
        dot += __bfloat162float(w[j]) * x[j];
    #pragma unroll
    for (int offset = 16; offset; offset /= 2)
        dot += __shfl_down_sync(0xffffffffu, dot, offset);
    if (!lane) {
        const float value = bf16(dot);
        if (row < 8192) {
            float* dst = (row & 256) ? gate : q;
            dst[(row / 512) * 256 + row % 256] = value;
        } else if (row < 8704) k[row - 8192] = value;
        else if (row < 9216) v[row - 8704] = value;
        else index[row - 9216] = value;
    }
}
} // namespace

cudaError_t decode_projections(const float* x, const __nv_bfloat16* qg_weight,
        const __nv_bfloat16* k_weight, const __nv_bfloat16* v_weight, const __nv_bfloat16* index_weight,
        float* q, float* gate, float* k, float* v, float* index, cudaStream_t stream) {
    qsa_project<<<(8192+512+512+640)/8,256,0,stream>>>(
        x,qg_weight,k_weight,v_weight,index_weight,q,gate,k,v,index);
    return cudaGetLastError();
}

cudaError_t decode_qk(float* data, const __nv_bfloat16* norm, int heads,
                      const int* position, cudaStream_t stream) {
    launch_grouped_rmsnorm_fp32(data,data,norm,heads,1,256,1e-6f,stream,true);
    if (auto e = cudaGetLastError(); e != cudaSuccess) return e;
    index_rope<true><<<heads,32,0,stream>>>(data,0,1,256,true,position);
    return cudaGetLastError();
}

cudaError_t decode_indexer(Indexer op, const int* position, bool pool, bool radix, cudaStream_t stream) {
    if (!position || op.tokens != 1 || op.capacity < 4 || op.capacity > 1048576 ||
        (radix && op.capacity <= 4096)) return cudaErrorInvalidValue;
    auto* q = op.queries.data;
    if (pool) {
        // Rebase the just-completed group to [0,4). The three previous
        // rows are always in tail and the fourth is the current projection.
        Indexer local = op;
        local.start = 3;
        local.keys = {q,128};
        pool_keys<<<1,128,0,stream>>>(local,true);
        if (auto e = cudaGetLastError(); e != cudaSuccess) return e;
        launch_grouped_rmsnorm_fp32(q,q,op.k_norm.data,1,1,128,1e-6f,stream,true);
        if (auto e = cudaGetLastError(); e != cudaSuccess) return e;
        index_rope<true,true><<<1,32,0,stream>>>(q,0,4,128,true,position,op.keys.data);
        if (auto e = cudaGetLastError(); e != cudaSuccess) return e;
    }
    split_rows<true><<<1,128,0,stream>>>(op,position);
    if (auto e = cudaGetLastError(); e != cudaSuccess) return e;
    launch_grouped_rmsnorm_fp32(q,q,op.q_norm.data,4,1,128,1e-6f,stream,true);
    if (auto e = cudaGetLastError(); e != cudaSuccess) return e;
    index_rope<true><<<4,32,0,stream>>>(q,0,1,128,true,position);
    if (auto e = cudaGetLastError(); e != cudaSuccess) return e;

    if (op.capacity <= 4096) {
        group_scores<true><<<op.capacity/4,32,0,stream>>>(op,position);
        if (auto e = cudaGetLastError(); e != cudaSuccess) return e;
        select_groups<true><<<1,256,0,stream>>>(op,position);
    } else {
        constexpr int tile = score_detail::groups;
        const int extent = radix ? op.capacity/4 : 1024;
        score_detail::score_tile<true><<<(extent+tile-1)/tile,score_detail::rows*32,0,stream>>>(op,position);
        if (auto e = cudaGetLastError(); e != cudaSuccess) return e;
        if (radix) select_groups_radix<true><<<1,256,0,stream>>>(op,position);
        else select_groups_long<true><<<1,256,0,stream>>>(op,position);
    }
    return cudaGetLastError();
}
} // namespace blackwell::qwen4

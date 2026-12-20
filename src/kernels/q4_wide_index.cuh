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
} // namespace blackwell::qwen4

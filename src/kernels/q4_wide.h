#pragma once
#include "q4_indexer.cuh"
#include "q4_paged_attention.cuh"

void pointed(blackwell::qwen4::PagedAttention, float*, cudaStream_t);
void intra(blackwell::qwen4::PagedAttention, float*, cudaStream_t);
void tensor_prefill(blackwell::qwen4::PagedAttention, float*, cudaStream_t);
namespace blackwell::qwen4 {
enum class QsaPath { normal, physical, pointer, intra_heads, tensor };
constexpr bool wide_prefill_path(QsaPath path) { return path==QsaPath::pointer || path==QsaPath::tensor; }
constexpr bool compact_path(QsaPath path) { return wide_prefill_path(path) || path==QsaPath::intra_heads; }
constexpr size_t attention_scratch(QsaPath path, size_t rows, size_t capacity) {
    if (!compact_path(path)) return capacity*16*sizeof(float);
    return 8720*rows + (path==QsaPath::tensor ? 66048*(rows<32 ? rows : 32) : 0);
}
cudaError_t connected_qk(float*, const __nv_bfloat16*, int heads, int position, int rows);
cudaError_t connected_indexer(Indexer, bool tiled);

// Internal single-query graph launchers. The owner validates position on
// the host before staging one immutable device word for the entire step.
// The selected graph must match pool=(p%4==3), radix=(p>=4096).
// Fixed BF16 matrices of width 2048 and heights 8192, 512, 512, 640.
// Disjoint FP32 result rows of lengths 4096, 4096, 512, 512 and 640.
cudaError_t decode_projections(const float* x, const __nv_bfloat16* qg_weight,
    const __nv_bfloat16* k_weight, const __nv_bfloat16* v_weight, const __nv_bfloat16* index_weight,
    float* q, float* gate, float* k, float* v, float* index, cudaStream_t stream);
cudaError_t decode_qk(float*, const __nv_bfloat16*, int heads, const int* position, cudaStream_t);
cudaError_t decode_indexer(Indexer, const int* position, bool pool, bool radix, cudaStream_t);
cudaError_t decode_append(const float* k, const float* v, __nv_bfloat16* ring, int rows,
                          const int* position, cudaStream_t);
cudaError_t decode_descriptors(kv::PageView* table, const kv::PageView* mapped,
                               const int* position, cudaStream_t);
void decode_pointed(PagedAttention, float* scratch, const int* position, cudaStream_t);
}

#ifdef BLACKWELL_QSA_RESEARCH
// NVTX includes Windows headers. Keep min/max macros out of consumers.
#pragma push_macro("NOMINMAX")
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <nvtx3/nvToolsExt.h>
#pragma pop_macro("NOMINMAX")
void physical(blackwell::qwen4::PagedAttention, float*, cudaStream_t);
namespace blackwell::qwen4 {
struct QsaRange {
    explicit QsaRange(const char* label) { nvtxRangePushA(label); }
    ~QsaRange() { nvtxRangePop(); }
};
}
#define QSA_JOIN_IMPL(a,b) a##b
#define QSA_JOIN(a,b) QSA_JOIN_IMPL(a,b)
#define QSA_RANGE(label) ::blackwell::qwen4::QsaRange QSA_JOIN(qsaScope,__COUNTER__)(label)
#else
#define QSA_RANGE(label) ((void)0)
#endif

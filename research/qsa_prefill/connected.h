#pragma once
#ifdef BLACKWELL_QSA_RESEARCH
#include "../../src/kernels/q4_indexer.cuh"
#include "../../src/kernels/q4_paged_attention.cuh"
// NVTX includes Windows headers. Keep min/max macros out of consumers.
#pragma push_macro("NOMINMAX")
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <nvtx3/nvToolsExt.h>
#pragma pop_macro("NOMINMAX")
void physical(blackwell::qwen4::PagedAttention, float*, cudaStream_t);
void pointed(blackwell::qwen4::PagedAttention, float*, cudaStream_t);
void intra(blackwell::qwen4::PagedAttention, float*, cudaStream_t);
namespace blackwell::qwen4 {
enum class QsaPath { normal, physical, pointer, intra_heads };
constexpr bool compact_path(QsaPath path) { return path==QsaPath::pointer || path==QsaPath::intra_heads; }
cudaError_t connected_qk(float*, const __nv_bfloat16*, int heads, int position, int rows);
cudaError_t connected_indexer(Indexer, bool tiled);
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

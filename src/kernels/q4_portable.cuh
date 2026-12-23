#pragma once
#include "q4_ple.cuh"
#include "q4_indexer.cuh"

// Internal arithmetic helpers for four-row NumPy replay and BF16 execution.
// The owning decoder supplies validated views and orders all operations
// on its legacy expert stream. No external runtime or reference data.
namespace blackwell::qwen4::portable {
using Bf = __nv_bfloat16;
void project(const Bf* w, const float* x, float* y, int n, int k);
void read(HcRead op);
void join(const float* x, const float* block, const float* injection, float* y);
void ple(Ple op);
void linear(const float* raw, const float* a, const float* b, const float* z,
            const float* conv, const float* dt, const float* log_a, const float* gamma,
            float* history, float* state, float* qkv, float* output);
void prepare(float* x, const Bf* w, int heads, int position);
void attend(SelectedAttention op, const float* gate);
// One native decode row, H=2048, inner=512. Writes rounded hidden and scalar.
void shared_projection(const Bf* gate, const Bf* up, const Bf* scalar_weight,
                       const float* x, float* mid, float* scalar, cudaStream_t stream);
void swiglu(const float* gate, const float* up, float* mid, bool expert, cudaStream_t stream = nullptr,
            bool native = false, int rows = 1);
void round_scores(float* scores, int rows = 1, cudaStream_t stream = nullptr);
void gather_rows(const float* x, float* packed, const int* ranks, int rows, cudaStream_t stream);
void scatter_rows(const float* down, float* routed, const float* scores, const int* ranks, int rows, cudaStream_t stream);
void scatter_bf16(const float* row, const int* rank, const float* scores, float* routed, cudaStream_t stream);
void scores(const float* logits, const int* ids, float* weights);
// Single GPU row. On the producer FIFO after every projection. In fused
// mode the routed sum stays in registers and result receives the merge.
// When resident_count is supplied, run once early for eight resident ranks
// and once late for the complement. Only the late node touches status.
void decode_residual(const float* down, const int* order, const float* scores, float* routed,
                     const int* early_error, int* invalid, float* shared, const float* scalar,
                     float* result, bool fused, cudaStream_t stream,
                     const int* resident_count = nullptr, bool early = false);
void finish(const float* routed, float* shared, const float* scalar, float* result, bool native = false, int rows = 1, cudaStream_t stream = nullptr);
} // namespace blackwell::qwen4::portable

#pragma once
#include "q4_ple.cuh"
#include "q4_indexer.cuh"

// Internal arithmetic policy for the four-row FP32 verification contract.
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
void swiglu(const float* gate, const float* up, float* mid, bool expert, cudaStream_t stream = nullptr);
void scores(const float* logits, const int* ids, float* weights);
void finish(const float* routed, float* shared, const float* scalar, float* result);
} // namespace blackwell::qwen4::portable

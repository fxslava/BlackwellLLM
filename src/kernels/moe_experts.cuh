#pragma once

#include <cstddef>

namespace blackwell::moe {

// Each route is a flattened index into [tokens,k]. A group contains exactly
// one route per selected token for the current expert.
void gather_rows(const float* normalized, const int* routes, size_t count,
                 size_t hidden, size_t k, float* packed);
void scatter_add(const float* packed, const int* routes, const float* scores,
                 size_t count, size_t hidden, size_t k, float* routed);

// Gate/up are either interleaved by row (stride = 2*width) or planar
// (stride = width). Both paths retain FP32 through the SiLU and multiply.
void expert_swiglu(const float* gate, const float* up, size_t stride,
                   size_t rows, size_t width, float* activated);

// Row-major E4M3, one scale per projection. Gate/up share a stacked GEMV.
void expert_e4m3_gemv(const void* weights, const float* scales, const float* x, float* y,
                      size_t rows, size_t outputs, size_t inputs, size_t projection_rows);

// Null logits mean an unconditional shared branch.
void finish_ffn(const float* routed, float* shared, const float* gate_logits,
                size_t rows, size_t hidden, float* residual);

} // namespace blackwell::moe

#pragma once
#include <cstddef>

namespace blackwell::dsv2 {

// Disjoint 16-byte aligned FP32 [rows,2048] buffers, 1..128 rows.
void add_residual_2048(float* residual, const float* projection, size_t rows);

} // namespace blackwell::dsv2

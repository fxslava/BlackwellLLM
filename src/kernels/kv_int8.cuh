#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace blackwell::kv {

// Token-major payload. Four 256-wide vectors in K0,K1,V0,V1 order.
// Codes are symmetric signed values in [-127,127]. A zero vector has scale 1.
struct Int8Row {
    signed char codes[1024];
    float scales[4];
};
static_assert(sizeof(Int8Row) == 1040);

// Borrow disjoint device spans of rows*1024 original values, rows destination
// records, and one status word until stream completion. Success only enqueues
// the work. Publish only after successful completion with *invalid == 0.
[[nodiscard]] cudaError_t launch_pack_int8(const __nv_bfloat16* original,
    Int8Row* packed, int rows, int* invalid, cudaStream_t stream) noexcept;

#ifdef __CUDACC__
// Only for a successfully published row. A subnormal scale can reconstruct a normal value.
__device__ inline float read_int8(const Int8Row& row, int element) noexcept {
    float value;
    // Keep gradual underflow for this multiply even in fast-math attention.
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(value)
        : "f"(float(row.codes[element])), "f"(row.scales[element / 256]));
    return __bfloat162float(__float2bfloat16_rn(value));
}
#endif

} // namespace blackwell::kv

#include "dsv2_decoder.cuh"
#include <cuda_runtime.h>

namespace blackwell::dsv2 {
namespace {

__global__ void add_kernel(float4* __restrict__ residual, const float4* __restrict__ projection) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    const float4 x = residual[i];
    const float4 y = projection[i];
    residual[i] = make_float4(x.x + y.x, x.y + y.y, x.z + y.z, x.w + y.w);
}

} // namespace

void add_residual_2048(float* residual, const float* projection, size_t rows) {
    // Exactly two 256-thread blocks of float4 per Lite hidden row.
    add_kernel<<<static_cast<unsigned>(2 * rows), 256>>>(
        reinterpret_cast<float4*>(residual), reinterpret_cast<const float4*>(projection));
}

} // namespace blackwell::dsv2

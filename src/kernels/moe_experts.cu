#include "moe_experts.cuh"
#include <cuda_runtime.h>
#include <cuda_fp8.h>

namespace blackwell::moe {
namespace {

constexpr unsigned kThreads = 256;

// grid.y follows the GEMV token axis. Both widths are bounded by Ffn.
dim3 grid(size_t rows, size_t width) {
    return dim3(static_cast<unsigned>((width + kThreads - 1) / kThreads),
                static_cast<unsigned>(rows));
}

__device__ size_t column() {
    return size_t(blockIdx.x) * blockDim.x + threadIdx.x;
}

__global__ void gather_kernel(const float* x, const int* routes, size_t h,
                              size_t k, float* packed) {
    const size_t j = column();
    if (j < h)
        packed[blockIdx.y * h + j] = x[(routes[blockIdx.y] / k) * h + j];
}

__global__ void scatter_kernel(const float* packed, const int* routes,
                               const float* scores, size_t h, size_t k,
                               float* routed) {
    const size_t j = column();
    if (j >= h) return;
    const int route = routes[blockIdx.y];
    // No colliding writes. Groups are launched serially in expert ID order.
    routed[(route / k) * h + j] += scores[route] * packed[blockIdx.y * h + j];
}

__global__ void swiglu_kernel(const float* gate, const float* up, size_t stride,
                              size_t width, float* activated) {
    const size_t j = column();
    if (j >= width) return;
    const size_t src = blockIdx.y * stride + j;
    const float g = gate[src];
    activated[blockIdx.y * width + j] = (g / (1.0f + expf(-g))) * up[src];
}

__global__ void finish_kernel(const float* routed, float* shared,
                              const float* logits, size_t h, float* residual) {
    const size_t j = column();
    if (j >= h) return;
    const size_t dst = blockIdx.y * h + j;
    const float scale = logits ? 1.0f / (1.0f + expf(-logits[blockIdx.y])) : 1.0f;
    const float gated = scale * shared[dst];
    shared[dst] = gated;
    residual[dst] += routed[dst] + gated;
}

// A warp per output keeps dequantization in registers. Applying a single
// tensor multiplier after reduction preserves FP32 accumulation.
__global__ void e4m3_kernel(const __nv_fp8_e4m3* weights, const float* scales,
                            const float* x, float* y, size_t outputs, size_t inputs,
                            size_t projection_rows) {
    const size_t row = column() / 32;
    if (row >= outputs) return;
    const unsigned lane = threadIdx.x % 32;
    float sum = 0;
    for (size_t j = lane; j < inputs; j += 32)
        sum += static_cast<float>(weights[row * inputs + j]) * x[blockIdx.y * inputs + j];
    for (int delta = 16; delta; delta /= 2)
        sum += __shfl_down_sync(0xffffffffu, sum, delta);
    if (!lane) y[blockIdx.y * outputs + row] = sum * scales[row / projection_rows];
}

} // namespace

void expert_e4m3_gemv(const void* weights, const float* scales, const float* x, float* y,
                      size_t rows, size_t outputs, size_t inputs, size_t projection_rows) {
    e4m3_kernel<<<grid(rows, 32 * outputs), kThreads>>>(
        static_cast<const __nv_fp8_e4m3*>(weights), scales, x, y, outputs, inputs, projection_rows);
}

void gather_rows(const float* normalized, const int* routes, size_t count,
                 size_t hidden, size_t k, float* packed) {
    gather_kernel<<<grid(count, hidden), kThreads>>>(normalized, routes, hidden, k, packed);
}

void scatter_add(const float* packed, const int* routes, const float* scores,
                 size_t count, size_t hidden, size_t k, float* routed) {
    scatter_kernel<<<grid(count, hidden), kThreads>>>(packed, routes, scores, hidden, k, routed);
}

void expert_swiglu(const float* gate, const float* up, size_t stride,
                   size_t rows, size_t width, float* activated) {
    swiglu_kernel<<<grid(rows, width), kThreads>>>(gate, up, stride, width, activated);
}

void finish_ffn(const float* routed, float* shared, const float* gate_logits,
                size_t rows, size_t hidden, float* residual) {
    finish_kernel<<<grid(rows, hidden), kThreads>>>(routed, shared, gate_logits, hidden, residual);
}

} // namespace blackwell::moe

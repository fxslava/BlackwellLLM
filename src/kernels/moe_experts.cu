#include "moe_experts.cuh"
#include <cuda_runtime.h>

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
    const float scale = 1.0f / (1.0f + expf(-logits[blockIdx.y]));
    const float gated = scale * shared[dst];
    shared[dst] = gated;
    residual[dst] += routed[dst] + gated;
}

} // namespace

void gather_rows(const float* normalized, const int* routes, size_t count,
                 size_t hidden, size_t k, float* packed) {
    gather_kernel<<<grid(count, hidden), kThreads>>>(normalized, routes, hidden, k, packed);
}

void scatter_add(const float* packed, const int* routes, const float* scores,
                 size_t count, size_t hidden, size_t k, float* routed, cudaStream_t stream) {
    scatter_kernel<<<grid(count, hidden), kThreads, 0, stream>>>(packed, routes, scores, hidden, k, routed);
}

void expert_swiglu(const float* gate, const float* up, size_t stride,
                   size_t rows, size_t width, float* activated, cudaStream_t stream) {
    swiglu_kernel<<<grid(rows, width), kThreads, 0, stream>>>(gate, up, stride, width, activated);
}

void finish_ffn(const float* routed, float* shared, const float* gate_logits,
                size_t rows, size_t hidden, float* residual) {
    finish_kernel<<<grid(rows, hidden), kThreads>>>(routed, shared, gate_logits, hidden, residual);
}

} // namespace blackwell::moe

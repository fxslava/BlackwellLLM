#include "q4_gemm.cuh"
#include <cuda_fp4.h>
#include <cmath>

namespace blackwell::qwen4 {
namespace {

// Dimensions are positive signed ints. A two-axis product times four fits.
static_assert(sizeof(size_t) == 8);

struct Range {
    uintptr_t begin, end;
};

template<class T>
bool checked(GemmView<T> view, size_t count, Range& out) {
    const auto p = reinterpret_cast<uintptr_t>(view.data);
    if (!p || p % alignof(T) || view.bytes != count * sizeof(T) ||
        view.bytes > UINTPTR_MAX - p)
        return false;
    out = {p, p + view.bytes};
    return true;
}

bool valid(const E2m1Gemm& op) {
    if (op.m <= 0 || op.n <= 0 || op.k <= 0 || op.k % 16 ||
        !std::isfinite(op.input_scale) || op.input_scale <= 0 ||
        !std::isfinite(op.global_scale) || op.global_scale <= 0)
        return false;
    const size_t m = op.m, n = op.n, k = op.k;
    Range r[5];
    if (!checked(op.x, m * k, r[0]) || !checked(op.weights, n * (k / 2), r[1]) ||
        !checked(op.block_scales, n * (k / 16), r[2]) || !checked(op.y, m * n, r[3]) ||
        !checked(op.invalid_scale, 1, r[4]))
        return false;
    for (int i = 0; i < 5; ++i)
        for (int j = 0; j < i; ++j)
            if (r[i].begin < r[j].end && r[j].begin < r[i].end) return false;
    return true;
}

constexpr unsigned threads = 256;
constexpr unsigned lanes = 32;
constexpr unsigned warps = threads / lanes;
unsigned blocks(size_t count, unsigned per_block) {
    const size_t needed = (count + per_block - 1) / per_block;
    return static_cast<unsigned>(needed > 65535 ? 65535 : needed);
}

__global__ void check_scales(const float* scales, size_t count, int* invalid) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        const float v = scales[i];
        if (!isfinite(v) || v <= 0) atomicExch(invalid, 1);
    }
}

__global__ void gemm(E2m1Gemm op) {
    if (*op.invalid_scale.data) return;
    const size_t m = op.m, n = op.n, k = op.k;
    const unsigned lane = threadIdx.x % lanes;
    // One warp per dot. Adjacent lanes decode adjacent bytes, with one
    // scale shared by eight lanes. No vector alignment required of X or W.
    for (size_t i = blockIdx.x * warps + threadIdx.x / lanes; i < m * n; i += gridDim.x * warps) {
        const size_t row = i / n, col = i % n;
        const auto* x = op.x.data + row * k;
        const auto* weights = op.weights.data + col * (k / 2);
        const auto* scales = op.block_scales.data + col * (k / 16);
        float sum = 0;
        for (size_t j = lane; j < k / 2; j += lanes) {
            __nv_fp4x2_e2m1 pair;
            pair.__x = weights[j];
            const float2 w = static_cast<float2>(pair);
            const float scale = scales[j / 8] * op.global_scale;
            sum = fmaf(x[2*j] * op.input_scale, w.x * scale, sum);
            sum = fmaf(x[2*j + 1] * op.input_scale, w.y * scale, sum);
        }
        // Even a short last group participates with zero in the unused lanes.
        for (int delta = lanes / 2; delta; delta /= 2)
            sum += __shfl_down_sync(0xffffffffu, sum, delta);
        if (lane == 0) op.y.data[i] = sum;
    }
}

} // namespace

cudaError_t launch_e2m1_gemm(E2m1Gemm op, cudaStream_t stream) noexcept {
    if (!valid(op)) return cudaErrorInvalidValue;
    auto err = cudaMemsetAsync(op.invalid_scale.data, 0, sizeof(int), stream);
    if (err != cudaSuccess) return err;
    const size_t count = op.block_scales.bytes / sizeof(float);
    check_scales<<<blocks(count, threads), threads, 0, stream>>>(op.block_scales.data, count, op.invalid_scale.data);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    gemm<<<blocks(op.y.bytes / sizeof(float), warps), threads, 0, stream>>>(op);
    return cudaGetLastError();
}

} // namespace blackwell::qwen4

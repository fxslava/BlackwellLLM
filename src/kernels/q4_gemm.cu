#include "q4_gemm.cuh"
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
unsigned blocks(size_t count) {
    const size_t needed = (count + threads - 1) / threads;
    return static_cast<unsigned>(needed > 65535 ? 65535 : needed);
}

__global__ void check_scales(const float* scales, size_t count, int* invalid) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        const float v = scales[i];
        if (!isfinite(v) || v <= 0) atomicExch(invalid, 1);
    }
}

__device__ float e2m1(unsigned code) {
    constexpr float magnitude[] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6};
    const float v = magnitude[code & 7];
    return (code & 8) ? -v : v;
}

__global__ void gemm(E2m1Gemm op) {
    if (*op.invalid_scale.data) return;
    const size_t m = op.m, n = op.n, k = op.k;
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < m * n; i += gridDim.x * blockDim.x) {
        const size_t row = i / n, col = i % n;
        float sum = 0;
        for (size_t j = 0; j < k; ++j) {
            const unsigned packed = op.weights.data[(col * k + j) / 2];
            const float w = e2m1(packed >> (4 * (j & 1)));
            const float scale = op.block_scales.data[(col * k + j) / 16] * op.global_scale;
            sum = fmaf(op.x.data[row * k + j] * op.input_scale, w * scale, sum);
        }
        op.y.data[i] = sum;
    }
}

} // namespace

cudaError_t launch_e2m1_gemm(E2m1Gemm op, cudaStream_t stream) noexcept {
    if (!valid(op)) return cudaErrorInvalidValue;
    auto err = cudaMemsetAsync(op.invalid_scale.data, 0, sizeof(int), stream);
    if (err != cudaSuccess) return err;
    const size_t count = op.block_scales.bytes / sizeof(float);
    check_scales<<<blocks(count), threads, 0, stream>>>(op.block_scales.data, count, op.invalid_scale.data);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    gemm<<<blocks(op.y.bytes / sizeof(float)), threads, 0, stream>>>(op);
    return cudaGetLastError();
}

} // namespace blackwell::qwen4

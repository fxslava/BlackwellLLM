#include "q4_mix.cuh"
#include "full_attention.cuh"
#include "rmsnorm.cuh"
#include <climits>
#include <cmath>
#include <cstdint>

namespace blackwell::qwen4 {
namespace {

template<class T>
bool valid(MixView<T> v, size_t required) {
    const auto p = reinterpret_cast<uintptr_t>(v.data);
    return p && p % alignof(T) == 0 && v.count == required &&
           required <= (UINTPTR_MAX - p) / sizeof(T);
}

template<class T, class U>
bool overlaps(MixView<T> a, MixView<U> b) {
    const auto p = reinterpret_cast<uintptr_t>(a.data);
    const auto q = reinterpret_cast<uintptr_t>(b.data);
    return p < q + b.count * sizeof(U) && q < p + a.count * sizeof(T);
}

__global__ void mix_streams(const float* x, const float* matrix, float* y, int width) {
    const size_t h = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (h >= width) return;
    const size_t offset = size_t(blockIdx.y) * 4 * width + h;
    for (int d = 0; d < 4; ++d) {
        float sum = 0;
        for (int s = 0; s < 4; ++s)
            sum += matrix[d * 4 + s] * x[offset + size_t(s) * width];
        y[offset + size_t(d) * width] = sum;
    }
}

} // namespace

cudaError_t launch_norm(MixView<const float> x, MixView<float> y,
    MixView<const __nv_bfloat16> weights, int rows, int width, float eps,
    bool add_unit_offset) noexcept {
    if (rows <= 0 || width <= 0 || !std::isfinite(eps) || eps <= 0)
        return cudaErrorInvalidValue;
    const size_t n = size_t(rows) * width;
    if (!valid(x, n) || !valid(y, n) || !valid(weights, width) ||
        (x.data != y.data && overlaps(x, y)) ||
        overlaps(weights, x) || overlaps(weights, y))
        return cudaErrorInvalidValue;
    launch_rmsnorm_kernel(x.data, y.data, weights.data, rows, width, eps, add_unit_offset, true);
    return cudaGetLastError();
}

cudaError_t launch_partial_rope(MixView<float> x, int start_pos, int tokens,
    int heads, int width, int rotary, float theta) noexcept {
    // The existing kernel computes head * width and pos + token as signed int.
    if (tokens <= 0 || tokens > 65535 || heads <= 0 || width <= 0 ||
        heads > INT_MAX / width || start_pos < 0 || start_pos > INT_MAX - (tokens - 1) ||
        rotary < 2 || rotary > width || rotary % 2 || rotary / 2 > 1024 ||
        !std::isfinite(theta) || theta <= 0 || !valid(x, size_t(tokens) * heads * width))
        return cudaErrorInvalidValue;
    launch_rope_partial_inplace_batched(x.data, start_pos, tokens, heads, width, rotary, theta);
    return cudaGetLastError();
}

cudaError_t launch_stream_mix(MixView<const float> x, MixView<const float> matrix,
    MixView<float> y, int tokens, int width) noexcept {
    if (tokens <= 0 || tokens > 65535 || width <= 0) return cudaErrorInvalidValue;
    const size_t n = size_t(tokens) * 4 * width;
    if (!valid(x, n) || !valid(y, n) || !valid(matrix, 16) ||
        overlaps(x, y) || overlaps(x, matrix) || overlaps(matrix, y))
        return cudaErrorInvalidValue;
    const dim3 grid((unsigned(width) + 255) / 256, tokens);
    mix_streams<<<grid, 256>>>(x.data, matrix.data, y.data, width);
    return cudaGetLastError();
}

} // namespace blackwell::qwen4

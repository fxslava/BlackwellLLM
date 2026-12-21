#include "q4_mix.cuh"
#include "q4_activation.h"
#include "bf16_linear.cuh"
#include "full_attention.cuh"
#include "rmsnorm.cuh"
#include <climits>
#include <cmath>
#include <cstdint>

namespace blackwell::qwen4 {
namespace {
using activation::bf16;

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

__device__ float sigmoid(float v) {
    return 1.0f / (1.0f + expf(-v));
}

template<bool Native>
__global__ void hc_activate(float* data, int width, bool inject) {
    const size_t h = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (h >= width) return;
    const size_t i = size_t(blockIdx.y) * width + h;
    const float v = data[i] * 0.25f;
    if constexpr (Native)
        data[i] = inject ? 2.0f * bf16(sigmoid(v)) : bf16(__fdiv_rn(v, 1.0f + expf(-v)));
    else
        data[i] = (inject ? 2.0f : v) * sigmoid(v);
}

constexpr int hc_width = 2048, hc_rank = 256;

// Single-token Q4 only. Each warp has the same lane assignment and FP32
// reduction tree as half_gemv_warp_kernel<__nv_bfloat16,true>. Two warps per
// block keep the four optional injection rows in full blocks alongside down.
__global__ void hc_down_inject(const float* __restrict__ z,
                               const __nv_bfloat16* __restrict__ down,
                               const __nv_bfloat16* __restrict__ inject,
                               float* __restrict__ low,
                               float* __restrict__ injection) {
    constexpr int d = 4 * hc_width, rank = hc_rank;
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int lane = threadIdx.x % 32;
    const bool gate = row >= rank;
    const auto* w = gate ? inject + (row - rank) * d : down + row * d;
    float dot = 0.f;
    #pragma unroll 16
    for (int col = lane; col < d; col += 32)
        dot += __bfloat162float(w[col]) * z[col];
    #pragma unroll
    for (int offset = 16; offset; offset /= 2)
        dot += __shfl_down_sync(0xffffffff, dot, offset);
    if (lane == 0) {
        // Preserve the projection round before the hc_activate epilogue.
        const float v = bf16(dot) * 0.25f;
        if (gate) injection[row - rank] = 2.0f * bf16(sigmoid(v));
        else low[row] = bf16(__fdiv_rn(v, 1.0f + expf(-v)));
    }
}

template<bool Native>
__global__ void hc_collapse(const float* z, const float* high, float* mixed, int width) {
    const size_t h = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (h >= width) return;
    const size_t start = size_t(blockIdx.y) * 4 * width + h;
    float sum = 0;
    for (int s = 0; s < 4; ++s) {
        const size_t i = start + size_t(s) * width;
        // The product is BF16. The four-stream mean accumulates in float.
        if constexpr (Native) sum += bf16(bf16(sigmoid(high[i])) * z[i]);
        else sum += sigmoid(high[i]) * z[i];
    }
    mixed[size_t(blockIdx.y) * width + h] = Native ? bf16(sum * 0.25f) : sum * 0.25f;
}

template<bool Native>
__global__ void hc_join(const float* x, const float* block, const float* injection,
                        float* result, int width) {
    const size_t h = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (h >= width) return;
    const float value = block[size_t(blockIdx.y) * width + h];
    for (int s = 0; s < 4; ++s) {
        const size_t row = size_t(blockIdx.y) * 4 + s;
        const size_t i = row * width + h;
        if constexpr (Native) result[i] = bf16(x[i] + bf16(injection[row] * value));
        else result[i] = x[i] + injection[row] * value;
    }
}

template<bool Native>
cudaError_t read_hc(HcRead op, cudaStream_t stream, bool inject, bool fused) noexcept {
    const size_t t = op.tokens, h = op.width, d = h * 4, r = op.rank;
    launch_grouped_rmsnorm_fp32(op.x.data, op.z.data, op.norm.data, t, 4, h, 1e-6f, stream, Native);
    if (auto e = cudaGetLastError()) return e;
    if (fused) {
        const int rows = hc_rank + (inject ? 4 : 0);
        hc_down_inject<<<rows / 2, 64, 0, stream>>>(
            op.z.data, op.down.data, op.inject.data, op.low.data, op.injection.data);
        if (auto e = cudaGetLastError()) return e;
    } else {
        launch_bf16_gemv_batched(op.down.data, op.z.data, op.low.data, r, d, t, stream, Native);
        if (auto e = cudaGetLastError()) return e;
        hc_activate<Native><<<dim3((op.rank+255)/256, op.tokens), 256, 0, stream>>>(op.low.data, op.rank, false);
        if (auto e = cudaGetLastError()) return e;
    }
    launch_bf16_gemv_batched(op.up.data, op.low.data, op.high.data, d, r, t, stream, Native);
    if (auto e = cudaGetLastError()) return e;
    hc_collapse<Native><<<dim3((op.width+255)/256, op.tokens), 256, 0, stream>>>(
        op.z.data, op.high.data, op.mixed.data, op.width);
    if (auto e = cudaGetLastError()) return e;
    if (inject && !fused) {
        launch_bf16_gemv_batched(op.inject.data, op.z.data, op.injection.data, 4, d, t, stream, Native);
        if (auto e = cudaGetLastError()) return e;
        hc_activate<Native><<<dim3(1, op.tokens), 4, 0, stream>>>(op.injection.data, 4, true);
        if (auto e = cudaGetLastError()) return e;
    }
    return cudaSuccess;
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

cudaError_t launch_hc_read(HcRead op, cudaStream_t stream, bool native, bool fuse) noexcept {
    // BF16 GEMV indexes rows as (blockIdx.x * 256 + threadIdx.x) / 32.
    if (op.tokens <= 0 || op.tokens > 65535 || op.width <= 0 || op.rank <= 0 ||
        op.width > UINT_MAX / 128 || op.rank > UINT_MAX / 32)
        return cudaErrorInvalidValue;
    const size_t t = op.tokens, h = op.width, d = h * 4, r = op.rank;
    const bool inject = op.inject.data || op.inject.count || op.injection.data || op.injection.count;
    if (!valid(op.x, t*d) || !valid(op.norm, d) || !valid(op.down, r*d) ||
        !valid(op.up, d*r) || !valid(op.z, t*d) || !valid(op.low, t*r) ||
        !valid(op.high, t*d) || !valid(op.mixed, t*h) ||
        (inject && (!valid(op.inject, 4*d) || !valid(op.injection, t*4))) ||
        !disjoint(op.x, op.norm, op.down, op.up, op.inject, op.z, op.low, op.high,
                  op.mixed, op.injection))
        return cudaErrorInvalidValue;

    const bool fused = fuse && t == 1 && h == hc_width && r == hc_rank;
    return native ? read_hc<true>(op, stream, inject, fused) : read_hc<false>(op, stream, inject, false);
}

cudaError_t launch_hc_join(MixView<const float> x, MixView<const float> block,
    MixView<const float> injection, MixView<float> result, int tokens, int width,
    cudaStream_t stream, bool native) noexcept {
    if (tokens <= 0 || tokens > 65535 || width <= 0) return cudaErrorInvalidValue;
    const size_t rows = size_t(tokens) * 4;
    if (!valid(x, rows*width) || !valid(result, rows*width) ||
        !valid(block, size_t(tokens)*width) || !valid(injection, rows) ||
        !disjoint(x, block, injection, result))
        return cudaErrorInvalidValue;
    const dim3 grid((unsigned(width)+255)/256, tokens);
    if (native)
        hc_join<true><<<grid, 256, 0, stream>>>(x.data, block.data, injection.data, result.data, width);
    else
        hc_join<false><<<grid, 256, 0, stream>>>(x.data, block.data, injection.data, result.data, width);
    return cudaGetLastError();
}

} // namespace blackwell::qwen4

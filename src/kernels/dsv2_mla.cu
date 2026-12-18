#include "dsv2_mla.cuh"

#include <cmath>
#include <cstdint>
#include <math_constants.h>

namespace blackwell::dsv2 {
namespace {

constexpr int kWarps = 8;
constexpr unsigned kMask = 0xffffffffu;

__device__ float warp_sum(float x) {
    #pragma unroll
    for (int step = 16; step; step >>= 1)
        x += __shfl_xor_sync(kMask, x, step);
    return x;
}

// One block per query/head. A warp owns every eighth key and a lane
// owns four adjacent K/V channels plus two shared rotary channels.
__global__ void attend(const float* __restrict__ q, const float* __restrict__ expanded,
                       const float* __restrict__ rotary, float* __restrict__ output,
                       int start, float scale) {
    const int row = blockIdx.y, head = blockIdx.x;
    const int end = start + row + 1; // causal, including this row
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const float* query = q + (row * 16 + head) * 192;
    const float4 qk = reinterpret_cast<const float4*>(query)[lane];
    const float2 qr = reinterpret_cast<const float2*>(query + 128)[lane];

    __shared__ float scores[kMlaContext];
    for (int t = warp; t < end; t += kWarps) {
        const float* kv = expanded + (t * 16 + head) * 256;
        const float4 k = reinterpret_cast<const float4*>(kv)[lane];
        const float2 r = reinterpret_cast<const float2*>(rotary + t * 64)[lane];
        const float dot = warp_sum(qk.x*k.x + qk.y*k.y + qk.z*k.z + qk.w*k.w +
                                   qr.x*r.x + qr.y*r.y);
        if (!lane) scores[t] = dot * scale;
    }
    __syncthreads();

    // A single warp covers at most four scores per lane. Never read or
    // exponentiate a future key, even when the prefill buffer contains NaNs.
    if (!warp) {
        constexpr int per_lane = kMlaContext / 32;
        float values[per_lane];
        float peak = -CUDART_INF_F;
        #pragma unroll
        for (int i = 0; i < per_lane; ++i) {
            const int t = lane + 32*i;
            values[i] = t < end ? scores[t] : -CUDART_INF_F;
            peak = fmaxf(peak, values[i]);
        }
        #pragma unroll
        for (int step = 16; step; step >>= 1)
            peak = fmaxf(peak, __shfl_xor_sync(kMask, peak, step));
        float sum = 0;
        #pragma unroll
        for (int i = 0; i < per_lane; ++i) {
            values[i] = expf(values[i] - peak);
            sum += values[i];
        }
        const float inv = 1.0f / warp_sum(sum);
        #pragma unroll
        for (int i = 0; i < per_lane; ++i) {
            const int t = lane + 32*i;
            if (t < end) scores[t] = values[i] * inv;
        }
    }
    __syncthreads();

    float4 acc = make_float4(0, 0, 0, 0);
    for (int t = warp; t < end; t += kWarps) {
        const float* v = expanded + (t * 16 + head) * 256 + 128;
        const float4 value = reinterpret_cast<const float4*>(v)[lane];
        const float p = scores[t];
        acc.x += p * value.x;
        acc.y += p * value.y;
        acc.z += p * value.z;
        acc.w += p * value.w;
    }

    // Planar shared rows keep adjacent lanes on distinct banks, including
    // the final cross-warp reduction. Warp zero coalesces the output.
    __shared__ float parts[kWarps][4][32];
    parts[warp][0][lane] = acc.x;
    parts[warp][1][lane] = acc.y;
    parts[warp][2][lane] = acc.z;
    parts[warp][3][lane] = acc.w;
    __syncthreads();
    if (!warp) {
        float4 sum = make_float4(0, 0, 0, 0);
        #pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            sum.x += parts[w][0][lane];
            sum.y += parts[w][1][lane];
            sum.z += parts[w][2][lane];
            sum.w += parts[w][3][lane];
        }
        reinterpret_cast<float4*>(output + (row * 16 + head) * 128)[lane] = sum;
    }
}

} // namespace

cudaError_t mla_attention(const float* q, const float* expanded, const float* rotary,
                          float* output, size_t pos, size_t rows, float scale) noexcept {
    if (!q || !expanded || !rotary || !output ||
        reinterpret_cast<std::uintptr_t>(q) % alignof(float4) ||
        reinterpret_cast<std::uintptr_t>(expanded) % alignof(float4) ||
        reinterpret_cast<std::uintptr_t>(output) % alignof(float4) ||
        reinterpret_cast<std::uintptr_t>(rotary) % alignof(float2) ||
        !rows || pos >= kMlaContext ||
        rows > kMlaContext - pos || !std::isfinite(scale) || scale <= 0)
        return cudaErrorInvalidValue;
    attend<<<dim3(16, static_cast<unsigned>(rows)), 32*kWarps>>>(
        q, expanded, rotary, output, static_cast<int>(pos), scale);
    return cudaGetLastError();
}

} // namespace blackwell::dsv2

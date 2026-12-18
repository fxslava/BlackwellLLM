#include "dsv2_yarn.cuh"
#include "../../include/blackwell/config.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace blackwell::dsv2 {
namespace {

constexpr unsigned kPairs = 32, kHeads = 16, kHeadDim = 192;
constexpr unsigned kLatent = 512, kRotary = 2 * kPairs;
constexpr size_t kMaxPositions = 163840;  // Lite config ceiling

// One block per token. A warp reads one rotary suffix as adjacent pairs.
// The extra warp handles shared K and supplies the same phases to all heads.
__global__ void rotate_kernel(const __grid_constant__ Yarn yarn, float* q,
                              const float* kv_a, float* k_out, unsigned pos) {
    __shared__ float cosine[kPairs], sine[kPairs];
    const unsigned lane = threadIdx.x % kPairs;
    const unsigned head = threadIdx.x / kPairs;
    const unsigned row = blockIdx.x;
    const bool key = head == kHeads;
    float* dst = key ? k_out + row * kRotary
                     : q + (row * kHeads + head) * kHeadDim + (kHeadDim - kRotary);
    const float* src = key ? kv_a + row * (kLatent + kRotary) + kLatent : dst;
    const float2 pair = reinterpret_cast<const float2*>(src)[lane];
    if (key) {
        // Preserve the FP32 phase boundary. Release uses --use_fast_math,
        // whose approximate sincosf loses precision even at position 125.
        const float phase = static_cast<float>(pos + row) * yarn.inv_freq[lane];
        double s, c;
        sincos(static_cast<double>(phase), &s, &c);
        cosine[lane] = static_cast<float>(c) * yarn.amplitude;
        sine[lane] = static_cast<float>(s) * yarn.amplitude;
    }
    // Also orders every pair load before the in-place half-split stores.
    __syncthreads();
    const float c = cosine[lane], s = sine[lane];
    dst[lane] = pair.x * c - pair.y * s;
    dst[lane + kPairs] = pair.y * c + pair.x * s;
}

} // namespace

Yarn make_yarn(const ModelConfig& config) {
    const auto& m = config.mla;
    if (config.num_attention_heads != kHeads || config.head_dim != kHeadDim ||
        config.rotary_dim != kRotary || m.non_rotary_dim != kHeadDim - kRotary ||
        m.kv_rank != kLatent)
        throw std::invalid_argument("DSV2 YaRN: incompatible Q or KV-A geometry");
    const double theta = config.rope_theta, scale = m.yarn_factor;
    if (!std::isfinite(theta) || theta <= 1 || !std::isfinite(scale) || scale < 1 ||
        !m.original_context || !std::isfinite(m.beta_fast) || !std::isfinite(m.beta_slow) ||
        m.beta_fast < m.beta_slow || m.beta_slow <= 0 ||
        !std::isfinite(m.mscale) || !std::isfinite(m.mscale_all_dim) ||
        m.mscale < 0 || m.mscale_all_dim < 0)
        throw std::invalid_argument("DSV2 YaRN: invalid scaling parameters");

    // Compute once per model. The correction coordinates are pair indices.
    const auto correction = [&](double rotations) {
        constexpr double tau = 6.2831853071795864769;
        return kPairs * std::log(m.original_context / (tau * rotations)) / std::log(theta);
    };
    const double low = std::max(0.0, std::floor(correction(m.beta_fast)));
    const double high = std::min(double(kRotary - 1), std::ceil(correction(m.beta_slow)));
    const double span = high == low ? 0.001 : high - low;
    if (span < 0) throw std::invalid_argument("DSV2 YaRN: invalid correction range");

    Yarn y{};
    for (unsigned i = 0; i < kPairs; ++i) {
        const double ramp = std::clamp((i - low) / span, 0.0, 1.0);
        const double base = std::pow(theta, -double(i) / kPairs);
        y.inv_freq[i] = static_cast<float>(base * (1.0 - ramp + ramp / scale));
    }
    const double delta = 0.1 * std::log(scale);
    const double all = 1.0 + m.mscale_all_dim * delta;
    y.amplitude = static_cast<float>((1.0 + m.mscale * delta) / all);
    y.attention_scale = static_cast<float>(all * all / std::sqrt(double(kHeadDim)));
    if (!std::isfinite(y.amplitude) || !std::isfinite(y.attention_scale))
        throw std::invalid_argument("DSV2 YaRN: scale overflow");
    return y;
}

void rotate(const Yarn& yarn, float* q, const float* kv_a, float* k_out,
            size_t pos, size_t rows, size_t capacity) {
    if (!q || !kv_a || !k_out || reinterpret_cast<uintptr_t>(q) % alignof(float2) ||
        reinterpret_cast<uintptr_t>(kv_a) % alignof(float2))
        throw std::invalid_argument("DSV2 YaRN: null or misaligned input");
    if (!rows || capacity > kMaxPositions || pos >= capacity || rows > capacity - pos)
        throw std::invalid_argument("DSV2 YaRN: invalid position range");
    rotate_kernel<<<static_cast<unsigned>(rows), (kHeads + 1) * kPairs>>>(
        yarn, q, kv_a, k_out, static_cast<unsigned>(pos));
    const auto err = cudaGetLastError();
    if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
}

} // namespace blackwell::dsv2

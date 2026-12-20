#include "q4_ple.cuh"
#include "q4_activation.h"
#include "bf16_linear.cuh"
#include "rmsnorm.cuh"
#include <cuda_fp8.h>
#include <cfloat>
#include <cmath>

namespace blackwell::qwen4 {
namespace {
using activation::bf16;

constexpr int H = 2048, D = 4 * H;
constexpr int threads = 256;

__global__ void decode_rows(const uint8_t* rows, float* embedding, float scale, int* invalid, bool native) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    __nv_fp8_e4m3 v;
    v.__x = rows[i];
    if ((v.__x & 127) == 127) {
        atomicExch(invalid, 1);
        embedding[i] = 0;
    } else {
        const float decoded = static_cast<float>(v) * scale;
        embedding[i] = native ? bf16(decoded) : decoded;
    }
}

// One warp per stream, four streams per token. Keep the unnormalized
// gated value for the skip connection around the depthwise convolution.
template<bool Native>
__global__ void gate_value(const float* key, const float* query, const float* value, float* gated) {
    const int lane = threadIdx.x % 32;
    const int base = blockIdx.x * D + (threadIdx.x / 32) * H;
    float dot = 0;
    for (int h = lane; h < H; h += 32) {
        if constexpr (Native) dot += bf16(key[base + h] * query[base + h]);
        else dot = fmaf(key[base + h], query[base + h], dot);
    }
    for (int offset = 16; offset; offset /= 2)
        dot += __shfl_down_sync(0xffffffff, dot, offset);
    dot = __shfl_sync(0xffffffff, dot, 0);
    // Each of sum, scaling, signed square root and sigmoid returns BF16.
    const float d = Native ? bf16(__fdiv_rn(bf16(dot), sqrtf(float(H)))) : dot / sqrtf(float(H));
    const float magnitude = fmaxf(fabsf(d), Native ? bf16(1e-6f) : 1e-6f);
    const float a = d == 0 ? 0 : copysignf(sqrtf(magnitude), d);
    const float gate = Native ? bf16(__fdiv_rn(1.0f, 1.0f + expf(-bf16(a)))) : 1.0f / (1.0f + expf(-a));
    for (int h = lane; h < H; h += 32) {
        const float product = gate * value[blockIdx.x * H + h];
        gated[base + h] = Native ? bf16(product) : product;
    }
}

__device__ float sample(const Ple& op, int t, int h) {
    return t < 0 ? op.history.data[(t + 9) * D + h] : op.normalized.data[t * D + h];
}

// The nine history rows and T fresh normalized rows form a virtual
// concatenation. Preserve its last nine rows even for one-token decode.
template<bool Native>
__global__ void inject(Ple op) {
    const int h = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (t == 0)
        for (int j = 0; j < 9; ++j)
            op.next_history.data[j * D + h] = sample(op, op.tokens - 9 + j, h);
    float sum = 0;
    for (int i = 0; i < 4; ++i)
        sum = fmaf(sample(op, t - 9 + 3*i, h), __bfloat162float(op.conv.data[4*h + i]), sum);
    const int pos = t * D + h;
    if constexpr (Native) {
        const float v = bf16(sum);
        const float silu = bf16(__fdiv_rn(v, 1.0f + expf(-v)));
        op.y.data[pos] = bf16(op.x.data[pos] + bf16(op.gated.data[pos] + silu));
    } else {
        op.y.data[pos] = op.x.data[pos] + (op.gated.data[pos] + sum / (1.0f + expf(-sum)));
    }
}

template<bool Native>
cudaError_t run_ple(Ple op, cudaStream_t stream) noexcept {
    const size_t t = op.tokens;
    auto err = launch_ple_decode(op.rows, op.embedding, op.scale, op.invalid, stream, Native);
    if (err != cudaSuccess) return err;
    launch_bf16_gemv_batched(op.key_proj.data, op.embedding.data, op.key.data, D, H, t, stream, Native);
    if ((err = cudaGetLastError()) != cudaSuccess) return err;
    launch_bf16_gemv_batched(op.value_proj.data, op.embedding.data, op.value.data, H, H, t, stream, Native);
    if ((err = cudaGetLastError()) != cudaSuccess) return err;
    launch_grouped_rmsnorm_fp32(op.key.data, op.key.data, op.norm_key.data, t, 4, H, 1e-6f, stream, Native);
    if ((err = cudaGetLastError()) != cudaSuccess) return err;
    launch_grouped_rmsnorm_fp32(op.x.data, op.query.data, op.norm_query.data, t, 4, H, 1e-6f, stream, Native);
    if ((err = cudaGetLastError()) != cudaSuccess) return err;
    gate_value<Native><<<op.tokens, 128, 0, stream>>>(op.key.data, op.query.data, op.value.data, op.gated.data);
    if ((err = cudaGetLastError()) != cudaSuccess) return err;
    launch_grouped_rmsnorm_fp32(op.gated.data, op.normalized.data, op.norm_conv.data, t, 4, H, 1e-6f, stream, Native);
    if ((err = cudaGetLastError()) != cudaSuccess) return err;
    inject<Native><<<dim3(D / threads, op.tokens), threads, 0, stream>>>(op);
    return cudaGetLastError();
}

} // namespace

cudaError_t launch_ple_decode(MixView<const uint8_t> rows, MixView<float> embedding,
                              float scale, MixView<int> invalid, cudaStream_t stream, bool native, StatusInit init) noexcept {
    if (!rows.count || rows.count % H || rows.count / H > 65535 ||
        !std::isfinite(scale * 448.0f) || scale < 512 * FLT_MIN ||
        !valid(rows, rows.count) || !valid(embedding, rows.count) || !valid(invalid, 1) ||
        !disjoint(rows, embedding, invalid))
        return cudaErrorInvalidValue;
    auto err = init == StatusInit::reset ? cudaMemsetAsync(invalid.data, 0, sizeof(int), stream) : cudaSuccess;
    if (err != cudaSuccess) return err;
    decode_rows<<<rows.count / threads, threads, 0, stream>>>(rows.data, embedding.data, scale, invalid.data, native);
    return cudaGetLastError();
}

cudaError_t launch_ple(Ple op, cudaStream_t stream, bool native) noexcept {
    if (op.tokens <= 0 || op.tokens > 65535) return cudaErrorInvalidValue;
    const size_t t = op.tokens;
    if (!valid(op.rows, t*H) || !valid(op.x, t*D) || !valid(op.history, 9*D) ||
        !valid(op.key_proj, D*H) || !valid(op.value_proj, H*H) ||
        !valid(op.norm_key, D) || !valid(op.norm_query, D) || !valid(op.norm_conv, D) ||
        !valid(op.conv, D*4) || !valid(op.embedding, t*H) || !valid(op.key, t*D) ||
        !valid(op.value, t*H) || !valid(op.query, t*D) || !valid(op.gated, t*D) ||
        !valid(op.normalized, t*D) || !valid(op.y, t*D) || !valid(op.next_history, 9*D) ||
        !valid(op.invalid, 1) ||
        !disjoint(op.rows, op.x, op.history, op.key_proj, op.value_proj, op.norm_key, op.norm_query,
                  op.norm_conv, op.conv, op.embedding, op.key, op.value, op.query, op.gated,
                  op.normalized, op.y, op.next_history, op.invalid))
        return cudaErrorInvalidValue;

    return native ? run_ple<true>(op, stream) : run_ple<false>(op, stream);
}

} // namespace blackwell::qwen4

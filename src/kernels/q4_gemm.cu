#include "q4_gemm.cuh"
#include "q4_activation.h"
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cfloat>
#include <cmath>
#include <chrono>
#include <cstdio>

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

bool disjoint(const Range (&r)[5]) {
    for (int i = 0; i < 5; ++i)
        for (int j = 0; j < i; ++j)
            if (r[i].begin < r[j].end && r[j].begin < r[i].end) return false;
    return true;
}

bool valid(const Nvfp4Activation& op) {
    if (op.m <= 0 || op.k <= 0 || op.k % 16 || op.input_scale < 512 * FLT_MIN ||
        !std::isfinite((op.input_scale * 448.0f) * 6.0f))
        return false;
    const size_t count = size_t(op.m) * op.k;
    Range r[5];
    return checked(op.x, count, r[0]) && checked(op.packed, count / 2, r[1]) &&
           checked(op.scales, count / 16, r[2]) && checked(op.restored, count, r[3]) &&
           checked(op.invalid, 1, r[4]) && disjoint(r);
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
    return disjoint(r);
}

constexpr unsigned threads = 256;
constexpr unsigned lanes = 32;
constexpr unsigned warps = threads / lanes;
unsigned blocks(size_t count, unsigned per_block) {
    const size_t needed = (count + per_block - 1) / per_block;
    return static_cast<unsigned>(needed > 65535 ? 65535 : needed);
}

// Fast math flushes denormals. Use IEEE multiply for data and preserve -0.
__device__ float product(float x, float y) {
    return __fmaf_ieee_rn(x, y, -0.0f);
}

__device__ float local_scale(float peak, float global) {
    const float denominator = 6.0f * global;
    float local = __fdiv_rn(peak, denominator);
    if (local == 0) {
        // ModelOpt replaces an exactly rounded zero by one. A flushed
        // nonzero quotient instead clamps to the smallest E4M3FN scale.
        // Test peak <= denominator * 2^-150 without underflowing peak.
        if (product(peak, 0x1p126f) <= denominator * 0x1p-24f) return 1.0f;
    }
    return fminf(448.0f, fmaxf(0x1p-9f, local));
}

__global__ void quantize(Nvfp4Activation op, bool native) {
    // Eight lanes per block of 16. The loop bound is a multiple of eight
    // even for the final partial warp, so every subgroup has all its peers.
    const size_t pairs = op.packed.bytes;
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < pairs; i += gridDim.x * blockDim.x) {
        const float x = op.x.data[2*i], y = op.x.data[2*i + 1];
        // Positive IEEE bit patterns order magnitudes including subnormals.
        unsigned peak = max(__float_as_uint(x) & 0x7fffffffu, __float_as_uint(y) & 0x7fffffffu);
        const unsigned mask = 0xffu << (threadIdx.x & 24u);
        for (int delta = 4; delta; delta /= 2)
            peak = max(peak, __shfl_xor_sync(mask, peak, delta, 8));
        if (peak >= 0x7f800000u) {
            if (i % 8 == 0) atomicExch(op.invalid.data, 1);
            continue;
        }
        const __nv_fp8_e4m3 local(local_scale(__uint_as_float(peak), op.input_scale));
        if (i % 8 == 0) op.scales.data[i / 8] = local.__x;
        const float scale = static_cast<float>(local) * op.input_scale;
        const float inv = __frcp_rn(scale);
        const __nv_fp4x2_e2m1 codes(make_float2(product(x, inv), product(y, inv)));
        op.packed.data[i] = codes.__x;
        const float2 values = static_cast<float2>(codes);
        const float factor = native ? static_cast<float>(local) : scale;
        op.restored.data[2*i] = product(values.x, factor);
        op.restored.data[2*i + 1] = product(values.y, factor);
    }
}

__global__ void check_scales(const float* scales, size_t count, int* invalid) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        const float v = scales[i];
        if (!isfinite(v) || v <= 0) atomicExch(invalid, 1);
    }
}

template<class Sum, bool Native = false>
__device__ void accumulate(E2m1Gemm op) {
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
        Sum sum = 0;
        for (size_t j = lane; j < k / 2; j += lanes) {
            __nv_fp4x2_e2m1 pair;
            pair.__x = weights[j];
            const float2 w = static_cast<float2>(pair);
            const float scale = Native ? scales[j / 8] : scales[j / 8] * op.global_scale;
            if constexpr (Native) {
                sum = fmaf(x[2*j], w.x * scale, sum);
                sum = fmaf(x[2*j + 1], w.y * scale, sum);
            } else if constexpr (sizeof(Sum) == sizeof(float)) {
                sum = fmaf(x[2*j] * op.input_scale, w.x * scale, sum);
                sum = fmaf(x[2*j + 1] * op.input_scale, w.y * scale, sum);
            } else {
                // Both operands are decoded in FP32 before widening.
                sum += double(x[2*j] * op.input_scale) * double(w.x * scale);
                sum += double(x[2*j+1] * op.input_scale) * double(w.y * scale);
            }
        }
        // Even a short last group participates with zero in the unused lanes.
        for (int delta = lanes / 2; delta; delta /= 2)
            sum += __shfl_down_sync(0xffffffffu, sum, delta);
        if (lane == 0) {
            if constexpr (Native) {
                const float alpha = __fmul_rn(op.input_scale, op.global_scale);
                op.y.data[i] = activation::bf16(__fmul_rn(sum, alpha));
            } else op.y.data[i] = float(sum);
        }
    }
}

// Four independent rows share one NVFP4 decode per lane. Preserve the
// native warp dot order, including both FMAs per byte and the scale boundary.
__global__ void gemm_native4(E2m1Gemm op) {
    if (*op.invalid_scale.data) return;
    const int lane = threadIdx.x % 32;
    const int col = blockIdx.x * warps + threadIdx.x / 32;
    const int first = blockIdx.y * 4;
    if (col >= op.n) return;
    const auto* w = op.weights.data + size_t(col)*(op.k/2);
    const auto* scales = op.block_scales.data + size_t(col)*(op.k/16);
    float acc[4]{};
    for (int j=lane; j<op.k/2; j+=32) {
        __nv_fp4x2_e2m1 pair;
        pair.__x = w[j];
        const float2 val = static_cast<float2>(pair);
        const float a = val.x*scales[j/8], b = val.y*scales[j/8];
        #pragma unroll
        for (int r=0;r<4;++r) {
            const int row = min(first+r,op.m-1);
            const float* x = op.x.data + size_t(row)*op.k + 2*j;
            acc[r] = fmaf(x[0],a,acc[r]);
            acc[r] = fmaf(x[1],b,acc[r]);
        }
    }
    #pragma unroll
    for (int delta=16;delta;delta/=2) {
        #pragma unroll
        for (int r=0;r<4;++r)
            acc[r] += __shfl_down_sync(0xffffffffu,acc[r],delta);
    }
    if (!lane) {
        const float alpha = __fmul_rn(op.input_scale,op.global_scale);
        for (int r=0;r<4 && first+r<op.m;++r)
            op.y.data[size_t(first+r)*op.n+col] = activation::bf16(__fmul_rn(acc[r],alpha));
    }
}

// Retain the original kernel name for hardware-order trace consumers.
__global__ void gemm(E2m1Gemm op) { accumulate<float>(op); }
__global__ void gemm64(E2m1Gemm op) { accumulate<double>(op); }
__global__ void gemm_native(E2m1Gemm op) { accumulate<float,true>(op); }

} // namespace

cudaError_t launch_nvfp4_activation(Nvfp4Activation op, cudaStream_t stream, bool native, StatusInit init) noexcept {
    if (!valid(op)) return cudaErrorInvalidValue;
    auto err = init == StatusInit::reset ? cudaMemsetAsync(op.invalid.data, 0, sizeof(int), stream) : cudaSuccess;
    if (err != cudaSuccess) return err;
    quantize<<<blocks(op.packed.bytes, threads), threads, 0, stream>>>(op, native);
    return cudaGetLastError();
}

cudaError_t launch_e2m1_gemm(E2m1Gemm op, cudaStream_t stream, bool fp64, bool native, bool reuse, StatusInit init) noexcept {
    if (!valid(op) || (native && (fp64 || !(op.input_scale * op.global_scale > 0) ||
                                  !std::isfinite(op.input_scale * op.global_scale))))
        return cudaErrorInvalidValue;
    auto err = init == StatusInit::reset ? cudaMemsetAsync(op.invalid_scale.data, 0, sizeof(int), stream) : cudaSuccess;
    if (err != cudaSuccess) return err;
    const size_t count = op.block_scales.bytes / sizeof(float);
    check_scales<<<blocks(count, threads), threads, 0, stream>>>(op.block_scales.data, count, op.invalid_scale.data);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    const auto grid = blocks(op.y.bytes / sizeof(float), warps);
    if (native && reuse && op.m>8 && op.m<=1024 && op.n<=2048 && op.k<=2048)
        gemm_native4<<<dim3((op.n+warps-1)/warps,(op.m+3)/4),threads,0,stream>>>(op);
    else if (native) gemm_native<<<grid, threads, 0, stream>>>(op);
    else if (fp64) gemm64<<<grid, threads, 0, stream>>>(op);
    else gemm<<<grid, threads, 0, stream>>>(op);
    return cudaGetLastError();
}

#include "q4_bank.inl"

} // namespace blackwell::qwen4

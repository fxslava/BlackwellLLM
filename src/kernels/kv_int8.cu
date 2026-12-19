#include "kv_int8.cuh"
#include <cstdint>

namespace blackwell::kv {
namespace {

// One warp per vector. Unsigned BF16 magnitudes are ordered, with all
// infinities and NaNs above the largest finite value.
__global__ void pack_int8(const __nv_bfloat16* original, Int8Row* packed, int* invalid) {
    const int vector = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int start = vector * 256 + lane;
    const auto* src = original + size_t(blockIdx.x) * 1024;
    Int8Row& dst = packed[blockIdx.x];
    unsigned peak = 0;
    float values[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const auto x = src[start + i * 32];
        peak = max(peak, __bfloat16_as_ushort(x) & 0x7fffu);
        values[i] = __bfloat162float(x);
    }
    peak = __reduce_max_sync(0xffffffffu, peak);
    if (peak >= 0x7f80u) {
        if (!lane) atomicExch(invalid, 1);
        return;
    }
    const float scale = peak ? __fdiv_rn(__uint_as_float(peak << 16), 127.f) : 1.f;
    // The endpoint bounds every possible reconstruction for this vector.
    const auto bound = __float2bfloat16_rn(__fmul_rn(127.f, scale));
    if (!(scale > 0.f) || __bfloat16_as_ushort(bound) >= 0x7f80u) {
        if (!lane) atomicExch(invalid, 1);
        return;
    }
    if (!lane) dst.scales[vector] = scale;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int q = __float2int_rn(__fdiv_rn(values[i], scale));
        dst.codes[start + i * 32] = static_cast<signed char>(max(-127, min(127, q)));
    }
}

struct Span {
    uintptr_t begin, end;
    bool overlaps(Span other) const { return begin < other.end && other.begin < end; }
};

template<class T>
bool checked_span(const T* ptr, size_t count, Span& span) {
    const auto p = reinterpret_cast<uintptr_t>(ptr);
    if (!p || p % alignof(T) || count > (UINTPTR_MAX - p) / sizeof(T)) return false;
    span = {p, p + count * sizeof(T)};
    return true;
}

} // namespace

cudaError_t launch_pack_int8(const __nv_bfloat16* original, Int8Row* packed,
                              int rows, int* invalid, cudaStream_t stream) noexcept {
    Span src, dst, status;
    if (rows <= 0 || !checked_span(original, size_t(rows) * 1024, src) ||
        !checked_span(packed, rows, dst) || !checked_span(invalid, 1, status) ||
        src.overlaps(dst) || src.overlaps(status) || dst.overlaps(status))
        return cudaErrorInvalidValue;
    if (const auto error = cudaMemsetAsync(invalid, 0, sizeof(int), stream); error != cudaSuccess)
        return error;
    pack_int8<<<rows, 128, 0, stream>>>(original, packed, invalid);
    return cudaGetLastError();
}

} // namespace blackwell::kv

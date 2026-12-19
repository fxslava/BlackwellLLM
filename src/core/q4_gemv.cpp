#include "q4_gemv.h"
#include "../kernels/q4_activation.h"

#ifdef BLACKWELL_Q4_DRAFTS
#include <array>
#include <type_traits>
#include <cmath>
#include <limits>
#include <stdexcept>
#if defined(_MSC_VER) && defined(_M_X64)
#include <intrin.h>
#endif

namespace blackwell::qwen4::cpu {
namespace {

alignas(64) constexpr float fp4[16] = {
    0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
    -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f
};

// Invalid codes poison the dot, caught by the final finite check even for zero x.
constexpr auto e4m3 = [] {
    std::array<float,256> table{};
    table.fill(std::numeric_limits<float>::quiet_NaN());
    for (unsigned i = 1; i <= 126; ++i) {
        const auto e = i >> 3;
        table[i] = e ? float((8 + (i & 7)) << e) / 1024.f : float(i) / 512.f;
    }
    return table;
}();

struct Matrix {
    const uint8_t* packed;
    const uint8_t* scales;
    float global;
    const float* x;
    float* y;
    size_t rows, blocks;
};

void scalar(Matrix m) {
    for (size_t r = 0; r < m.rows; ++r) {
        float sum = 0;
        for (size_t b = 0; b < m.blocks; ++b) {
            const float scale = e4m3[*m.scales++] * m.global;
            for (size_t i = 0; i < 16; i += 2) {
                const auto pair = *m.packed++;
                sum += m.x[16*b+i] * (fp4[pair & 15] * scale);
                sum += m.x[16*b+i+1] * (fp4[pair >> 4] * scale);
            }
        }
        m.y[r] = sum;
    }
}

#if defined(_MSC_VER) && defined(_M_X64)
Isa detect() noexcept {
    int regs[4];
    __cpuid(regs, 0);
    if (regs[0] < 7) return Isa::scalar;
    __cpuid(regs, 1);
    constexpr int needed = (1<<9) | (1<<12) | (1<<26) | (1<<27) | (1<<28) | (1<<29);
    if ((regs[2] & needed) != needed) return Isa::scalar;
    const auto state = _xgetbv(0);
    __cpuidex(regs, 7, 0);
    if ((state & 6) != 6 || !(regs[1] & (1<<5))) return Isa::scalar;
    // _mm512_reduce_add_ps can emit vextractf32x8 (DQ).
    constexpr int wide = (1<<16) | (1<<17);
    return (state & 0xe6) == 0xe6 && (regs[1] & wide) == wide ? Isa::avx512 : Isa::avx2;
}

// E2M1 numbers have zero low bytes in binary16, including signed zero.
__declspec(noinline) void avx2(Matrix m) {
    const auto hi = _mm_setr_epi8(0,56,60,62,64,66,68,70,-128,-72,-68,-66,-64,-62,-60,-58);
    for (size_t r = 0; r < m.rows; ++r) {
        auto a = _mm256_setzero_ps(), b = a;
        for (size_t j = 0; j < m.blocks; ++j) {
            const auto v = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(m.packed));
            m.packed += 8;
            const auto idx = _mm_unpacklo_epi8(v, _mm_srli_epi16(v,4));
            const auto h = _mm_shuffle_epi8(hi, _mm_and_si128(idx, _mm_set1_epi8(15)));
            const auto lo8 = _mm256_cvtph_ps(_mm_unpacklo_epi8(_mm_setzero_si128(), h));
            const auto hi8 = _mm256_cvtph_ps(_mm_unpackhi_epi8(_mm_setzero_si128(), h));
            const auto scale = _mm256_set1_ps(e4m3[*m.scales++] * m.global);
            a = _mm256_fmadd_ps(_mm256_mul_ps(lo8,scale), _mm256_loadu_ps(m.x+16*j), a);
            b = _mm256_fmadd_ps(_mm256_mul_ps(hi8,scale), _mm256_loadu_ps(m.x+16*j+8), b);
        }
        a = _mm256_add_ps(a,b);
        auto sum = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a,1));
        sum = _mm_add_ps(sum, _mm_movehl_ps(sum,sum));
        m.y[r] = _mm_cvtss_f32(_mm_add_ss(sum, _mm_shuffle_ps(sum,sum,0x55)));
    }
}

// The decoder's GPU dot assigns adjacent pairs to 32 lanes. Matching its
// two FMAs and shuffle tree keeps the next NVFP4 quantizer on the same
// side of rounding boundaries. Four groups of eight lanes cover 64 inputs.
// Widen gate/up before rounding to FP32 for the nonlinear quantization
// boundary. The down projection retains its existing FP32 policy.
template<bool Wide>
__declspec(noinline) void ordered(Matrix m) {
    if (m.blocks % 4 || m.blocks > 128)
        throw std::invalid_argument("Ordered Q4 dot requires 1..32 full warps");
    alignas(64) __m256 even[128], odd[128];
    const auto split = _mm512_setr_epi32(0,2,4,6,8,10,12,14,1,3,5,7,9,11,13,15);
    for (size_t j = 0; j < m.blocks; ++j) {
        const auto x = _mm512_permutexvar_ps(split, _mm512_loadu_ps(m.x+16*j));
        even[j] = _mm512_castps512_ps256(x);
        odd[j] = _mm512_extractf32x8_ps(x, 1);
    }
    alignas(64) __m512 lut[256];
    const auto codes = _mm512_load_ps(fp4);
    for (size_t i = 0; i < 256; ++i)
        lut[i] = _mm512_mul_ps(codes, _mm512_set1_ps(e4m3[i] * m.global));
    for (size_t r = 0; r < m.rows; ++r) {
        using Vec = std::conditional_t<Wide, __m512d, __m256>;
        Vec acc[4]{};
        for (size_t j = 0; j < m.blocks; j += 4) {
            for (size_t t = 0; t < 4; ++t) {
                const auto v = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(m.packed));
                m.packed += 8;
                const auto idx = _mm_unpacklo_epi64(v, _mm_srli_epi16(v,4));
                const auto w = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(idx), lut[*m.scales++]);
                const auto lo = _mm512_castps512_ps256(w);
                const auto hi = _mm512_extractf32x8_ps(w, 1);
                if constexpr (Wide) {
                    auto a = _mm512_fmadd_pd(_mm512_cvtps_pd(lo), _mm512_cvtps_pd(even[j+t]), acc[t]);
                    acc[t] = _mm512_fmadd_pd(_mm512_cvtps_pd(hi), _mm512_cvtps_pd(odd[j+t]), a);
                } else {
                    auto a = _mm256_fmadd_ps(lo, even[j+t], acc[t]);
                    acc[t] = _mm256_fmadd_ps(hi, odd[j+t], a);
                }
            }
        }
        if constexpr (Wide) {
            auto a = _mm512_add_pd(_mm512_add_pd(acc[0],acc[2]), _mm512_add_pd(acc[1],acc[3]));
            auto b = _mm256_add_pd(_mm512_castpd512_pd256(a), _mm512_extractf64x4_pd(a,1));
            auto c = _mm_add_pd(_mm256_castpd256_pd128(b), _mm256_extractf128_pd(b,1));
            m.y[r] = float(_mm_cvtsd_f64(_mm_add_sd(c, _mm_unpackhi_pd(c,c))));
        } else {
            auto a = _mm256_add_ps(_mm256_add_ps(acc[0],acc[2]), _mm256_add_ps(acc[1],acc[3]));
            auto sum = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a,1));
            sum = _mm_add_ps(sum, _mm_movehl_ps(sum,sum));
            m.y[r] = _mm_cvtss_f32(_mm_add_ss(sum, _mm_shuffle_ps(sum,sum,0x55)));
        }
    }
}

__declspec(noinline) void avx512(Matrix m) {
    // One temporary 16 KiB scale x code table per call. This folds both
    // FP32 multiplies in the prescribed order, even for signed zero.
    alignas(64) __m512 lut[256];
    const auto codes = _mm512_load_ps(fp4);
    for (size_t i = 0; i < 256; ++i)
        lut[i] = _mm512_mul_ps(codes, _mm512_set1_ps(e4m3[i] * m.global));
    for (size_t r = 0; r < m.rows; ++r) {
        auto sum = _mm512_setzero_ps();
        for (size_t j = 0; j < m.blocks; ++j) {
            const auto v = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(m.packed));
            m.packed += 8;
            // Each permutation index uses only its low four bits.
            const auto idx = _mm_unpacklo_epi8(v, _mm_srli_epi16(v,4));
            const auto weights = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(idx), lut[*m.scales++]);
            sum = _mm512_fmadd_ps(weights, _mm512_loadu_ps(m.x+16*j), sum);
        }
        m.y[r] = _mm512_reduce_add_ps(sum);
    }
}
#endif

void finite(std::span<const float> values) {
    for (float v : values)
        if (!std::isfinite(v)) throw std::invalid_argument("Nonfinite NVFP4 vector or invalid block scale");
}
} // namespace

Isa select_isa(Isa requested, bool avx2_fma_f16c, bool wide) noexcept {
    if ((requested == Isa::ordered || requested == Isa::native) && avx2_fma_f16c && wide) return requested;
    if (!avx2_fma_f16c) return Isa::scalar;
    if (requested == Isa::automatic) return wide ? Isa::avx512 : Isa::avx2;
    if (requested == Isa::avx2 || (requested == Isa::avx512 && wide)) return requested;
    return Isa::scalar;
}

Isa resolve(Isa requested) noexcept {
#if defined(_MSC_VER) && defined(_M_X64)
    static const Isa host = detect();
    return select_isa(requested, host != Isa::scalar, host == Isa::avx512);
#else
    return Isa::scalar;
#endif
}

void gemv(std::span<const uint8_t> packed, std::span<const uint8_t> scales,
          float global, std::span<const float> x, std::span<float> y, Isa isa, bool wide_accumulator) {
    if (wide_accumulator && isa != Isa::ordered) throw std::invalid_argument("Wide Q4 GEMV requires ordered ISA");
    const auto n = y.size(), k = x.size();
    if (!n || !k || k % 16 || k > SIZE_MAX/n || n > SIZE_MAX/sizeof(float)
        || k > SIZE_MAX/sizeof(float) || packed.size() != n*k/2 || scales.size() != n*k/16
        || !std::isfinite(global) || !(global > 0)
        || reinterpret_cast<uintptr_t>(x.data()) % alignof(float)
        || reinterpret_cast<uintptr_t>(y.data()) % alignof(float)
        || overlaps(packed,scales) || overlaps(x,y) || overlaps(x,packed)
        || overlaps(x,scales) || overlaps(y,packed) || overlaps(y,scales))
        throw std::invalid_argument("Invalid NVFP4 matrix");
    finite(x);
    Matrix m{packed.data(), scales.data(), global, x.data(), y.data(), n, k/16};
    if ((isa == Isa::ordered || isa == Isa::native) && resolve(isa) != isa)
        throw std::runtime_error("Ordered Q4 CPU requires AVX-512F/DQ");
    switch (resolve(isa)) {
#if defined(_MSC_VER) && defined(_M_X64)
    case Isa::native:
        // Match the native GEMM's local-only accumulation and epilogue.
        m.global = 1.f;
        ordered<false>(m);
        for (auto& value : y) value = activation::bf16(value * global);
        break;
    case Isa::ordered:
        if (wide_accumulator) ordered<true>(m);
        else ordered<false>(m);
        break;
    case Isa::avx512: avx512(m); break;
    case Isa::avx2: avx2(m); break;
#endif
    default: scalar(m); break;
    }
    finite(y);
}
} // namespace blackwell::qwen4::cpu
#endif

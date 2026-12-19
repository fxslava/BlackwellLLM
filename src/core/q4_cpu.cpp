#include "q4_cpu_detail.h"
#include "../kernels/q4_activation.h"
#include <algorithm>
#include <bit>
#include <cfloat>
#include <cmath>
#include <cstring>

namespace blackwell::qwen4::cpu {
namespace {

// Positive finite values, pre-clamped. For subnormals add a bias whose
// FP32 ULP equals the target's smallest step. Otherwise discard low
// mantissa bits with the tie increment determined by the retained LSB.
template<unsigned Mantissa, unsigned Bias>
uint8_t nearest(float value) {
    constexpr unsigned shift = 23 - Mantissa;
    constexpr unsigned base = (127 - Bias) << 23;
    constexpr float normal = std::bit_cast<float>(base + (1u << 23));
    constexpr float round = normal * (1u << shift);
    if (value < normal)
        return uint8_t(std::bit_cast<unsigned>(value + round) - std::bit_cast<unsigned>(round));
    const unsigned bits = std::bit_cast<unsigned>(value) - base;
    return uint8_t((bits + (1u << (shift - 1)) - 1 + ((bits >> shift) & 1)) >> shift);
}

constexpr float fp4[16] = {0,.5f,1,1.5f,2,3,4,6,-0.f,-.5f,-1,-1.5f,-2,-3,-4,-6};

float local_scale(uint8_t code) {
    if (code < 8) return code * (1.f / 512);
    return std::bit_cast<float>((unsigned(code) + 960u) << 20);
}

// Every native gate is already on the BF16 grid. Evaluate the same
// rounded SiLU once per finite representation instead of per expert.
// The table is shared read-only by all worker teams (128 KiB).
const auto& silu_table() {
    static const auto table = [] {
        std::array<uint16_t, 1u << 16> values{};
        for (unsigned i = 0; i < values.size(); ++i) {
            const float gate = std::bit_cast<float>(i << 16);
            const float y = std::isfinite(gate) ? activation::native_swiglu(gate, 1.f) : gate;
            values[i] = static_cast<uint16_t>(std::bit_cast<unsigned>(y) >> 16);
        }
        return values;
    }();
    return table;
}

void project(const detail::Scratch& s, size_t p, std::span<const float> x,
             std::span<float> out, size_t first, size_t last, Isa isa) {
    using R = Nvfp4Record;
    const auto offset = first * x.size(), length = (last-first) * x.size();
    const float global = isa == Isa::native ? s.pair[p].input * s.pair[p].weight : s.pair[p].weight;
    gemv(s.record.subspan(R::weight_offset(p) + offset/2, length/2),
         s.record.subspan(R::block_offset(p) + offset/16, length/16),
         global, x, out.subspan(first, last-first), isa, p != 0 && isa == Isa::ordered);
}
} // namespace

void quantize(std::span<const float> x, float global, std::span<float> restored,
              std::span<uint8_t> packed, std::span<uint8_t> scales, bool native) {
    if (x.empty() || x.size()%16 || x.size() != restored.size() ||
        reinterpret_cast<uintptr_t>(x.data()) % alignof(float) ||
        reinterpret_cast<uintptr_t>(restored.data()) % alignof(float) ||
        overlaps(x, restored) || overlaps(x, packed) || overlaps(x, scales) ||
        overlaps(restored, packed) || overlaps(restored, scales) || overlaps(packed, scales) ||
        (!packed.empty() && packed.size() != x.size()/2) ||
        (!scales.empty() && scales.size() != x.size()/16) ||
        !(global >= 512.f * FLT_MIN) || !std::isfinite(global * 448.f * 6.f))
        throw std::invalid_argument("Invalid NVFP4 activation");
    for (size_t i = 0; i < x.size(); i += 16) {
        float peak = 0;
        for (auto v : x.subspan(i, 16)) {
            if (!std::isfinite(v)) throw std::invalid_argument("Nonfinite activation");
            peak = (std::max)(peak, std::abs(v));
        }
        const float q = peak / (6.f * global);
        const auto scale = nearest<3,7>(q == 0 ? 1.f : std::clamp(q, 1.f/512, 448.f));
        if (!scales.empty()) scales[i/16] = scale;
        const float local = local_scale(scale);
        const float factor = local * global;
        const float inverse = 1.f / factor;
        const float restore = native ? local : factor;
        for (size_t j = i; j < i+16; j += 2) {
            auto convert = [&](size_t k) {
                const float v = x[k] * inverse;
                const auto code = nearest<1,1>((std::min)(6.f, std::abs(v))) |
                                  (std::bit_cast<unsigned>(v) >> 28 & 8);
                restored[k] = fp4[code] * restore;
                return code;
            };
            const auto lo = convert(j), hi = convert(j+1);
            if (!packed.empty()) packed[j/2] = uint8_t(lo | (hi << 4));
        }
    }
}

namespace detail {
static void bind_record(Scratch& s, std::span<const uint8_t> record, std::span<const float> x) {
    if (record.size() != Nvfp4Record::raw || x.size() != s.gate.size())
        throw std::invalid_argument("Incorrect CPU expert shape");
    s.record = record;
    static_assert(sizeof(s.pair) == Nvfp4Record::scalars);
    std::memcpy(s.pair.data(), record.data()+Nvfp4Record::pair_offset(0), sizeof(s.pair));
}

void prepare(Scratch& s, std::span<const uint8_t> record, std::span<const float> x,
             bool fused, bool same_input, Isa isa) {
    // Zero is never a valid global input scale. Reuse only conversions
    // performed and validated for this exact input by the previous row.
    const float prior_gate = same_input ? s.pair[1].input : 0.f;
    const float prior_up = same_input && !s.shared ? s.pair[2].input : 0.f;
    bind_record(s, record, x);
    s.shared = fused && s.pair[1].input == s.pair[2].input;
    if (!prior_gate || prior_gate != s.pair[1].input)
        quantize(x, s.pair[1].input, s.gate, {}, {}, isa == Isa::native);
    if (!s.shared && (!prior_up || prior_up != s.pair[2].input))
        quantize(x, s.pair[2].input, s.up, {}, {}, isa == Isa::native);
}

void gate_up(const Scratch& s, Result& y, size_t worker, size_t count, Isa isa) {
    const auto first = 512*worker/count, last = 512*(worker+1)/count;
    project(s, 1, s.gate, y.gate, first, last, isa);
    project(s, 2, s.shared ? s.gate : s.up, y.up, first, last, isa);
    if (isa == Isa::native) {
        const auto& table = silu_table();
        for (auto i = first; i < last; ++i) {
            const unsigned index = std::bit_cast<unsigned>(y.gate[i]) >> 16;
            const float silu = std::bit_cast<float>(unsigned(table[index]) << 16);
            y.product[i] = activation::bf16(silu * y.up[i]);
        }
    } else {
        for (auto i = first; i < last; ++i)
            y.product[i] = activation::swiglu(y.gate[i], y.up[i]);
    }
}

void prepare_down(Scratch& s, const Result& y, Isa isa) {
    quantize(y.product, s.pair[0].input, s.product, {}, {}, isa == Isa::native);
}

void down(const Scratch& s, Result& y, size_t worker, size_t count, Isa isa) {
    project(s, 0, s.product, y.down, 2048*worker/count, 2048*(worker+1)/count, isa);
}
} // namespace detail

Result expert(std::span<const uint8_t> record, std::span<const float> x, Isa isa, bool fused) {
    detail::Scratch s;
    Result y;
    detail::prepare(s, record, x, fused, false, isa);
    detail::gate_up(s, y, 0, 1, isa);
    detail::prepare_down(s, y, isa);
    detail::down(s, y, 0, 1, isa);
    return y;
}

Result expert_w4a16(std::span<const uint8_t> record, std::span<const float> x) {
    detail::Scratch s;
    Result y;
    detail::bind_record(s, record, x);
    // No activation scale in any projection, including the down epilogue.
    for (auto& pair : s.pair) pair.input = 1.f;
    s.shared = true;
    std::transform(x.begin(), x.end(), s.gate.begin(), activation::bf16);
    detail::gate_up(s, y, 0, 1, Isa::native);
    s.product = y.product;
    detail::down(s, y, 0, 1, Isa::native);
    return y;
}

std::array<float, 2048> combine(std::span<const Contribution> rows) {
    std::array<float, 2048> out{};
    std::array<Contribution, 8> ordered{};
    if (rows.empty() || rows.size() > ordered.size())
        throw std::invalid_argument("Invalid contribution count");
    std::copy(rows.begin(), rows.end(), ordered.begin());
    std::sort(ordered.begin(), ordered.begin()+rows.size(),
              [](auto a, auto b) { return a.id < b.id; });
    int previous = -1;
    for (const auto& row : std::span(ordered).first(rows.size())) {
        if (row.id <= previous || row.id >= 256 || !(row.score >= 0 && row.score <= 1)
            || row.down.size() != out.size())
            throw std::invalid_argument("Invalid CPU contribution");
        previous = row.id;
        for (size_t i = 0; i < out.size(); ++i)
            out[i] += row.score * row.down[i];
    }
    for (auto v : out)
        if (!std::isfinite(v)) throw std::invalid_argument("Nonfinite routed output");
    return out;
}
} // namespace blackwell::qwen4::cpu

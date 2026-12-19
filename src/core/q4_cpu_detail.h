#pragma once
#include "q4_cpu.h"

namespace blackwell::qwen4::cpu::detail {

struct Scratch {
    std::span<const uint8_t> record;
    struct Pair { float input, weight; };
    std::array<Pair, 3> pair;
    std::array<float, 2048> gate, up;
    std::array<float, 512> product;
    bool shared;
};

// same_input requires a completed previous row on the same immutable activation.
void prepare(Scratch&, std::span<const uint8_t> record, std::span<const float> x,
             bool fused, bool same_input, Isa);
void gate_up(const Scratch&, Result&, size_t worker, size_t count, Isa);
void prepare_down(Scratch&, const Result&, Isa);
void down(const Scratch&, Result&, size_t worker, size_t count, Isa);

} // namespace blackwell::qwen4::cpu::detail

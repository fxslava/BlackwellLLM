/* Golden-only CPU adapter. Model I/O and numerical references stay in Python.
   The production SIMD implementation remains in the Engine draft build. */
#include "q4_cpu.h"
#include <algorithm>
#include <span>

using namespace blackwell::qwen4;

extern "C" __declspec(dllexport) int project_cpu(const uint8_t* record,
        const float* x, float* rows) noexcept {
    try {
        const auto result = cpu::expert({record,Nvfp4Record::raw}, {x,2048}, cpu::Isa::ordered);
        for (auto v : {std::span<const float>(result.gate), std::span<const float>(result.up),
                       std::span<const float>(result.product), std::span<const float>(result.down)})
            rows = std::copy(v.begin(),v.end(),rows);
        return 0;
    } catch (...) { return 1; }
}

extern "C" __declspec(dllexport) int quantize_cpu(const float* x, size_t n, float scale,
        float* restored, uint8_t* codes, uint8_t* blocks) noexcept {
    try {
        cpu::quantize({x,n},scale,{restored,n},{codes,n/2},{blocks,n/16});
        return 0;
    } catch (...) { return 1; }
}

extern "C" __declspec(dllexport) int join_cpu(const int* ids, const float* scores,
        const float* down, float* dst) noexcept {
    try {
        std::array<cpu::Contribution,8> contributions{};
        for (int i=0; i<8; ++i)
            contributions[i] = {ids[i],scores[i],{down+i*2048,2048}};
        const auto merged = cpu::combine(contributions);
        std::copy(merged.begin(),merged.end(),dst);
        return 0;
    } catch (...) { return 1; }
}

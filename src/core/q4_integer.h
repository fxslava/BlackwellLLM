#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

namespace blackwell::qwen4::cpu {

// Draft-only approximate arithmetic over immutable 1,769,496 byte NVFP4
// records. No CUDA dependencies. A single producer dispatches 1..8 records,
// then consumes with wait(); output holds n disjoint rows of 2048 floats.
// Requires round-to-nearest-even, FTZ and DAZ off, as for q4_cpu.h.
// The caller retains all buffers through completion. Zero workers runs inline.
class IntegerTeam {
public:
    IntegerTeam(size_t workers, bool affinity, bool spin, const char* mode);
    ~IntegerTeam();
    IntegerTeam(const IntegerTeam&) = delete;
    IntegerTeam& operator=(const IntegerTeam&) = delete;

    // For packed mode only. Record identity and contents must stay immutable
    // through destruction. Packing is offline and not on the callback path.
    void prepack(const uint8_t* record);
    void dispatch(std::span<const uint8_t* const> records, const float* input, float* output, int layer);
    bool ready() const noexcept;
    double wait();

    // All times in us. total = quant + dispatch + execute + completion.
    struct Timing {
        double dispatch_us, execute_us, completion_us, total_us, quant_us;
    };
    Timing timing() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace blackwell::qwen4::cpu

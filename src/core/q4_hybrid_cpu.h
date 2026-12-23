#pragma once
#ifdef BLACKWELL_Q4_DRAFTS
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

namespace blackwell::qwen4::cpu {

// One outstanding batch. Serialise dispatch and wait, which may run on
// different threads. Workers have no engine, CUDA or cache access.
class IntegerTeam;
class HybridTeam {
public:
    explicit HybridTeam(size_t workers, bool affinity = false);
    ~HybridTeam();
    HybridTeam(const HybridTeam&) = delete;
    HybridTeam& operator=(const HybridTeam&) = delete;

    // Copies 1..4 pointers in exact mode or 1..8 in integer mode.
    // Keep the pointed-to immutable Nvfp4Record
    // payloads, the ready 2048-float activation and the disjoint output
    // (2048 floats per record in dispatch order) alive until wait returns.
    void dispatch(std::span<const uint8_t* const> records, const float* input, float* output, int layer);
    bool ready() const noexcept;
    // Earliest worker start to last finish, in us. Discard output on error.
    double wait();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    std::unique_ptr<IntegerTeam> integer_;
};

} // namespace blackwell::qwen4::cpu
#endif

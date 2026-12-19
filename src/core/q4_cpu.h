#pragma once
#ifdef BLACKWELL_Q4_DRAFTS

#include "q4_gemv.h"
#include "q4_record.h"
#include <chrono>
#include <future>
#include <stop_token>

namespace blackwell::qwen4::cpu {

// Disjoint spans. All entry points require RN-even, FTZ and DAZ off.
// Native restores only local scales. Codes and scale bytes are unchanged.
void quantize(std::span<const float> x, float global, std::span<float> restored,
              std::span<uint8_t> packed = {}, std::span<uint8_t> scales = {}, bool native = false);

struct Result {
    std::array<float, 512> gate, up, product;
    std::array<float, 2048> down;
};

// Synchronous diagnostic. Exact raw extent, no alignment padding.
Result expert(std::span<const uint8_t> record, std::span<const float> x,
              Isa isa = Isa::automatic, bool fused = true);

// Experimental synchronous CPU control. BF16 inputs, no activation
// quantization, native ordered FP32 dot and BF16 projection epilogues.
Result expert_w4a16(std::span<const uint8_t> record, std::span<const float> x);

struct Contribution {
    int id;
    float score;
    std::span<const float> down;
};
// Accept partial routes, preserve scores and reduce by ascending expert ID.
std::array<float, 2048> combine(std::span<const Contribution> rows);

struct BatchTiming {
    std::chrono::steady_clock::time_point started, finished;
    double prepare_us = 0, work_us = 0; // initial quantization, total lane wall time
};

// One outstanding job per team. Use independent teams for parallel experts.
// Drop leases before readiness. Cooperative cancellation reports runtime_error
// via future. Destruction drains work.
class Team {
public:
    explicit Team(size_t workers);
    ~Team();
    Team(const Team&) = delete;
    Team& operator=(const Team&) = delete;
    bool available() const;
    static size_t workspace_bytes() noexcept;
    // Single diagnostic job owns a copy of the input.
    std::future<Result> submit(moe::HostLease record, std::span<const float> x,
                               Isa isa = Isa::automatic, std::stop_token stop = {});
    // Accept 1..8 leases together, moving them only on successful admission.
    // Borrow one immutable input and disjoint down rows in record order.
    // Keep input, output and optional timing alive until the future is ready.
    // Discard all rows if get() throws.
    std::future<void> submit_batch(std::span<moe::HostLease> records, std::span<const float> input,
                                   std::span<float> output, Isa isa, std::stop_token stop = {},
                                   BatchTiming* timing = nullptr);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace blackwell::qwen4::cpu
#endif

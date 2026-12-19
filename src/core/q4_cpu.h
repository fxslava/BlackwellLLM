#pragma once
#ifdef BLACKWELL_Q4_DRAFTS

#include "q4_gemv.h"
#include "q4_record.h"
#include <future>
#include <stop_token>

namespace blackwell::qwen4::cpu {

// Disjoint spans. All entry points require RN-even, FTZ and DAZ off.
void quantize(std::span<const float> x, float global, std::span<float> restored,
              std::span<uint8_t> packed = {}, std::span<uint8_t> scales = {});

struct Result {
    std::array<float, 512> gate, up, product;
    std::array<float, 2048> down;
};

// Synchronous diagnostic. Exact raw extent, no alignment padding.
Result expert(std::span<const uint8_t> record, std::span<const float> x,
              Isa isa = Isa::automatic, bool fused = true);

struct Contribution {
    int id;
    float score;
    std::span<const float> down;
};
// Accept partial routes, preserve scores and reduce by ascending expert ID.
std::array<float, 2048> combine(std::span<const Contribution> rows);

// One outstanding job per team. Use independent teams for parallel experts.
// Input copied on submission, lease dropped before readiness. Cooperative
// cancellation reports runtime_error via future. Destruction drains work.
class Team {
public:
    explicit Team(size_t workers);
    ~Team();
    Team(const Team&) = delete;
    Team& operator=(const Team&) = delete;
    bool available() const;
    std::future<Result> submit(moe::HostLease record, std::span<const float> x,
                               Isa isa = Isa::automatic, std::stop_token stop = {});
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace blackwell::qwen4::cpu
#endif

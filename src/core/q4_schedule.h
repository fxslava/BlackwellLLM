#pragma once
#ifdef BLACKWELL_Q4_DRAFTS

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>

namespace blackwell::qwen4 {

enum class HybridMode { gpu, first, fixed, dynamic };

struct HybridConfig {
    HybridMode mode = HybridMode::gpu;
    size_t limit = 8, teams = 4, threads = 1;
    unsigned cpu_percent = 100; // relative to four-team calibration
};

struct HybridEstimate {
    uint64_t cpu_us, gpu_us, join_us, host_us;
};

struct HybridPlan {
    size_t cpu = 0;
    unsigned cpu_mask = 0; // bit i corresponds to sorted_ids[i], never router rank
    HybridEstimate p50{}, p95{};
    uint64_t score = 0, gpu_only_score = 0;
    const char* reason = "GPU reference";
};

// Only published owners are eligible. The single cache owner samples hot_mask
// outside migrate(), then holds the chosen host leases through worker completion.
// Equal record sizes and no within-row reuse make the CPU count sufficient.
inline HybridPlan schedule(const HybridConfig& cfg, std::span<const int> sorted_ids,
                           unsigned hot_mask, size_t free_slots, size_t available_teams,
                           unsigned queued_us = 0) {
    if (cfg.mode < HybridMode::gpu || cfg.mode > HybridMode::dynamic ||
        !cfg.threads || !cfg.teams || cfg.teams > 6 / cfg.threads ||
        available_teams > cfg.teams || cfg.limit > 8 || !cfg.cpu_percent ||
        sorted_ids.size() != 8 || hot_mask > 255)
        throw std::invalid_argument("Invalid Q4 schedule");
    int last = -1;
    for (int id : sorted_ids) {
        if (id <= last || id >= 256) throw std::invalid_argument("Invalid sorted Q4 route");
        last = id;
    }

    // See docs/hybrid_scheduling.md for measured host intervals and the
    // completion graph. No extra per-rank DMA or kernel duration is additive.
    struct Costs {
        unsigned hit, upload, swap, terminal, status, input, output, cpu[9];
    };
    constexpr Costs median{57,186,316,149,136,31,25,{0,227,237,254,254,434,446,447,452}};
    constexpr Costs tail{81,230,413,214,252,44,30,{0,334,352,492,492,599,621,673,700}};
    const size_t hits = std::popcount(hot_mask), cold = 8 - hits;
    auto estimate = [&](size_t n, const Costs& t) -> HybridEstimate {
        const auto misses = cold - n;
        const auto uploads = (std::min)(free_slots, misses), swaps = misses - uploads;
        // ~0.4% bandwidth loss on 64 us per concurrent DMA direction.
        const auto contention = n ? ((uploads + 2*swaps)*64 + 249)/250 : 0;
        const uint64_t host = (n ? t.input : 0) + hits*t.hit + uploads*t.upload +
                              swaps*t.swap + (misses ? t.terminal : 0) + contention;
        const auto gpu = n == 8 ? 0 : host + t.status;
        if (!n) return {0, gpu, gpu, host};

        uint64_t service = t.cpu[n];
        if (available_teams != 4 || cfg.threads != 1) {
            // Extrapolate from a single wave and the prior flushed Team
            // ratios (interpolate 3 threads). Never count busy teams.
            constexpr unsigned flushed[]{0,231,165,143,121,125,123};
            const auto waves = (n + available_teams - 1) / available_teams;
            service = waves * t.cpu[(std::min)({n, available_teams, size_t{4}})]
                    * flushed[cfg.threads] / flushed[1];
        }
        const uint64_t ready = (service * cfg.cpu_percent + 99)/100 + queued_us + t.input;
        // The owner enqueues the batched return only after migration publication.
        const auto cpu = (std::max)(host, ready) + t.output;
        return {cpu, gpu, (std::max)(cpu, gpu), host};
    };

    auto candidate = [&](size_t n) {
        HybridPlan plan;
        plan.cpu = n;
        plan.p50 = estimate(n, median);
        plan.p95 = estimate(n, tail);
        plan.score = 3*plan.p50.join_us + plan.p95.join_us;
        return plan;
    };
    auto best = candidate(0);
    const auto baseline = best.score;
    if (!cold) best.reason = "all resident";
    else if (!available_teams) best.reason = "no available team";
    else if (cfg.mode == HybridMode::first || cfg.mode == HybridMode::fixed) {
        best = candidate(cfg.mode == HybridMode::first ? cold : (std::min)(cold, cfg.limit));
        best.reason = cfg.mode == HybridMode::first ? "RAM first" : "fixed cap";
    } else if (cfg.mode == HybridMode::dynamic) {
        for (size_t n = 1; n <= (std::min)(cold, cfg.limit); ++n) {
            auto next = candidate(n);
            if (next.score < best.score) best = next; // tie favors fewer CPU jobs
        }
        best.reason = !best.cpu ? "GPU wins or ties" :
            best.p95.cpu_us <= best.p95.gpu_us ? "CPU within GPU tail" : "avoided migration";
    }
    best.gpu_only_score = baseline;
    unsigned eligible = 255u ^ hot_mask;
    for (size_t i = 0; i < best.cpu; ++i) {
        best.cpu_mask |= eligible & (0u - eligible);
        eligible &= eligible - 1;
    }
    return best;
}

} // namespace blackwell::qwen4
#endif

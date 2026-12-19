#pragma once
#ifdef BLACKWELL_Q4_DRAFTS

#include "kernels/moe_router.cuh"
#include "moe_storage.h"
#include <stdexcept>
#include <bitset>
#include <cmath>
#include <span>

namespace blackwell::qwen4 {

// Q4 validates the entire route before dispatch. ExpertCache owns all
// residency, staging, last-use ordering, reset and cancellation state.
class ExclusiveExperts {
public:
    ExclusiveExperts(const moe::ExpertCache::Preload& source, size_t slots)
        : experts_(checked_count(source.experts_per_layer)), cache_(source, slots) {}

    size_t pinned_bytes() const { return cache_.pinned_bytes(); }
    size_t device_bytes() const { return cache_.device_bytes(); }
    bool on_device(size_t layer, int expert) const { return cache_.on_device(layer, expert); }
    moe::CacheStats stats() const { return cache_.stats(); }
    [[nodiscard]] const uint8_t* acquire(size_t layer, int expert) {
        return cache_.acquire_record(layer, expert);
    }
    [[nodiscard]] moe::HostLease lease_host(size_t layer, int expert) {
        return cache_.lease_host(layer, expert);
    }
    size_t host_completions(size_t layer, int expert) const {
        return cache_.host_completions(layer, expert);
    }
    void release() { cache_.release(); }
    void cancel() { cache_.clear(); }

    // One downloaded launch_router_topk row. Validate all ranks before handing
    // out the first lease. The callback may enqueue default-stream work only.
    template<class Consume>
    void dispatch(size_t layer, std::span<const int> ids, std::span<const float> scores,
                  Consume&& consume) {
        if (ids.empty() || ids.size() > experts_ || ids.size() != scores.size())
            throw std::invalid_argument("Invalid routing shape");
        std::bitset<moe::kMaxRouterExperts> seen;
        float sum = 0;
        for (size_t i = 0; i < ids.size(); ++i) {
            if (ids[i] < 0 || size_t(ids[i]) >= experts_)
                throw std::invalid_argument("Invalid expert ID");
            if (seen.test(ids[i]) || !std::isfinite(scores[i]) || scores[i] < 0 || scores[i] > 1)
                throw std::invalid_argument("Invalid routing rank");
            seen.set(ids[i]);
            sum += scores[i];
        }
        if (std::abs(sum - 1.0f) > 1e-4f)
            throw std::invalid_argument("Unnormalized routing scores");
        for (size_t i = 0; i < ids.size(); ++i) {
            const auto* data = acquire(layer, ids[i]);
            try {
                consume(ids[i], scores[i], data);
            } catch (...) {
                cancel();
                throw;
            }
            release();
        }
    }

private:
    static size_t checked_count(size_t count) {
        if (!count || count > moe::kMaxRouterExperts)
            throw std::invalid_argument("Invalid router expert count");
        return count;
    }

    size_t experts_;
    moe::ExpertCache cache_;
};

} // namespace blackwell::qwen4
#endif

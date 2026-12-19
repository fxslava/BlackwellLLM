#pragma once
#ifdef BLACKWELL_Q4_DRAFTS

#include "q4_decoder.h"

namespace blackwell::qwen4 {

// Only size a CPU-capable hybrid owner. The scheduler is calibrated for
// four one-thread teams and admits no more than six workers in total.
inline size_t tune_teams(size_t requested, size_t threads, size_t available,
                         bool automatic, bool teams_pinned) {
    if (!requested || !threads)
        throw std::invalid_argument("Q4 requires positive CPU team and thread counts");
    const size_t capacity = (std::min)(available, size_t{6}) / threads;
    if (automatic && !teams_pinned)
        requested = (std::min)(requested, capacity);
    if (!requested || requested > capacity)
        throw std::invalid_argument("Q4 teams x threads exceed the available CPU workers (maximum 6)");
    return requested;
}

// The asynchronous planner is strict. An automatic, unpinned request is
// an upper bound, not a reservation. Resolve capacity using its existing
// byte budgets, without timing kernels or allocating trial caches.
inline PrefixPlan tune_prefix(PrefixBudget budget, bool automatic, bool slots_pinned) {
    if (!automatic || slots_pinned || budget.requested_slots <= 1)
        return plan_prefix(budget, true);

    size_t upper = (std::min)({budget.requested_slots, budget.records,
                               moe::ExpertCache::kMaxMigrationSlots});
    budget.requested_slots = 1;
    auto fit = plan_prefix(budget, true);
    // Geometry, overflow, staging and host checks are independent of slot
    // count. Once one slot fits, only the monotone migration limit can fail.
    while (fit.slots < upper) {
        budget.requested_slots = fit.slots + (upper - fit.slots + 1) / 2;
        try {
            fit = plan_prefix(budget, true);
        } catch (const std::runtime_error&) {
            upper = budget.requested_slots - 1;
        }
    }
    return fit;
}

} // namespace blackwell::qwen4
#endif

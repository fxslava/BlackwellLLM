#pragma once
#ifdef BLACKWELL_Q4_DRAFTS

#include "moe_storage.h"
#include <algorithm>
#include <limits>
#include <stdexcept>

namespace blackwell::qwen4 {

// Caller supplies byte bounds for a synthetic slice, including allocator slack
// and recurrent state in scratch. Expert records include gate/up/down + scales.
struct PrefixBudget {
    size_t rows, hidden, records, requested_slots;
    size_t packed_bytes, scale_bytes; // raw bytes per record
    size_t resident, kv, indexer, ple, scratch;
    size_t host_other, ram_budget, free_vram;
    bool direct = false;
};

struct PrefixPlan {
    size_t slots, device_bytes, pinned_bytes, peak_host_bytes, mix_bytes;
};

inline PrefixPlan plan_prefix(const PrefixBudget& b, bool async = false) {
    using Cache = moe::ExpertCache;
    constexpr size_t MiB = 1ull << 20;
    const auto cap = async ? Cache::kMaxMigrationBytes : Cache::kBudgetBytes;
    const auto limit = async ? Cache::kMaxMigrationSlots : Cache::kDefaultSlots;
    const auto add = [](size_t a, size_t n) {
        if (n > (std::numeric_limits<size_t>::max)() - a)
            throw std::overflow_error("Prefix size overflow");
        return a + n;
    };
    const auto mul = [](size_t a, size_t n) {
        if (a && n > (std::numeric_limits<size_t>::max)() / a)
            throw std::overflow_error("Prefix size overflow");
        return a * n;
    };
    if (!b.rows || !b.hidden || !b.records || !b.requested_slots ||
        b.requested_slots > limit || (async && b.requested_slots > b.records) ||
        !b.packed_bytes || !b.scale_bytes)
        throw std::invalid_argument("Invalid prefix geometry");
    const auto stride = Cache::aligned_stride(add(b.packed_bytes, b.scale_bytes));

    // Two disjoint [rows,4,hidden] FP32 buffers for the stream mixer.
    const auto mix = mul(mul(b.rows, b.hidden), 2 * 4 * sizeof(float));
    const auto fixed = add(add(add(b.resident, b.kv), add(b.indexer, b.ple)), add(b.scratch, mix));
    // DSV2 exclusive ownership uses separate upload and victim recovery ranges.
    const auto pinned = b.direct ? 0 : mul(2 * stride, async ? Cache::kBatch : 1);
    if (pinned > Cache::kBudgetBytes)
        throw std::invalid_argument("Prefix staging exceeds pinned budget");
    const auto host = add(add(b.host_other, mul(b.records, stride)), pinned);
    if (host > (std::min)(b.ram_budget, 65536 * MiB))
        throw std::runtime_error("Prefix exceeds host budget");
    const auto margin = 1536 * MiB;
    const auto budget = (std::min)(9216 * MiB, b.free_vram - (std::min)(margin, b.free_vram));
    if (fixed > budget || budget - fixed < stride)
        throw std::runtime_error("No space for one expert and prefix");
    const auto slots = (std::min)({b.requested_slots, b.records, cap / stride, (budget - fixed) / stride});
    // Preserve the legacy adaptive plan. Migration trials require the exact
    // requested capacity for a comparable trace and policy replay.
    if (async && slots != b.requested_slots)
        throw std::runtime_error("Prefix cannot fit the requested migration slots");
    return {slots, add(fixed, mul(slots, stride)), pinned, host, mix};
}

// Single-sequence dry run. KV, indexer and PLE share one committed cursor.
// A chunk only advances after every synthetic layer completes successfully.
class PrefixCursor {
public:
    PrefixCursor(size_t context, size_t layers) : context_(context), layers_(layers) {
        if (!context || !layers) throw std::invalid_argument("Empty synthetic prefix");
    }
    void begin(size_t rows) {
        if (pending_) throw std::logic_error("Prefix chunk active");
        if (!rows || rows > context_ - position_) throw std::out_of_range("Prefix context");
        pending_ = rows;
    }
    void finish_layer(size_t layer) {
        if (!pending_ || layer != next_) throw std::logic_error("Unexpected prefix layer");
        if (++next_ == layers_) {
            position_ += pending_;
            cancel();
        }
    }
    void cancel() noexcept { next_ = pending_ = 0; }
    void reset() noexcept { cancel(); position_ = 0; }
    size_t position() const noexcept { return position_; }

private:
    size_t context_, layers_, position_ = 0, pending_ = 0, next_ = 0;
};

} // namespace blackwell::qwen4
#endif

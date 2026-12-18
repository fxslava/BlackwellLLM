#pragma once

#include <cstddef>
#include <memory>

struct ModelConfig;
class SafetensorsLoader;

namespace blackwell::moe {

struct ExpertView {
    const void* gate_up; // [2*I,H], gate first
    const void* down;    // [H,I]
    const float* scales; // null for BF16, otherwise E4M3 multipliers [gate,up,down]
};

struct CacheStats {
    size_t hits = 0;
    size_t misses = 0;
    size_t evictions = 0;
    size_t bytes_read = 0; // checkpoint I/O only
    size_t host_experts = 0;
    size_t device_experts = 0;
    size_t writebacks = 0;
};

// One engine owner, one outstanding view, legacy default compute stream.
// The loader need only outlive construction. Checkpoint files must remain
// available for lazy reads. Destroy the cache to relinquish both reservations.
class ExpertCache {
public:
    static constexpr size_t kDefaultSlots = 16;
    static constexpr size_t kBudgetBytes = 96 * 1024 * 1024; // each of GPU and pinned host

    // CPU-only checks for planning before the first device allocation.
    static size_t bytes_per_expert(const ModelConfig& cfg);
    static void validate(const ModelConfig& cfg, const SafetensorsLoader& experts);

    // A nonzero host budget selects exclusive residency. Load every routed
    // expert once into pageable memory, then swap through two pinned ranges.
    // Zero retains lazy checkpoint reads for partial/oversized checkpoints.
    static size_t host_bytes(const ModelConfig& cfg);
    ExpertCache(const ModelConfig& cfg, const SafetensorsLoader& experts,
                size_t slots = kDefaultSlots, size_t host_budget = 0);
    ~ExpertCache();
    ExpertCache(const ExpertCache&) = delete;
    ExpertCache& operator=(const ExpertCache&) = delete;

    // A view expires at release() or clear(). Enqueue all consumers on
    // the default stream before release(). Its
    // last-use event lets a later eviction proceed without a device-wide sync.
    [[nodiscard]] ExpertView acquire(size_t layer, int expert);
    void release();

    // Drain both streams and discard all views, including an outstanding view
    // on cancellation. Returns exclusive GPU owners to RAM, retaining stats.
    void clear();
    CacheStats stats() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace blackwell::moe

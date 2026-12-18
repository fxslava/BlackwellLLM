#pragma once

#include <cstddef>
#include <memory>

struct ModelConfig;
class SafetensorsLoader;

namespace blackwell::moe {

struct ExpertView {
    const void* gate_up; // BF16 [2*I,H], gate first
    const void* down;    // BF16 [H,I]
};

struct CacheStats {
    size_t hits = 0;
    size_t misses = 0;
    size_t evictions = 0;
    size_t bytes_read = 0;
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
    static void validate(const ModelConfig& cfg, const SafetensorsLoader& experts,
                         const SafetensorsLoader* resident = nullptr);

    ExpertCache(const ModelConfig& cfg, const SafetensorsLoader& experts,
                size_t slots = kDefaultSlots);
    ~ExpertCache();
    ExpertCache(const ExpertCache&) = delete;
    ExpertCache& operator=(const ExpertCache&) = delete;

    // Enqueue all consumers on the default stream before release(). Its
    // last-use event lets a later eviction proceed without a device-wide sync.
    [[nodiscard]] ExpertView acquire(size_t layer, int expert);
    void release();

    // Drain both streams and discard all views, including an outstanding view
    // on cancellation. Retains allocated buffers and lifetime statistics.
    void clear();
    CacheStats stats() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace blackwell::moe

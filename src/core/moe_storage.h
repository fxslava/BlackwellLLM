#pragma once

#include <cstddef>
#include <atomic>
#include <memory>
#include <cstdint>
#include <functional>
#include <span>
#include <stdexcept>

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
    size_t bytes_read = 0; // source bytes, excluding local alignment padding
    size_t host_experts = 0;
    size_t device_experts = 0;
    size_t writebacks = 0;
    size_t host_leases = 0; // admissions, independent of GPU LRU
};

// Admission and migration are owner-only. Workers may only read and drop
// leases. The payload can outlive cache teardown. No weak handles escape.
class HostLease {
    friend class ExpertCache;
    struct Block {
        std::atomic<size_t> readers{0};
        std::unique_ptr<uint8_t[]> data;
        explicit Block(size_t stride)
            : data(std::make_unique_for_overwrite<uint8_t[]>(stride)) {}
    };
    std::shared_ptr<Block> block_;
    std::shared_ptr<std::atomic<size_t>> completions_;
    size_t raw_ = 0;
    HostLease(std::shared_ptr<Block> block, size_t raw,
              std::shared_ptr<std::atomic<size_t>> completions)
        : block_(std::move(block)), completions_(std::move(completions)), raw_(raw) {
        block_->readers.fetch_add(1, std::memory_order_relaxed);
    }
public:
    HostLease() = default;
    HostLease(HostLease&&) noexcept = default;
    HostLease& operator=(HostLease other) noexcept {
        block_.swap(other.block_);
        completions_.swap(other.completions_);
        std::swap(raw_, other.raw_);
        return *this;
    }
    ~HostLease() {
        if (block_) block_->readers.fetch_sub(1, std::memory_order_release);
    }
    // Called once by the job leader, before dropping its lease. The
    // counter follows the logical key, even if its block is later reused.
    void record_completion() {
        if (!completions_) throw std::logic_error("MoE: missing completion counter");
        completions_->fetch_add(1, std::memory_order_relaxed);
        completions_.reset();
    }
    std::span<const uint8_t> bytes() const & {
        if (!block_) throw std::logic_error("MoE: empty lease");
        return {block_->data.get(), raw_};
    }
    std::span<const uint8_t> bytes() const && = delete;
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
    // Exclusive mode from Session B. Preload complete, opaque records once.
    // The callback fills only the raw bytes. The cache owns tail padding.
    struct Preload {
        size_t records, experts_per_layer, raw_bytes, host_budget;
        std::function<void(size_t, std::span<uint8_t>)> read;
    };
    ExpertCache(const Preload& source, size_t slots);
    static constexpr size_t aligned_stride(size_t bytes) {
        if (!bytes || bytes > kBudgetBytes / 2)
            throw std::invalid_argument("MoE: two pinned records exceed budget or empty payload");
        return (bytes + 15) & ~size_t(15);
    }
    [[nodiscard]] const uint8_t* acquire_record(size_t layer, int expert);
    size_t host_completions(size_t layer, int expert) const;
    [[nodiscard]] HostLease lease_host(size_t layer, int expert);
    bool on_device(size_t layer, int expert) const;
    size_t pinned_bytes() const;
    size_t device_bytes() const;
    ~ExpertCache();
    ExpertCache(const ExpertCache&) = delete;
    ExpertCache& operator=(const ExpertCache&) = delete;

    // Enqueue all consumers on the legacy default stream before release().
    // Disk slots fence at release, exclusive slots only at eviction.
    [[nodiscard]] ExpertView acquire(size_t layer, int expert);
    void release();

    // Drain both streams and discard all views, including an outstanding view
    // on cancellation. Return exclusive owners to RAM, retaining statistics.
    void clear();
    CacheStats stats() const noexcept;

private:
    const uint8_t* acquire_bytes(size_t layer, int expert);
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace blackwell::moe

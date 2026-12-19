#pragma once

#include <array>
#include <cstddef>
#include <cuda_runtime_api.h>
#include <memory>
#include <cstdint>
#include <functional>
#include <span>
#include <stdexcept>
#include <stop_token>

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
    size_t batches = 0, upload_bytes = 0, download_bytes = 0;
    size_t soft_evictions = 0, cancellations = 0;
    uint64_t last_hit_mask = 0;
    // Last committed batch, in demand order. Zero means no eviction.
    std::array<size_t,8> last_victim_plus_one{};
};

// Single-owner work queue. Demand wins, then earliest deadline and FIFO.
// Identical requests share a handle. A terminal handle becomes stale when
// its cell is reused. No background producer or speculative I/O.
class MigrationQueue {
public:
    static constexpr size_t capacity = 8;
    using Handle = uint64_t;
    enum class State { Stale, Queued, Active, Complete, Cancelled };
    struct Request {
        size_t key;
        uint64_t sequence, generation, deadline;
        bool demand = true;
    };
    Handle push(Request request);
    Handle next() noexcept; // activates one request, zero if none queued
    State state(Handle handle) const noexcept;
    void complete(Handle handle);
    void cancel(Handle handle);
    void clear() noexcept;

private:
    struct Entry {
        Request request{};
        Handle handle = 0;
        State state = State::Stale;
    };
    std::array<Entry, capacity> entries_{};
    Handle serial_ = 0;
};

// One engine owner. Synchronous callers hold one view on the legacy stream.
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
    static constexpr size_t kMaxMigrationSlots = 1024;
    static constexpr size_t kMaxMigrationBytes = 2048ull << 20;
    static constexpr size_t kBatch = MigrationQueue::capacity;
    enum class FaultPoint { Saved, Uploaded, Consumed, Commit };
    struct MigrationConfig {
        unsigned protection = 0;
        size_t device_budget = kBudgetBytes;
        std::function<void(FaultPoint,size_t)> inject{}; // synthetic failure after enqueue
        bool frequency = true;
    };
    ExpertCache(const Preload& source, size_t slots, MigrationConfig config);
    uint64_t begin_token(uint64_t sequence);
    // Migration mode only. A validated route has 1..kBatch unique IDs.
    // The callback enqueues consumers on the supplied nonblocking stream.
    // Pointers cannot escape it. A batch joins DMA once before publishing
    // ownership. The caller still owns completion of its compute stream.
    void migrate(size_t layer, std::span<const int> ids, cudaStream_t compute,
                 const std::function<void(size_t, const uint8_t*)>& consume,
                 std::stop_token stop = {});
    static constexpr size_t aligned_stride(size_t bytes) {
        if (!bytes || bytes > kBudgetBytes / 2)
            throw std::invalid_argument("MoE: two pinned records exceed budget or empty payload");
        return (bytes + 15) & ~size_t(15);
    }
    [[nodiscard]] const uint8_t* acquire_record(size_t layer, int expert);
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
    void init(const Preload&, size_t, const MigrationConfig*);
    const uint8_t* acquire_bytes(size_t layer, int expert);
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace blackwell::moe

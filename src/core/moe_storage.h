#pragma once

#include <array>
#include <atomic>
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
    size_t direct_bytes = 0, staged_bytes = 0, verified_records = 0;
    size_t batches = 0, upload_bytes = 0, download_bytes = 0;
    size_t soft_evictions = 0, cancellations = 0;
    uint64_t last_hit_mask = 0;
    // Last committed batch, in demand order. Zero means no eviction.
    std::array<size_t,8> last_victim_plus_one{};
    size_t host_leases = 0; // admissions, independent of GPU LRU
    size_t peak_device_experts = 0, grouped_savings = 0;
    // Transient slots are reserved separately from device_experts.
    // stream_bytes is part of upload_bytes. Wait is exposed owner time.
    size_t transient_slots = 0, stream_bytes = 0, stream_useful_bytes = 0;
    // Early readiness is sampled at GPU projection, before the next router.
    // Late reuses remain misses to the producer, but require no demand copy.
    size_t prefetch_uploads = 0, prefetch_ready = 0, prefetch_late = 0;
    uint64_t last_prefetch_mask = 0, last_late_mask = 0;
    uint64_t demand_wait_ns = 0;
    uint64_t stream_wait_ns = 0, stream_upload_ns = 0;
};

// Admission and migration are owner-only. Workers may only read and drop
// leases. The payload can outlive cache teardown. No weak handles escape.
class HostLease {
    friend class ExpertCache;
    struct Block {
        std::atomic<size_t> readers{0};
        // Aliases a final page-locked layer in direct mode. The shared
        // owner keeps that allocation alive even for an outstanding CPU lease.
        std::shared_ptr<uint8_t[]> data;
        explicit Block(std::shared_ptr<uint8_t[]> payload) : data(std::move(payload)) {}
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
    static constexpr size_t kMaxMigrationSlots = 1213;
    static constexpr size_t kMaxMigrationBytes = 2048ull << 20;
    static constexpr size_t kBatch = MigrationQueue::capacity;
    enum class FaultPoint { Saved, Uploaded, Consumed, Commit };
    struct MigrationConfig {
        unsigned protection = 0;
        size_t device_budget = kBudgetBytes;
        std::function<void(FaultPoint,size_t)> inject{}; // synthetic failure after enqueue
        bool frequency = true;
        // Qwen4 drafts only. The immutable host preload remains
        // authoritative. Device entries in this mode are disposable copies.
        bool replicate = false;
        bool stream_layers = false; // reserve two transient layer banks
        bool eager = false; // opportunistic lookahead before current layer compute
        bool serial = false; // control: issue and join at the first real layer demand
        bool elastic = false;  // Demand replicas only. Tail slabs can be returned to CUDA.
        bool early_demand = false, reclaim_banks = false, precleared = false;
        bool group_decode = false;
        bool defer_status = false;
        bool skip_merge_clear = false;
        bool split_decode = false; // issue mixed-route hits before the first upload wait
        bool query_demand = false; // one nonblocking transfer query per nonempty decode group
        bool early_shared = false;
        bool mapped_status = false;
        bool graph_decode = false;
        size_t direct_budget = 0; // zero selects the original staged path
        bool async_route = false; // optional pinned single-row grouped route readback
        bool native_experts = false; // immutable per-phase CUDA graphs
        unsigned routing = 0; // 512 early resident, 1024 device directory, 2048 hit bonus, 4096 FIFO join
        bool inline_scales = false; // decode scale bytes in native projections
    };
    ExpertCache(const Preload& source, size_t slots, MigrationConfig config);
    // Single-owner decode only. Snapshot the private projection (the
    // preceding layer can still await its status publication).
    const uint8_t* projected_base() const;
    const uint8_t* mapped_layer(size_t layer) const;
    // At most eight unowned destinations. No tag is installed until the
    // normal grouped consumer has validated the full ordered miss list.
    void stage_destinations(std::span<int> slots);
    void project_layer(int* dst, size_t layer, bool incremental) const;
    int projected_slot(size_t layer, int id) const;
    uint64_t projected_hit_mask() const noexcept;
    // A draft-only batch submission hook. Called once between the victim
    // reader waits and the new ready records. All DMA must be ordered in
    // transfer before returning, including any external graph branches.
    struct PrefetchSink {
        struct Copy { size_t slot; int id; };
        virtual void submit(size_t target, std::span<const Copy> copies, cudaStream_t transfer) = 0;
    protected:
        ~PrefetchSink() = default;
    };
    // Owner-only, between the deferred group and the next projection.
    // Returns admitted IDs padded with -1. A dry run only ranks nonresidents.
    std::array<int,kBatch> prefetch(size_t layer, size_t target, std::span<const int> candidates,
                                    size_t budget, size_t dedicated = 0, bool dry = false,
                                    PrefetchSink* sink = nullptr);
    uint64_t begin_token(uint64_t sequence, size_t rows = 1);
    // Opt into layer streaming for this generation only. Called before
    // attention/recurrence, with no route information. No-op in demand mode.
    void prepare_layer(size_t layer, std::stop_token stop = {});
    // Migration mode only. A validated route has 1..kBatch unique IDs.
    // The callback enqueues consumers on the supplied nonblocking stream.
    // Pointers cannot escape it. A batch joins DMA once before publishing
    // ownership. The caller still owns completion of its compute stream.
    // Multirow batches carry a nonempty bitmask of actual rows for each ID.
    struct RowUse { unsigned count, last; }; // zero-based last token within generation
    // A group holds all eight distinct reservations until its common
    // consumer has been enqueued. The owner joins that stream before
    // publication. All pointers are borrowed only during this callback.
    using GroupConsumer = std::function<void(std::span<const uint8_t* const>)>;
    // For mixed eight-record groups only. Invoked after transfer submission
    // but before after_submit, so only inputs ready at route visibility may
    // be used. Non-resident pointers are null. The final group callback is
    // still responsible for completing the group and any status download.
    using ResidentConsumer = std::function<void(std::span<const uint8_t* const>, unsigned)>;
    // GPU projection only. A non-null empty miss span is all hits. A
    // null span selects ordinary CPU dispatch. For the FIFO join, after_submit
    // must fence the producer stream containing the provisional hit readers.
    // Explicit projected decode only. Producer work uses the legacy FIFO.
    // The control retains same-stream joins to measure their cost.
    enum class GroupStream { expert, producer_control, producer };
    void migrate(size_t layer, std::span<const int> ids, cudaStream_t compute,
                 const std::function<void(size_t, const uint8_t*)>& consume,
                 std::stop_token stop = {}, std::span<const uint8_t> row_masks = {},
                 std::span<const RowUse> usage = {},
                 const std::function<void()>& after_submit = {},
                 const GroupConsumer& group = {}, const ResidentConsumer& residents = {},
                 std::span<const int> projected_misses = {}, unsigned cpu_mask = 0,
                 std::span<const int> staged = {}, unsigned mapped_mask = 0,
                 GroupStream schedule = GroupStream::expert);
    // Immutable for the entire lifetime of the fixed replicated cache.
    const uint8_t* pinned_replica(size_t layer, int expert) const;
    // For a reserved speculative slot on the cache transfer FIFO only.
    // The owner enqueues the prior-reader wait and subsequent ready record.
    void upload_record(size_t target, int id, size_t slot, cudaStream_t transfer) const;
    static constexpr size_t aligned_stride(size_t bytes) {
        if (!bytes || bytes > kBudgetBytes / 2)
            throw std::invalid_argument("MoE: two pinned records exceed budget or empty payload");
        return (bytes + 15) & ~size_t(15);
    }
    [[nodiscard]] const uint8_t* acquire_record(size_t layer, int expert);
    // Exclusive mode only. Leases may overlap unrelated migrations. The
    // owner records policy use only after the CPU row has succeeded.
    [[nodiscard]] HostLease lease_host(size_t layer, int expert);
    size_t host_completions(size_t layer, int expert) const;
    void touch_host(size_t layer, int expert);
    bool early_demand() const noexcept;
    bool precleared() const noexcept;
    size_t free_slots() const;
    static constexpr size_t slab_slots = 16;
    void resize_replicas(size_t slots);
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
    // A deferred replica group owns its slots until this call succeeds.
    // The pinned status buffer remains live and immutable through the join.
    // Wave 18. Each row leases the chosen eight slots through the token
    // fence. A failed submission or validation requires clear() after drain.
    struct OracleRow {
        int table[256];
        unsigned copied;
    };
    void issue_oracle(size_t layer, std::span<const unsigned char,8> ids, OracleRow& row,
                      cudaEvent_t release, cudaEvent_t ready);
    void finish_oracle();
    bool pending_group() const noexcept;
    void finish_group(std::span<const int> status, std::stop_token stop = {});
    CacheStats stats() const noexcept;

private:
    void init(const Preload&, size_t, const MigrationConfig*);
    const uint8_t* acquire_bytes(size_t layer, int expert);
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace blackwell::moe

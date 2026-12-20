#pragma once

#include "memory_pool.h"
#include "kernels/kv_view.cuh"
#include <algorithm>
#include <climits>
#include <memory>
#include <mutex>
#include <utility>

namespace blackwell::kv {

struct Geometry {
    size_t layers, capacity, page_rows, row_bytes, packed_row_bytes, tile_rows;
    bool ram;
};
struct Budget {
    size_t device = SIZE_MAX, pinned = SIZE_MAX, host = SIZE_MAX;
};
struct Traffic {
    size_t h2d = 0, d2h = 0, cow = 0, packed = 0;
    uint64_t requests = 0, hits = 0, faults = 0, evictions = 0, fault_ns = 0;
    uint64_t prefetches = 0, useful = 0, tiled_queries = 0, payload_h2d = 0;
    size_t peak_device = 0, peak_pinned = 0; // live page bytes, excluding fixed scratch
    size_t live_device = 0, live_pinned = 0;
    size_t available_device = 0, available_pinned = 0; // free payload, not releasable arenas
};

namespace pages {
inline size_t add(size_t a, size_t b) {
    if (b > SIZE_MAX-a) throw std::overflow_error("KV addition");
    return a+b;
}
inline size_t mul(size_t a, size_t b) {
    if (a && b > SIZE_MAX/a) throw std::overflow_error("KV product");
    return a*b;
}

struct Slot {
    unsigned char* ptr;
    size_t bytes;
    bool pinned;
    size_t refs = 0;
    uint64_t version = 0;
    Slot* next = nullptr;
};
struct Ref {
    Slot* slot = nullptr;
    uint64_t version = 0;
    unsigned char* get() const {
        if (!slot || slot->version != version) throw std::logic_error("Stale KV slot");
        return slot->ptr;
    }
};
struct Binding {
    Ref original, packed;
    size_t rows = 0;
};
struct Work {
    Binding target;
    Ref active;
    size_t index = 0;
};

// Fixed arenas and an intrusive free list per payload class. The last lease
// may outlive the session. No heap activity on reserve, release or rollback.
struct Pool {
    std::mutex mutex;
    DeviceBuffer<unsigned char> gpu;
    PinnedHostPool host;
    std::vector<Slot> slots;
    Slot *device = nullptr, *ram = nullptr, *packed = nullptr;
    size_t device_live = 0, pinned_live = 0;
    uint64_t generation = 0;

    void init(Slot*& list, size_t count, size_t bytes, unsigned char* ptr, bool pinned) {
        for (size_t i = 0; i < count; ++i) {
            slots.push_back({ptr+i*bytes, bytes, pinned, 0, 0, list});
            list = &slots.back();
        }
    }
    Ref take(Slot*& list, Traffic& stats) {
        if (!list || generation == UINT64_MAX) throw std::runtime_error("KV pool exhausted");
        Slot* s = list;
        list = s->next;

        s->refs = 1;
        s->version = ++generation;
        auto& current = s->pinned ? pinned_live : device_live;
        auto& peak = s->pinned ? stats.peak_pinned : stats.peak_device;
        current += s->bytes;
        peak = (std::max)(peak, current);
        return {s, s->version};
    }
    void release(Ref& ref, bool encoded = false) noexcept {
        auto* s = ref.slot;
        if (!s) return;
        if (s->version != ref.version || !s->refs) std::terminate();
        ref = {};
        if (--s->refs) return;
        auto& list = encoded ? packed : (s->pinned ? ram : device);
        (s->pinned ? pinned_live : device_live) -= s->bytes;
        s->next = list;
        list = s;
    }
};
} // namespace pages

class Lease {
    friend class PageStore;
    std::shared_ptr<pages::Pool> pool_;
    pages::Ref ref_;
    size_t rows_;
    bool packed_;

    Lease(std::shared_ptr<pages::Pool> pool, pages::Ref ref, size_t rows, bool packed)
        : pool_(std::move(pool)), ref_(ref), rows_(rows), packed_(packed) {
        if (!ref.slot || ref.slot->refs == SIZE_MAX) throw std::logic_error("Unavailable KV page");
        ++ref.slot->refs;
    }
public:
    Lease(Lease&& other) noexcept : pool_(std::move(other.pool_)),
        ref_(std::exchange(other.ref_, {})), rows_(other.rows_), packed_(other.packed_) {}
    ~Lease() {
        if (pool_) {
            std::lock_guard lock(pool_->mutex);
            pool_->release(ref_, packed_);
        }
    }
    const void* data() const { return ref_.get(); }
    size_t rows() const { return rows_; }
    bool pinned() const { return ref_.slot && ref_.slot->pinned; }
    uint64_t version() const { return ref_.version; }
};

// A single writer owns an append transaction on one stream. External readers
// acquire committed versions under a lock, and retain them through last use.
// Device, pinned and packed slots are independent of (layer, logical page).
class PageStore {
    using Ref = pages::Ref;
    struct Plan {
        size_t count, pages, stride, jobs, gpu, ram, encoded, status, slots;
        Budget bytes;
    };
    static Plan plan(Geometry g) {
        using pages::add;
        using pages::mul;
        if (!g.layers || !g.capacity || !g.page_rows || g.page_rows > INT_MAX ||
            !g.tile_rows || !g.row_bytes || g.row_bytes % 2 || g.packed_row_bytes % 4)
            throw std::invalid_argument("KV geometry");
        const auto n = 1+(g.capacity-1)/g.page_rows;
        const auto count = mul(n, g.layers);
        const auto stride = (std::min)(n, 1 + add(g.tile_rows-1,g.page_rows-1)/g.page_rows);
        const auto jobs = mul(g.layers,stride);
        // Spare tail per layer allows COW while one prior version is pinned.
        const auto gpu = add(g.ram ? jobs : count, g.layers);
        const auto ram = g.ram ? count : 0;
        const auto encoded = g.packed_row_bytes ? count : 0;
        const auto slots = add(add(gpu, ram), encoded);
        const auto bytes = mul(g.page_rows,g.row_bytes);
        const auto packed = mul(g.page_rows,g.packed_row_bytes);
        const auto staging = g.ram ? mul(bytes,n) : 0;
        const auto status = encoded ? mul(jobs,sizeof(int)) : 0;
        const auto device = add(add(mul(bytes,gpu),mul(packed,encoded)),add(staging,status));
        const auto pinned = add(mul(ram,bytes),status);
        const auto metadata = add(add(mul(slots,sizeof(pages::Slot)),mul(count,sizeof(pages::Binding))),
            add(mul(jobs,sizeof(pages::Work)),mul(g.layers,sizeof(size_t))));
        return {count,n,stride,jobs,gpu,ram,encoded,status,slots,
            {device,pinned,add(metadata,sizeof(PageStore)+sizeof(pages::Pool))}};
    }
    Geometry g_;
    Plan p_;
    cudaStream_t stream_;
    cudaEvent_t ready_ = nullptr;
    std::shared_ptr<pages::Pool> pool_;
    std::vector<pages::Binding> live_;
    std::vector<pages::Work> pending_;
    std::vector<size_t> next_;
    Traffic stats_;
    int *status_ = nullptr, *result_ = nullptr;
    unsigned char* staging_ = nullptr;
    size_t position_ = 0, end_ = 0, staged_layer_ = SIZE_MAX;
    bool active_ = false, sealed_ = false, healthy_ = true;

    pages::Work& work(size_t layer, size_t page) {
        return pending_[layer*p_.stride + (page-position_/g_.page_rows)];
    }
    void clear_pending() noexcept {
        staged_layer_ = SIZE_MAX;
        for (auto& w : pending_) {
            pool_->release(w.active);
            pool_->release(w.target.original);
            pool_->release(w.target.packed,true);
            w = {};
        }
        active_ = sealed_ = false;
    }

public:
    static Budget estimate(Geometry geometry) { return plan(geometry).bytes; }

    explicit PageStore(Geometry g, Budget budget = {}, cudaStream_t stream = nullptr)
        : g_(g), p_(plan(g)), stream_(stream) {
        if (p_.bytes.device > budget.device || p_.bytes.pinned > budget.pinned ||
            p_.bytes.host > budget.host) throw std::length_error("KV budget");
        pool_ = std::make_shared<pages::Pool>();
        auto& pool = *pool_;
        pool.slots.reserve(p_.slots);
        live_.resize(p_.count);
        pending_.resize(p_.jobs);
        next_.resize(g.layers);
        pool.gpu.allocate(p_.bytes.device);
        pool.host.reserve(p_.bytes.pinned);
        const auto bytes = g.page_rows*g.row_bytes;
        auto* gpu = pool.gpu.get();
        auto* host = static_cast<unsigned char*>(pool.host.base());
        // Status words first to maintain alignment even for odd BF16 widths.
        status_ = reinterpret_cast<int*>(gpu);
        result_ = reinterpret_cast<int*>(host);
        gpu += p_.status;
        if (host) host += p_.status;
        pool.init(pool.packed,p_.encoded,g.page_rows*g.packed_row_bytes,gpu,false);
        gpu += p_.encoded*g.page_rows*g.packed_row_bytes;
        pool.init(pool.device,p_.gpu,bytes,gpu,false);
        staging_ = gpu + p_.gpu*bytes;
        pool.init(pool.ram,p_.ram,bytes,host,true);
        CUDA_CHECK_THROW(cudaEventCreateWithFlags(&ready_,cudaEventDisableTiming));
    }
    PageStore(const PageStore&) = delete;
    PageStore& operator=(const PageStore&) = delete;
    ~PageStore() {
        cancel();
        cudaEventDestroy(ready_);
    }
    size_t position() const noexcept { return position_; }
    // Sample on the writer thread. Readers may concurrently drop leases.
    Traffic stats() const {
        std::lock_guard lock(pool_->mutex);
        auto t = stats_;
        t.live_device = pool_->device_live;
        t.live_pinned = pool_->pinned_live;
        const auto staging = g_.ram ? p_.pages*g_.page_rows*g_.row_bytes : 0;
        t.available_device = p_.bytes.device - p_.status - staging - t.live_device;
        t.available_pinned = p_.bytes.pinned - p_.status - t.live_pinned;
        return t;
    }
    Lease lease(size_t layer, size_t page, bool packed = false) const {
        std::lock_guard lock(pool_->mutex);
        if (layer >= g_.layers || page >= p_.pages) throw std::out_of_range("KV lease");
        auto& b = live_[layer*p_.pages+page];
        return Lease(pool_,packed ? b.packed : b.original,b.rows,packed);
    }
    // The writer must cancel on any exception, including partial reservation.
    void begin(size_t start, size_t rows) {
        if (!healthy_ || active_ || start != position_ || !rows || rows > g_.tile_rows ||
            rows > g_.capacity-start) throw std::logic_error("KV tile");
        std::lock_guard lock(pool_->mutex);
        end_ = start+rows;
        active_ = true;
        for (size_t layer = 0; layer < g_.layers; ++layer) {
            next_[layer] = start;
            for (size_t page = start/g_.page_rows; page <= (end_-1)/g_.page_rows; ++page) {
                auto& w = work(layer,page);
                w.index = layer*p_.pages+page;
                const auto& b = live_[w.index];
                w.target.rows = (std::min)(g_.page_rows,end_-page*g_.page_rows);
                if (b.rows && b.original.slot->refs == 1) {
                    // Grow beyond the visible prefix. Readers arriving after
                    // this point can only lease the frozen shorter extent.
                    w.active = b.original;
                    ++w.active.slot->refs;
                } else {
                    w.active = pool_->take(pool_->device,stats_);
                    if (b.rows) {
                        auto bytes = b.rows*g_.row_bytes;
                        CUDA_CHECK_THROW(cudaMemcpyAsync(w.active.get(),b.original.get(),
                            bytes,cudaMemcpyDeviceToDevice,stream_));
                        stats_.cow += bytes;
                    }
                }
                if (w.target.rows == g_.page_rows) {
                    if (g_.ram) w.target.original = pool_->take(pool_->ram,stats_);
                    if (g_.packed_row_bytes) w.target.packed = pool_->take(pool_->packed,stats_);
                }
            }
        }
    }

    void* append(size_t layer, size_t position) {
        if (!active_ || sealed_ || layer >= g_.layers || next_[layer] != position || position >= end_)
            throw std::logic_error("KV append");
        ++next_[layer];
        return work(layer,position/g_.page_rows).active.get() + (position%g_.page_rows)*g_.row_bytes;
    }

    // The returned pointers are valid through the next describe on this
    // stream. Enqueue consumption first. No staged address is a host pointer.
    void describe(size_t layer, size_t end, bool allow_packed, PageView* table) {
        if (!active_ || sealed_ || layer >= g_.layers || end <= position_ || end > next_[layer] || !table)
            throw std::logic_error("KV coverage");
        // Sealed history is immutable throughout this tile. Reuse a complete
        // original prefix only on the same stream and layer. A failed or
        // packed description may leave arbitrary holes in the staging area.
        const bool reuse = std::exchange(staged_layer_,SIZE_MAX) == layer;
        for (size_t page = 0; page <= (end-1)/g_.page_rows; ++page) {
            const int rows = static_cast<int>((std::min)(g_.page_rows,end-page*g_.page_rows));
            if (page >= position_/g_.page_rows) {
                table[page] = {work(layer,page).active.get(),rows,Format::bf16};
                continue;
            }
            const auto& b = live_[layer*p_.pages+page];
            if (allow_packed && b.packed.slot) {
                table[page] = {b.packed.get(),rows,Format::int8};
                continue;
            }
            auto* src = b.original.get();
            if (b.original.slot->pinned) {
                const auto bytes = g_.page_rows*g_.row_bytes;
                auto* dst = staging_+page*bytes;
                if (!reuse) {
                    CUDA_CHECK_THROW(cudaMemcpyAsync(dst,src,bytes,cudaMemcpyHostToDevice,stream_));
                    stats_.h2d += bytes;
                }
                src = dst;
            }
            table[page] = {src,rows,Format::bf16};
        }
        if (g_.ram && !allow_packed) staged_layer_ = layer;
    }

    // The packer initializes its device status word. All source and target
    // versions stay pinned through the single tile-level completion event.
    template<class Pack, class Prepare>
    void seal(Pack&& pack, Prepare&& prepare) {
        if (!active_ || sealed_ || !std::all_of(next_.begin(),next_.end(),
                [&](size_t n) { return n == end_; })) throw std::logic_error("Incomplete KV tile");
        // Enqueue caller status inside the transaction so the completion
        // event covers success and cancel drains a partial seal.
        prepare(stream_);
        size_t packed_count = 0;
        for (size_t i = 0; i < pending_.size(); ++i) {
            const auto& w = pending_[i];
            if (w.target.original.slot) {
                const auto bytes = g_.page_rows*g_.row_bytes;
                CUDA_CHECK_THROW(cudaMemcpyAsync(w.target.original.get(),w.active.get(),
                    bytes,cudaMemcpyDeviceToHost,stream_));
                stats_.d2h += bytes;
            }
            if (w.target.packed.slot) {
                CUDA_CHECK_THROW(pack(static_cast<const void*>(w.active.get()),static_cast<void*>(w.target.packed.get()),
                    static_cast<int>(g_.page_rows),status_+packed_count++,stream_));
                stats_.packed += g_.page_rows*g_.packed_row_bytes;
            }
        }
        if (packed_count) {
            CUDA_CHECK_THROW(cudaMemcpyAsync(result_,status_,packed_count*sizeof(int),cudaMemcpyDeviceToHost,stream_));
            stats_.d2h += packed_count*sizeof(int);
        }
        CUDA_CHECK_THROW(cudaEventRecord(ready_,stream_));
        sealed_ = true;
    }
    template<class Pack>
    void seal(Pack&& pack) {
        seal(std::forward<Pack>(pack),[](cudaStream_t){});
    }
    void seal() {
        if (g_.packed_row_bytes) throw std::logic_error("Missing KV packer");
        seal([](const void*,void*,int,int*,cudaStream_t){ return cudaErrorInvalidValue; });
    }

    // Verify every ticket before publishing any layer. The caller's tile
    // fence already covers this event. An early commit attempt cannot block.
    // An optional pinned consumer status must be copied on this stream
    // before the seal event. Check readiness before dereferencing on early calls.
    void commit(const int* consumer_status = nullptr) {
        if (!sealed_) throw std::logic_error("Unsealed KV tile");
        CUDA_CHECK_THROW(cudaEventQuery(ready_));
        if (consumer_status && *consumer_status) throw std::runtime_error("Invalid KV consumer status");
        std::lock_guard lock(pool_->mutex);
        size_t packed_count = 0;
        for (size_t i = 0; i < pending_.size(); ++i) {
            const auto& w = pending_[i];
            if (!w.active.slot) continue;
            (void)w.active.get();
            if (w.target.packed.slot && result_[packed_count++]) throw std::runtime_error("Invalid KV encoding");
        }
        for (auto& w : pending_) {
            if (!w.active.slot) continue;
            auto& b = live_[w.index];
            pool_->release(b.original);
            if (!w.target.original.slot) w.target.original = std::exchange(w.active,{});
            b = std::exchange(w.target,{});
        }
        position_ = end_;
        clear_pending();
    }
    bool cancel() noexcept {
        if (active_) {
            if (cudaStreamSynchronize(stream_) != cudaSuccess) healthy_ = false;
            if (healthy_) {
                std::lock_guard lock(pool_->mutex);
                clear_pending();
            }
        }
        return healthy_;
    }
    void reset() {
        if (!cancel()) throw std::runtime_error("KV stream drain failed");
        std::lock_guard lock(pool_->mutex);
        for (auto& b : live_) {
            pool_->release(b.original);
            pool_->release(b.packed,true);
            b = {};
        }
        position_ = 0;
    }
};
} // namespace blackwell::kv

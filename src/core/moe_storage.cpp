#include "operation_cancelled.h"
#include "moe_storage.h"
#include "moe_policy.h"
#include "moe_dma.h"
#ifdef BLACKWELL_QSA_RESEARCH
#include "kernels/q4_wide.h"
#else
#define QSA_RANGE(label) ((void)0)
#endif
#include "memory_pool.h"  // PinnedHostPool, DeviceBuffer, ModelConfig, SafetensorsLoader

#include <algorithm>
#include <bit>
#include <bitset>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <future>
#include <cstring>
#include <climits>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace blackwell::moe {

MigrationQueue::Handle MigrationQueue::push(Request request) {
    Entry* idle = nullptr;
    Entry* discard = nullptr;
    for (auto& e : entries_) {
        auto& pending = e.request;
        if (e.state != State::Queued && e.state != State::Active) {
            if (!idle || e.handle < idle->handle) idle = &e;
        } else if (pending.key == request.key && pending.sequence == request.sequence &&
                   pending.generation == request.generation) {
            pending.demand |= request.demand;
            pending.deadline = (std::min)(pending.deadline, request.deadline);
            return e.handle;
        } else if (e.state == State::Queued && !pending.demand &&
                   (!discard || pending.deadline >= discard->request.deadline)) {
            discard = &e;
        }
    }
    if (!idle && request.demand) idle = discard;
    if (!idle) throw std::length_error("MoE: migration queue full");
    if (serial_ == UINT64_MAX) throw std::overflow_error("MoE: migration handle exhausted");
    *idle = {request, ++serial_, State::Queued};
    return serial_;
}

MigrationQueue::Handle MigrationQueue::next() noexcept {
    const auto priority = [](const Entry& e) {
        return std::tuple{!e.request.demand, e.request.deadline, e.handle};
    };
    Entry* best = nullptr;
    for (auto& e : entries_)
        if (e.state == State::Queued && (!best || priority(e) < priority(*best))) best = &e;
    if (!best) return 0;
    best->state = State::Active;
    return best->handle;
}

MigrationQueue::State MigrationQueue::state(Handle handle) const noexcept {
    for (const auto& e : entries_) if (e.handle == handle) return e.state;
    return State::Stale;
}

void MigrationQueue::complete(Handle handle) {
    for (auto& e : entries_) {
        if (e.handle == handle && e.state == State::Active) {
            e.state = State::Complete;
            return;
        }
    }
    throw std::logic_error("MoE: no active migration");
}

void MigrationQueue::cancel(Handle handle) {
    for (auto& e : entries_) {
        if (e.handle == handle && (e.state == State::Queued || e.state == State::Active)) {
            e.state = State::Cancelled;
            return;
        }
    }
    throw std::logic_error("MoE: no pending migration");
}

void MigrationQueue::clear() noexcept {
    for (auto& e : entries_)
        if (e.state == State::Queued || e.state == State::Active) e.state = State::Cancelled;
}

namespace {

struct Bank {
    TensorEntry gate_up;
    TensorEntry down;
};

void check_tensor(const TensorEntry& entry, const std::vector<size_t>& shape, size_t bytes) {
    // The loader already checks offsets against its header. Validate tensor
    // extent as well, so one invalid stride cannot escape into the next bank.
    if (entry.dtype != "BF16" || entry.shape != shape || entry.byte_size != bytes)
        throw std::runtime_error("MoE: inconsistent BF16 expert geometry for " + entry.name);
    const auto path = std::filesystem::path(entry.file_path);
    if (path.extension() != ".safetensors")
        throw std::runtime_error("MoE: expected a complete safetensors shard for " + entry.name);
    const auto length = std::filesystem::file_size(path);
    if (length > static_cast<uintmax_t>((std::numeric_limits<std::streamoff>::max)()) ||
        entry.file_offset > length || bytes > length - entry.file_offset)
        throw std::runtime_error("MoE: invalid expert range in " + entry.file_path);
}

// Group by physical file, including case aliases and hard links. Check
// half-open intervals across both selections before any cache allocation.
class ShardRanges {
    using Interval = std::pair<size_t, size_t>;
    std::map<std::string, size_t> groups_;
    std::vector<std::vector<Interval>> ranges_;
public:
    void add(const TensorEntry& t) {
        auto [it, fresh] = groups_.try_emplace(t.file_path, ranges_.size());
        if (fresh) {
            for (const auto& [path, group] : groups_) {
                if (path != t.file_path && std::filesystem::equivalent(path, t.file_path)) {
                    it->second = group;
                    break;
                }
            }
            if (it->second == ranges_.size()) ranges_.emplace_back();
        }
        // The loader already checks the file bounds. Recheck against the
        // current size to cover truncation since the metadata was read.
        const auto size = std::filesystem::file_size(t.file_path);
        if (!t.byte_size || t.file_offset > size || t.byte_size > size - t.file_offset)
            throw std::runtime_error("MoE: invalid range for " + t.name);
        ranges_[it->second].emplace_back(t.file_offset, t.file_offset + t.byte_size);
    }
    void validate() {
        for (auto& ranges : ranges_) {
            std::sort(ranges.begin(), ranges.end());
            for (size_t i = 1; i < ranges.size(); ++i)
                if (ranges[i].first < ranges[i - 1].second)
                    throw std::runtime_error("MoE: overlapping tensor ranges in a shard");
        }
    }
};

std::vector<Bank> collect_banks(const ModelConfig& cfg, const SafetensorsLoader& experts,
                                const SafetensorsLoader* resident = nullptr) {
    ShardRanges ranges;
    if (resident)
        for (const auto& key : resident->list_tensors()) ranges.add(resident->get_tensor(key));
    const size_t h = cfg.hidden_dim, i = cfg.moe.intermediate_dim, e = cfg.moe.num_experts;
    const size_t down_bytes = ExpertCache::bytes_per_expert(cfg) / 3;
    if (!cfg.num_layers || !e || e > (std::numeric_limits<size_t>::max)() / (2 * down_bytes))
        throw std::invalid_argument("MoE: empty or oversized expert banks");

    std::vector<Bank> banks;
    for (size_t layer = 0; layer < cfg.num_layers; ++layer) {
        const auto prefix = cfg.weight_prefix + "layers." + std::to_string(layer) + ".mlp.experts.";
        const auto& gate = experts.get_tensor(prefix + "gate_up_proj");
        const auto& down = experts.get_tensor(prefix + "down_proj");
        check_tensor(gate, {e, 2 * i, h}, e * 2 * down_bytes);
        check_tensor(down, {e, h, i}, e * down_bytes);
        ranges.add(gate);
        ranges.add(down);
        banks.push_back({gate, down});
    }
    ranges.validate();
    return banks;
}

void read_slice(const TensorEntry& entry, size_t expert, size_t bytes, uint8_t* dst) {
    // Expert ID, product and bounds were checked before seeking. Re-open on
    // demand so a missing/truncated shard cannot be masked by a stale handle.
    std::ifstream in(entry.file_path, std::ios::binary);
    const auto offset = static_cast<std::streamoff>(entry.file_offset + expert * bytes);
    if (!in.seekg(offset).read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(bytes)))
        throw std::runtime_error("MoE: cannot read " + entry.name + " expert " +
                                 std::to_string(expert) + " from " + entry.file_path);
}

struct Event {
    cudaEvent_t value = nullptr;
    Event() { CUDA_CHECK_THROW(cudaEventCreateWithFlags(&value, cudaEventDisableTiming)); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
    ~Event() { cudaEventDestroy(value); }
};

struct Slot {
    Event last_use;
    size_t layer = 0;
    int expert = -1;
    uint64_t stamp = 0;
};

constexpr size_t empty_key = SIZE_MAX;

struct LayerStream {
    using Clock = std::chrono::steady_clock;
    static uint64_t elapsed(Clock::time_point start) {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
    }

    Event last_use[2], copied[2];
    int device = 0;
    size_t requested = empty_key, pending = empty_key, ready = empty_key;
    struct Upload { size_t bytes; uint64_t ns; bool cancelled; };
    std::shared_future<Upload> worker, queued;
    std::vector<uint8_t> used;
    explicit LayerStream(size_t count) : used(count) { CUDA_CHECK_THROW(cudaGetDevice(&device)); }

    void drain() {
        if (worker.valid()) worker.wait();
        if (queued.valid()) queued.wait();
        worker = std::shared_future<Upload>{};
        queued = std::shared_future<Upload>{};
        pending = empty_key;
    }

    void join(CacheStats& counters, bool discard) {
        if (!worker.valid()) return;
        const auto start = Clock::now();
        const auto result = worker.get();
        counters.stream_wait_ns += elapsed(start);
        counters.stream_upload_ns += result.ns;
        counters.upload_bytes += result.bytes;
        counters.stream_bytes += result.bytes;
        worker = std::move(queued);
        pending = worker.valid() ? pending+1 : empty_key;
        if (result.cancelled && !discard)
            throw OperationCancelled("MoE: cancelled layer upload");
    }
};

// Extra state only for the opt-in exclusive scheduler. Device addresses
// and all RAM owners still belong to ExpertCache::Impl.
struct Migration {
    struct Move {
        size_t slot = 0, key = empty_key, victim = empty_key;
        bool saved = false;
        Event downloaded, ready;
    };
    ExpertCache::MigrationConfig config;
    ExpertPolicy policy;
    MigrationQueue queue;
    std::array<Move,ExpertCache::kBatch> moves;
    std::vector<size_t> keys; // projected slot map, never externally visible
    std::vector<size_t> by_key; // inverse projection for the fixed, reclaimable pool
    uint64_t sequence = 0, generation = 0;
    size_t rows = 0;
    bool active = false, poisoned = false;
    cudaEvent_t pending = nullptr; // borrowed terminal slot event
    std::array<MigrationQueue::Handle,ExpertCache::kBatch> pending_handles{};
    uint64_t pending_hits = 0;
    unsigned pending_cpu = 0;
    size_t pending_soft = 0;
    cudaStream_t download = nullptr;

    Migration(size_t records, size_t capacity, const ExpertCache::MigrationConfig& options)
        : config(options), policy(records, options.protection, options.frequency),
          keys(capacity,empty_key), by_key(options.reclaim_banks ? records : 0,empty_key) {
        if (options.routing & 2048) policy.enable_hit_bonus();
        CUDA_CHECK_THROW(cudaStreamCreateWithFlags(&download, cudaStreamNonBlocking));
    }
    ~Migration() { cudaStreamDestroy(download); }

    size_t lookup(size_t key) const {
        if (!by_key.empty()) return by_key[key] == empty_key ? keys.size() : by_key[key];
        return size_t(std::find(keys.begin(),keys.end(),key) - keys.begin());
    }

    // Only the owner sees projected entries. External lookup is barred until
    // publication. Aborting a replica batch invalidates both maps in clear().
    void assign_slot(size_t i, size_t key) noexcept {
        if (!by_key.empty()) {
            if (keys[i] != empty_key) by_key[keys[i]] = empty_key;
            if (key != empty_key) by_key[key] = i;
        }
        keys[i] = key;
    }

    // An earlier rank has released its hard lease before we can select
    // again. The slot event still protects the queued device consumer.
    size_t select(size_t key) const {
        if (!by_key.empty() && by_key[key] != empty_key) return by_key[key];
        size_t best = 0;
        for (size_t i = 0; i < keys.size(); ++i) {
            if (keys[i] == key) return i;
            if (keys[best] != empty_key &&
                (keys[i] == empty_key || policy.prefer_victim(keys[i], keys[best]))) best = i;
        }
        return best;
    }

    using Reserved = std::bitset<ExpertCache::kMaxMigrationSlots>;
    // Predicted keys are private leases through their target layer. The
    // slot event covers first the upload and then, if consumed, the reader.
    struct Forecast {
        size_t count = 0;
        std::array<size_t,ExpertCache::kBatch> slots{};
        bool projected = false;
    };
    std::array<Forecast,40> forecasts{};
    Reserved leased{}, invisible{};
    // A bit denotes a slot whose last ordinary reader has already been
    // joined on the transfer stream. Continuous execution does not issue
    // any further slot events while these bits remain valid.
    Reserved joined_oracle{};
    bool oracle_epoch=false;
    void leave_oracle() {
        if (oracle_epoch) joined_oracle.reset();
        oracle_epoch=false;
    }
    size_t dedicated = 0;
    size_t select_victim(const Reserved& reserved, bool bonus, size_t first = 0,
                         size_t end = SIZE_MAX, size_t avoid_layer = empty_key) const {
        size_t best = keys.size();
        end = (std::min)(end,keys.size());
        for (size_t i = first; i < end; ++i) {
            if (reserved[i]) continue;
            if (avoid_layer != empty_key && keys[i]!=empty_key && keys[i]/256==avoid_layer) continue;
            if (keys[i] == empty_key) return i;
            if (best == keys.size() || (bonus ? policy.prefer_decode_victim(keys[i],keys[best])
                                             : policy.prefer_victim(keys[i],keys[best]))) best = i;
        }
        if (best == keys.size() && avoid_layer == empty_key) throw std::logic_error("MoE: no unleased demand slot");
        return best;
    }

};

} // namespace

size_t ExpertCache::bytes_per_expert(const ModelConfig& cfg) {
    // Three [H,I] matrices at two bytes per scalar.
    if (!cfg.hidden_dim || !cfg.moe.intermediate_dim ||
        cfg.hidden_dim > (std::numeric_limits<size_t>::max)() / 6 / cfg.moe.intermediate_dim)
        throw std::invalid_argument("MoE: invalid hidden or intermediate dimension");
    return 6 * cfg.hidden_dim * cfg.moe.intermediate_dim;
}

void ExpertCache::validate(const ModelConfig& cfg, const SafetensorsLoader& experts,
                           const SafetensorsLoader* resident) {
    (void)collect_banks(cfg, experts, resident);
}

struct ExpertCache::Impl {
    const std::vector<Bank> banks;
    const size_t count;
    std::vector<std::shared_ptr<HostLease::Block>> host;
    std::shared_ptr<std::atomic<size_t>[]> completions;
    size_t raw = 0;
    Slot* restore = nullptr; // victim saved in pinned memory if H2D fails
    const size_t stride;
    DeviceBuffer<uint8_t> device;
    std::vector<DeviceBuffer<uint8_t>> slabs;
    // Direct replicas have no staging arena. HostLease blocks share their
    // layer's page-locked allocation and own its release after DMA drains.
    const size_t direct_bytes = 0;
    PinnedHostPool pinned;
    std::vector<Slot> slots;
    // Two host buffers, up to 8 expert ranges each. Alternate halves on
    // misses, with an independent DMA completion event per range.
    std::vector<Event> copied;
    cudaStream_t transfer = nullptr;
    size_t decode_chunk_bytes = 0;
    size_t next_host = 0;
    Slot* borrowed = nullptr;
    bool faulted = false;
    CacheStats counters;
    std::unique_ptr<Migration> migration;
    std::unique_ptr<LayerStream> pipeline;

    Impl(const ModelConfig& cfg, const SafetensorsLoader& experts, size_t capacity)
        : banks(collect_banks(cfg, experts)), count(cfg.moe.num_experts),
          stride(bytes_per_expert(cfg)), device(capacity * stride),
          pinned(2 * std::min<size_t>(capacity, 8) * stride), slots(capacity),
          copied(pinned.capacity() / stride) {
        // Last potentially throwing operation. Members own all earlier allocations.
        CUDA_CHECK_THROW(cudaStreamCreateWithFlags(&transfer, cudaStreamNonBlocking));
    }

    Impl(const Preload& source, size_t capacity, const MigrationConfig* config)
        : count(source.experts_per_layer), host(source.records),
          completions(std::make_shared<std::atomic<size_t>[]>(source.records)), raw(source.raw_bytes),
          stride(aligned_stride(source.raw_bytes)),
          device(config && config->elastic ? 0 : capacity * stride),
          direct_bytes(config && config->direct_budget ? source.records * stride : 0),
          pinned(direct_bytes ? 0 : 2 * (config ? kBatch : 1) * stride),
          slots(capacity - (config && config->stream_layers && !config->reclaim_banks ? 2 * count : 0)) {
        std::string priority;
#ifdef BLACKWELL_Q4_DRAFTS
        if (config && direct_bytes && config->routing==6656 && config->native_experts) {
            decode_chunk_bytes = detail::decode_chunk(std::getenv("BW18_CHUNK_KIB"));
            if (const auto* setting=std::getenv("BW18_DMA_PRIORITY")) priority=setting;
            if (!priority.empty() && priority!="high" && priority!="low")
                throw std::invalid_argument("BW18_DMA_PRIORITY must be high or low");
        }
#endif
        if (config && config->elastic) {
            slabs.reserve((capacity+slab_slots-1)/slab_slots);
            for (size_t i=0; i<capacity; i+=slab_slots)
                slabs.emplace_back((std::min)(slab_slots,capacity-i)*stride);
        }
        if (config) migration = std::make_unique<Migration>(source.records, slots.size(), *config);
        if (config && config->stream_layers) {
            pipeline = std::make_unique<LayerStream>(count);
            counters.transient_slots = 2 * count;
            // Allocate all events and map capacity before the first transfer.
            // Only the active prefix participates in demand replacement.
            if (config->reclaim_banks) migration->keys.resize(slots.size()-2*count);
        }
        std::shared_ptr<PinnedHostPool> layer;
        for (size_t n = 0; n < host.size(); ++n) {
            if (direct_bytes) {
                if (n % count == 0) {
#ifdef _WIN32
                    MEMORYSTATUSEX available{};
                    available.dwLength = sizeof(available);
                    if (!GlobalMemoryStatusEx(&available) ||
                        (std::min)(available.ullAvailPhys,available.ullAvailPageFile) <
                            (host.size()-n)*stride + (8ull<<30))
                        throw std::runtime_error("MoE: expert pinning stopped to preserve 8 GiB headroom");
#endif
                    layer = std::make_shared<PinnedHostPool>();
                    // Every allocation is owned before the first potentially
                    // failing read. No pageable fallback on registration failure.
                    try {
                        layer->reserve(count*stride);
                    } catch (const std::exception&) {
                        std::fprintf(stderr,"MoE: expert pinning failed, requested=%zu committed=%zu. "
                                     "Retry with staged expert storage.\n",direct_bytes,n*stride);
                        throw;
                    }
                }
                auto* ptr = static_cast<uint8_t*>(layer->base()) + n%count*stride;
                cudaPointerAttributes attrs{};
                CUDA_CHECK_THROW(cudaPointerGetAttributes(&attrs,ptr));
                if (attrs.type != cudaMemoryTypeHost || attrs.hostPointer != ptr ||
                    reinterpret_cast<uintptr_t>(ptr)%16)
                    throw std::runtime_error("MoE: unverified pinned expert source");
                host[n] = std::make_shared<HostLease::Block>(std::shared_ptr<uint8_t[]>(layer,ptr));
                ++counters.verified_records;
            } else host[n] = std::make_shared<HostLease::Block>(stride);
            source.read(n, {host[n]->data.get(), source.raw_bytes});
            std::memset(host[n]->data.get() + source.raw_bytes, 0, stride - source.raw_bytes);
            ++counters.host_experts;
            counters.bytes_read += source.raw_bytes;
        }
        if (!priority.empty()) {
            int low,high;
            CUDA_CHECK_THROW(cudaDeviceGetStreamPriorityRange(&low,&high));
            const int level = priority=="high" ? high : low;
            CUDA_CHECK_THROW(cudaStreamCreateWithPriority(&transfer,cudaStreamNonBlocking,level));
            std::fprintf(stderr,"[wave18-priority] requested=%s level=%d high=%d low=%d\n",
                         priority.c_str(),level,high,low);
        } else CUDA_CHECK_THROW(cudaStreamCreateWithFlags(&transfer, cudaStreamNonBlocking));
        if (decode_chunk_bytes)
            std::fprintf(stderr,"[wave18-dma] chunk_kib=%zu stride=%zu pieces=%zu\n",
                         decode_chunk_bytes/1024,stride,(stride+decode_chunk_bytes-1)/decode_chunk_bytes);
    }

    ~Impl() {
        // Also safe after a failed enqueue or cancellation before release().
        if (pipeline) {
            pipeline->drain();
            for (auto& event : pipeline->last_use) cudaEventSynchronize(event.value);
        }
        if (migration) {
            cudaStreamSynchronize(migration->download);
            for (auto& slot : slots) cudaStreamWaitEvent(transfer, slot.last_use.value, 0);
        } else cudaStreamSynchronize(nullptr);
        cudaStreamSynchronize(transfer);
        cudaStreamDestroy(transfer);
    }

    // Ported from 79af7b8, moe_storage.cpp. The swap path is independent of
    // checkpoint layout. BF16 disk streaming still uses the original reader.
    size_t index(size_t layer, int expert) const { return layer * count + expert; }

    // Only the cache owner admits readers. After a successful preflight
    // existing workers can only release, and active migration bars admission.
    void check_readers(size_t key) const {
        if (host[key] && host[key]->readers.load(std::memory_order_acquire))
            throw std::logic_error("MoE: CPU reader still active");
    }

    uint8_t* address(Slot& slot) {
        const size_t i = &slot - slots.data();
        if (!slabs.empty()) return slabs[i/slab_slots].get() + i%slab_slots*stride;
        return device.get() + i*stride;
    }

    uint8_t* staging(size_t rank, bool download) {
        return static_cast<uint8_t*>(pinned.base()) + (2*rank + size_t(download))*stride;
    }

    uint8_t* bank(size_t layer) {
        // Fixed tail address even while demand owns both banks.
        return device.get() + (device.count() - (2 - layer%2)*count*stride);
    }

    // The worker borrows only the immutable RAM preload, the otherwise
    // idle transfer stream and the original two eight-record pinned ranges.
    // It never owns a demand slot or updates owner-visible statistics.
    void issue_layer(size_t layer, std::stop_token stop) {
        QSA_RANGE("QSA.issue_upload");
        auto& p = *pipeline;
        if (p.queued.valid() || (p.worker.valid() && p.pending+1 != layer))
            throw std::logic_error("MoE: invalid layer lookahead");
        auto task = std::async(std::launch::async,[this,layer,stop,prior=p.worker] {
            // This dependency covers both pinned halves and the transfer
            // stream. A failed or cancelled producer cannot release a writer.
            if (prior.valid() && prior.get().cancelled)
                return LayerStream::Upload{0,0,true};
            QSA_RANGE("QSA.upload_worker");
            const auto start = LayerStream::Clock::now();
            auto& stream = *pipeline;
            CUDA_CHECK_THROW(cudaSetDevice(stream.device));
            CUDA_CHECK_THROW(cudaStreamWaitEvent(transfer,stream.last_use[layer%2].value,0));
            size_t uploaded = 0;
            for (size_t i = 0; i < count && !stop.stop_requested(); i += kBatch) {
                const size_t half = (i / kBatch) % 2;
                const size_t n = (std::min)(count-i,kBatch);
                if (direct_bytes) {
                    // A layer is contiguous by construction. Keep batch sizing
                    // and cancellation points identical to the staged baseline.
                    CUDA_CHECK_THROW(cudaMemcpyAsync(bank(layer)+i*stride,
                        host[layer*count+i]->data.get(),n*stride,cudaMemcpyHostToDevice,transfer));
                    uploaded += n*stride;
                    continue;
                }
                auto* src = static_cast<uint8_t*>(pinned.base()) + half*kBatch*stride;
                const auto copied_event = stream.copied[half].value;
                CUDA_CHECK_THROW(cudaEventSynchronize(copied_event));
                {
                    QSA_RANGE("QSA.bank_pack");
                    for (size_t j = 0; j < n; ++j)
                        std::memcpy(src+j*stride,host[layer*count+i+j]->data.get(),stride);
                }
                CUDA_CHECK_THROW(cudaMemcpyAsync(bank(layer)+i*stride,src,n*stride,
                                               cudaMemcpyHostToDevice,transfer));
                CUDA_CHECK_THROW(cudaEventRecord(copied_event,transfer));
                uploaded += n*stride;
            }
            CUDA_CHECK_THROW(cudaStreamSynchronize(transfer));
            return LayerStream::Upload{uploaded,LayerStream::elapsed(start),uploaded != count*stride};
        }).share();
        if (p.worker.valid()) p.queued = std::move(task);
        else {
            p.worker = std::move(task);
            p.pending = layer;
        }
    }

    void join_layer(bool discard) {
        try {
            pipeline->join(counters,discard);
        } catch (...) {
            // A worker can throw after submitting a partial upload. Do not
            // reuse either staging half until that work has drained.
            pipeline->drain();
            faulted = true;
            CUDA_CHECK_THROW(cudaStreamSynchronize(transfer));
            throw;
        }
    }

    void ensure_layer(size_t layer, std::stop_token stop) {
        auto& p = *pipeline;
        if (p.requested != layer) throw std::logic_error("MoE: wrong streamed layer");
        if (p.ready == layer) return;
        if (migration->config.serial) issue_layer(layer,stop);
        if (p.pending != layer || !p.worker.valid()) throw std::logic_error("MoE: missing layer upload");
        { QSA_RANGE("QSA.wait_upload"); join_layer(false); }
        p.ready = layer;
        std::fill(p.used.begin(),p.used.end(),0);
        if (!migration->config.serial && !p.worker.valid() && layer+1 < host.size()/count)
            issue_layer(layer+1,stop);
    }

    void reset_pipeline() {
        auto& p = *pipeline;
        while (p.worker.valid()) join_layer(true);
        p.requested = p.pending = p.ready = empty_key;
    }

    // prepare_layer chooses streaming. Small grouped tails take the demand
    // path. Both layouts share the same transfer FIFO.
    void reclaim_banks() {
        QSA_RANGE("QSA.reclaim_banks");
        // begin_token joined the workers. Also cover a failed lookahead
        // admission that left a worker without a published request.
        if (pipeline->worker.valid()) reset_pipeline();
        for (auto& event : pipeline->last_use)
            CUDA_CHECK_THROW(cudaStreamWaitEvent(transfer,event.value,0));
        // No bank tags survive. A tail hit requires a completed demand upload.
        migration->keys.resize(slots.size(),empty_key);
        counters.transient_slots = 0;
    }

    void restore_banks() {
        QSA_RANGE("QSA.restore_banks");
        const auto first = slots.size()-2*count;
        // Order bank overwrites after every occupied tail reader, including
        // hits issued on different caller streams. Change no tags on failure.
        for (size_t i=first; i<slots.size(); ++i)
            if (slots[i].expert >= 0)
                CUDA_CHECK_THROW(cudaStreamWaitEvent(transfer,slots[i].last_use.value,0));
        for (size_t i=first; i<slots.size(); ++i) {
            if (slots[i].expert < 0) continue;
            migration->assign_slot(i,empty_key);
            slots[i].expert = -1;
            --counters.device_experts;
            ++counters.evictions;
        }
        migration->keys.resize(first);
        counters.transient_slots = 2*count;
    }

    void upload_direct(uint8_t* dst, const uint8_t* src, bool decode) const {
        detail::upload_pieces(stride,decode ? decode_chunk_bytes : 0,[&](size_t offset,size_t n) {
            CUDA_CHECK_THROW(cudaMemcpyAsync(dst+offset,src+offset,n,cudaMemcpyHostToDevice,transfer));
        });
    }

    // Keep host[] and slots[] unchanged through the terminal upload event.
    // If a future demand was displaced earlier in this same batch, its
    // source is the corresponding download, ordered before this upload.
    void enqueue_move(size_t rank, Migration::Move& move, Slot& slot, cudaStream_t compute, bool decode) {
        auto& m = *migration;
        auto* dst = address(slot);
        auto* src = direct_bytes ? host[move.key]->data.get() : staging(rank,false);
        if (m.config.replicate) {
            // A prior consumer (including an earlier rank in this batch)
            // can still be reading the victim. Only the save is redundant.
            CUDA_CHECK_THROW(cudaStreamWaitEvent(transfer,slot.last_use.value,0));
        } else if (move.victim != empty_key) {
            CUDA_CHECK_THROW(cudaStreamWaitEvent(m.download,slot.last_use.value,0));
            CUDA_CHECK_THROW(cudaMemcpyAsync(staging(rank,true),dst,stride,cudaMemcpyDeviceToHost,m.download));
            counters.download_bytes += stride;
            move.saved = true;
            CUDA_CHECK_THROW(cudaEventRecord(move.downloaded.value,m.download));
            CUDA_CHECK_THROW(cudaStreamWaitEvent(transfer,move.downloaded.value,0));
            if (m.config.inject) m.config.inject(FaultPoint::Saved,rank);
        }
        if (direct_bytes) {
            QSA_RANGE("QSA.direct");
#ifdef BLACKWELL_QSA_RESEARCH
            char label[80];
            std::snprintf(label,sizeof(label),"wave15.demand.%zu.%zu",move.key/count,move.key%count);
            QSA_RANGE(label);
#endif
            upload_direct(dst,src,decode);
            counters.direct_bytes += stride;
        } else if (host[move.key]) {
            QSA_RANGE("QSA.stage");
            counters.staged_bytes += stride;
            std::memcpy(src,host[move.key]->data.get(),stride);
        } else {
            size_t earlier = 0;
            while (earlier < rank && m.moves[earlier].victim != move.key) ++earlier;
            if (earlier == rank) throw std::logic_error("MoE: missing migration source");
            src = staging(earlier,true);
        }
        if (!direct_bytes)
            CUDA_CHECK_THROW(cudaMemcpyAsync(dst,src,stride,cudaMemcpyHostToDevice,transfer));
        counters.upload_bytes += stride;
        CUDA_CHECK_THROW(cudaEventRecord(move.ready.value,transfer));
        // An early queue installs this edge only when the corresponding
        // rank reaches the compute stream, after all misses have been issued.
        if (compute) CUDA_CHECK_THROW(cudaStreamWaitEvent(compute,move.ready.value,0));
        if (m.config.inject) m.config.inject(FaultPoint::Uploaded,rank);
    }

    // Ordered ownership commit, including a slot reused several times with
    // capacity one. No allocation, CUDA calls or observer during publication.
    void publish(size_t rank, const Migration::Move& move) noexcept {
        auto& slot = slots[move.slot];
        auto& block = host[move.key];
        if (move.saved) {
            QSA_RANGE("QSA.publish");
            std::memcpy(block->data.get(),staging(rank,true),stride);
            host[move.victim] = std::move(block);
            ++counters.writebacks;
        } else if (!migration->config.replicate) {
            block.reset();
            --counters.host_experts;
        }
        if (move.victim != empty_key) ++counters.evictions;
        else {
            ++counters.device_experts;
            counters.peak_device_experts = (std::max)(counters.peak_device_experts,counters.device_experts);
        }
        slot.layer = move.key / count;
        slot.expert = int(move.key % count);
        ++counters.misses;
    }

    // Abort before publication. Recover the first displaced owner of each
    // slot from staging. Later intermediate owners are still in host[].
    void rollback(cudaStream_t compute) {
        auto& m = *migration;
        faulted = m.poisoned = true;
        CUDA_CHECK_THROW(cudaStreamSynchronize(compute));
        if (pipeline) reset_pipeline();
        CUDA_CHECK_THROW(cudaStreamSynchronize(m.download));
        CUDA_CHECK_THROW(cudaStreamSynchronize(transfer));
        for (size_t r = 0; r < kBatch; ++r) {
            const auto& move = m.moves[r];
            if (!move.saved) continue;
            auto& slot = slots[move.slot];
            if (slot.expert >= 0 && index(slot.layer,slot.expert) == move.victim) {
                CUDA_CHECK_THROW(cudaMemcpyAsync(address(slot),staging(r,true),stride,
                                               cudaMemcpyHostToDevice,transfer));
                counters.upload_bytes += stride;
            }
        }
        CUDA_CHECK_THROW(cudaStreamSynchronize(transfer));
        m.poisoned = false;
    }

    // Cancellation/reset only. Join outstanding slot uses by event, even
    // if the caller has already destroyed its stream. Batch readbacks in
    // the same arena used for ordinary swaps.
    void drain_slots() {
        auto& m = *migration;
        if (m.poisoned || m.active) throw std::logic_error("MoE: migration cannot be cleared");
        m.queue.clear();
        m.leave_oracle();
        m.leased.reset();
        m.invisible.reset();
        m.forecasts = {};
        m.dedicated = 0;
        m.policy.reset();
        m.generation = 0;
        m.rows = 0;
        if (m.config.replicate) {
            if (pipeline) {
                reset_pipeline();
                for (auto& event : pipeline->last_use)
                    CUDA_CHECK_THROW(cudaStreamWaitEvent(transfer,event.value,0));
            }
            for (auto& slot : slots)
                CUDA_CHECK_THROW(cudaStreamWaitEvent(transfer,slot.last_use.value,0));
            CUDA_CHECK_THROW(cudaStreamSynchronize(transfer));
            for (auto& slot : slots) slot.expert = -1;
            if (m.config.reclaim_banks) {
                std::fill(m.by_key.begin(),m.by_key.end(),empty_key);
                m.keys.resize(slots.size()-2*count);
                std::fill(m.keys.begin(),m.keys.end(),empty_key);
                counters.transient_slots = 2*count;
            }
            counters.device_experts = 0;
            return;
        }
        for (size_t start = 0; start < slots.size(); start += kBatch) {
            const auto rows = (std::min)(kBatch,slots.size()-start);
            for (size_t i = 0; i < rows; ++i) {
                auto& slot = slots[start+i];
                if (slot.expert < 0) continue;
                CUDA_CHECK_THROW(cudaStreamWaitEvent(m.download,slot.last_use.value,0));
                CUDA_CHECK_THROW(cudaMemcpyAsync(staging(i,true),address(slot),stride,
                                               cudaMemcpyDeviceToHost,m.download));
                counters.download_bytes += stride;
            }
            CUDA_CHECK_THROW(cudaStreamSynchronize(m.download));
            for (size_t i = 0; i < rows; ++i) {
                auto& slot = slots[start+i];
                if (slot.expert >= 0) retire(slot,staging(i,true));
            }
        }
    }

    // Only the pinned ranges may contain transient copies. The source RAM
    // block is reused for the victim, so steady-state swaps never allocate.
    void swap_in(Slot& slot, uint8_t* dst, size_t key) {
        auto& incoming = host[key];
        if (!incoming) throw std::logic_error("MoE: missing host owner");
        check_readers(key);
        auto* upload = static_cast<uint8_t*>(pinned.base());
        auto* download = upload + stride;
        faulted = true;
        // Exclusive hits enqueue no events. At eviction the legacy default
        // stream covers every prior consumer, including repeated hits.
        // Record before host staging so the two can still overlap.
        if (slot.expert >= 0)
            CUDA_CHECK_THROW(cudaEventRecord(slot.last_use.value, nullptr));
        std::memcpy(upload, incoming->data.get(), stride);
        if (slot.expert >= 0) {
            CUDA_CHECK_THROW(cudaStreamWaitEvent(transfer, slot.last_use.value, 0));
            CUDA_CHECK_THROW(cudaMemcpyAsync(download, dst, stride, cudaMemcpyDeviceToHost, transfer));
            CUDA_CHECK_THROW(cudaStreamSynchronize(transfer));
            counters.download_bytes += stride;
            restore = &slot;
        }
        CUDA_CHECK_THROW(cudaMemcpyAsync(dst, upload, stride, cudaMemcpyHostToDevice, transfer));
        CUDA_CHECK_THROW(cudaStreamSynchronize(transfer));
        counters.upload_bytes += stride;
        if (restore) {
            std::memcpy(incoming->data.get(), download, stride);
            host[index(slot.layer, slot.expert)] = std::move(incoming);
            ++counters.writebacks;
            restore = nullptr;
        } else {
            incoming.reset();
            --counters.host_experts;
        }
        faulted = false;
    }

    void stage(Slot& slot, uint8_t* dst, size_t layer, int expert) {
        const size_t key = index(layer, expert);
        if (host.empty()) {
            stage_disk(slot, dst, layer, expert);
            counters.bytes_read += stride;
        } else {
            swap_in(slot, dst, key);
        }
        if (slot.expert >= 0) ++counters.evictions;
        else ++counters.device_experts;
        counters.peak_device_experts = (std::max)(counters.peak_device_experts,counters.device_experts);
        slot.layer = layer;
        slot.expert = expert;
        ++counters.misses;
    }

    void stage_disk(Slot& slot, uint8_t* dst, size_t layer, int expert) {
        const size_t half = copied.size() / 2;
        const size_t row = (next_host % 2) * half + next_host / 2;
        const auto ready = copied[row].value;
        auto* src = static_cast<uint8_t*>(pinned.base()) + row * stride;
        // A newly created event has no pending work. Reuse host memory only
        // after DMA ends, independently of compute still reading the GPU slot.
        CUDA_CHECK_THROW(cudaEventSynchronize(ready));
        const auto& bank = banks[layer];
        const size_t down = stride / 3;
        read_slice(bank.gate_up, static_cast<size_t>(expert), 2 * down, src);
        read_slice(bank.down, static_cast<size_t>(expert), down, src + 2 * down);

        // A short read above leaves the old slot untouched. From this point
        // any failed enqueue requires clear() to drain before another acquire.
        faulted = true;
        CUDA_CHECK_THROW(cudaStreamWaitEvent(transfer, slot.last_use.value, 0));
        CUDA_CHECK_THROW(cudaMemcpyAsync(dst, src, stride, cudaMemcpyHostToDevice, transfer));
        CUDA_CHECK_THROW(cudaEventRecord(ready, transfer));
        CUDA_CHECK_THROW(cudaStreamWaitEvent(nullptr, ready, 0));
        faulted = false;
        next_host = (next_host + 1) % copied.size();
    }

    void retire(Slot& slot, const uint8_t* saved = nullptr) {
        if (slot.expert < 0) return;
        if (!host.empty()) {
            auto block = std::make_shared<HostLease::Block>(stride);
            if (!saved) {
                auto* src = static_cast<uint8_t*>(pinned.base());
                if (restore == &slot) {
                    src += stride;
                    restore = nullptr;
                } else {
                    CUDA_CHECK_THROW(cudaMemcpy(src, address(slot), stride, cudaMemcpyDeviceToHost));
                    counters.download_bytes += stride;
                }
                saved = src;
            }
            std::memcpy(block->data.get(), saved, stride);
            host[index(slot.layer, slot.expert)] = std::move(block);
            ++counters.host_experts;
            ++counters.writebacks;
        }
        --counters.device_experts;
        slot.expert = -1;
        slot.stamp = 0;
    }
};

ExpertCache::ExpertCache(const ModelConfig& cfg, const SafetensorsLoader& experts, size_t slots) {
    const size_t stride = bytes_per_expert(cfg);
    if (!slots || slots > kDefaultSlots || slots > kBudgetBytes / stride ||
        2 * std::min<size_t>(slots, 8) > kBudgetBytes / stride)
        throw std::invalid_argument("MoE: expert slots exceed the pinned or GPU budget, "
                                    "choose 1 to 16 slots fitting 96 MiB per pool");
    impl_ = std::make_unique<Impl>(cfg, experts, slots);
}

ExpertCache::ExpertCache(const Preload& source, size_t slots) {
    init(source,slots,nullptr);
}

ExpertCache::ExpertCache(const Preload& source, size_t slots, MigrationConfig config) {
    init(source,slots,&config);
}

void ExpertCache::init(const Preload& source, size_t slots, const MigrationConfig* config) {
#ifndef BLACKWELL_Q4_DRAFTS
    if (config && config->replicate)
        throw std::invalid_argument("MoE: replicas require Qwen4 drafts");
#endif
#ifndef BLACKWELL_QSA_RESEARCH
    if (config && config->serial)
        throw std::invalid_argument("MoE: serial stream control requires research");
#endif
    const auto stride = aligned_stride(source.raw_bytes);
    const auto budget = config ? (std::min)(kMaxMigrationBytes, config->device_budget) : kBudgetBytes;
    const auto ranges = 2 * (config ? kBatch : 1);
    if (!source.read || !source.records || !source.experts_per_layer ||
        source.experts_per_layer > INT_MAX || source.records % source.experts_per_layer ||
        !slots || slots > (config ? kMaxMigrationSlots : kDefaultSlots) ||
        slots > source.records || slots > budget / stride || ranges > kBudgetBytes / stride ||
        (config && config->direct_budget && (!config->replicate ||
            source.records > config->direct_budget / stride)) ||
        (config && config->elastic && (!config->replicate || config->stream_layers)) ||
        (config && config->protection > 2) ||
        (config && config->stream_layers && (!config->replicate || slots <= 2*source.experts_per_layer)) ||
        (config && config->reclaim_banks && !config->stream_layers) ||
        (config && config->early_demand && !config->replicate) ||
        (config && (config->query_demand || config->defer_status || config->split_decode) && !config->group_decode) ||
        (config && config->graph_decode && (!config->group_decode || config->split_decode)) ||
        (config && config->inline_scales && !config->native_experts) ||
        (config && config->native_experts && (!config->split_decode || !config->mapped_status)) ||
        (config && config->group_decode && !config->early_demand) ||
        (config && config->eager && !config->stream_layers) ||
        (config && config->serial && (!config->stream_layers || config->eager)) ||
        source.records > source.host_budget / stride)
        throw std::invalid_argument("MoE: invalid exclusive preload geometry or budget");
    const size_t required = source.records * stride;
#ifdef _WIN32
    MEMORYSTATUSEX mem{};
    mem.dwLength = sizeof(mem);
    if (!GlobalMemoryStatusEx(&mem) ||
        std::min(mem.ullAvailPhys, mem.ullAvailPageFile) < required ||
        std::min(mem.ullAvailPhys, mem.ullAvailPageFile) - required < (2ull << 30) + ranges * stride)
        throw std::runtime_error("MoE: insufficient free RAM or commit for exclusive cache");
#endif
    impl_ = std::make_unique<Impl>(source, slots, config);
}

ExpertCache::~ExpertCache() = default;

uint64_t ExpertCache::begin_token(uint64_t sequence, size_t rows) {
#ifdef BLACKWELL_Q4_DRAFTS
    constexpr size_t limit = 1024;
#else
    constexpr size_t limit = kBatch;
#endif
    if (!rows || rows > limit) throw std::invalid_argument("MoE: invalid migration rows");
    auto& c = *impl_;
    if (!c.migration || c.faulted || c.migration->active)
        throw std::logic_error("MoE: unavailable migration scheduler");
    auto& m = *c.migration;
    if (m.leased.any()) throw std::logic_error("MoE: unfinished speculative generation");
    if (rows>1) m.dedicated = 0;
    if (c.pipeline) c.reset_pipeline();
    m.generation = m.policy.begin_token(sequence, rows);
    m.rows = rows;
    m.sequence = sequence;
    return m.generation;
}

void ExpertCache::prepare_layer(size_t layer, std::stop_token stop) {
    auto& c = *impl_;
    if (!c.pipeline) return;
    if (c.faulted || c.migration->active || !c.migration->generation ||
        layer >= c.host.size()/c.count)
        throw std::logic_error("MoE: invalid streamed layer");
    if (stop.stop_requested()) throw OperationCancelled("MoE: cancelled prefetch");
    auto& p = *c.pipeline;
    if (p.requested == layer) return;
    if (c.migration->config.reclaim_banks && c.migration->keys.size() == c.slots.size())
        c.restore_banks();
    if (c.migration->config.serial) {
        // Keep the two-bank layout and upload worker. Only the release
        // point changes, so no weight transfer can lead the router.
        if (p.requested != empty_key && layer != p.requested+1)
            throw std::logic_error("MoE: nonsequential stream");
        p.requested = layer;
        return;
    }
    if (p.pending == empty_key) c.issue_layer(layer,stop);
    else if (p.pending != layer) throw std::logic_error("MoE: nonsequential stream");
    // At this boundary all prior consumers have recorded their last-use
    // events. Queueing early lets the next upload start even during GDN.
    if (c.migration->config.eager && layer+1 < c.host.size()/c.count)
        c.issue_layer(layer+1,stop);
    p.requested = layer;
}

uint64_t ExpertCache::projected_hit_mask() const noexcept {
    return pending_group() ? impl_->migration->pending_hits : impl_->counters.last_hit_mask;
}

void ExpertCache::upload_record(size_t target, int id, size_t slot, cudaStream_t transfer) const {
    auto& c = *impl_;
    if (transfer!=c.transfer || !c.migration || slot>=c.migration->keys.size() || c.faulted)
        throw std::logic_error("Invalid expert upload FIFO or destination");
    const auto* src = pinned_replica(target,id);
#ifdef BLACKWELL_QSA_RESEARCH
    char label[80];
    std::snprintf(label,sizeof(label),"wave15.prefetch.%zu.%d",target,id);
    QSA_RANGE(label);
#endif
    c.upload_direct(c.address(c.slots[slot]),src,true);
}

std::array<int,ExpertCache::kBatch> ExpertCache::prefetch(
        size_t layer, size_t target, std::span<const int> candidates,
        size_t budget, size_t dedicated, bool dry, PrefetchSink* sink) {
    auto& c = *impl_;
    if (!pending_group() || !c.direct_bytes || c.count!=256 || c.host.size()!=40*256 ||
        !c.migration->config.reclaim_banks || !c.migration->config.native_experts ||
        (c.migration->config.routing & (512|1024|4096)) != (512|4096) ||
        c.migration->keys.size()!=c.slots.size() || c.faulted ||
        layer>=target || target>=40 || !budget || budget>kBatch ||
        dedicated>c.slots.size()-kBatch || layer!=c.migration->moves[0].key/256)
        throw std::logic_error("MoE: prefetch requires deferred pinned FIFO projection");
    auto& m = *c.migration;
    auto& forecast = m.forecasts[target];
    std::array<int,kBatch> result;
    result.fill(-1);
    auto reserved = m.leased;
    for (const auto& move : m.moves) reserved.set(move.slot);
    if (!dry) {
        if (m.dedicated && dedicated!=m.dedicated)
            throw std::logic_error("MoE: inconsistent speculative partition");
        m.dedicated = dedicated;
    }
    const auto boundary = m.keys.size()-dedicated;
    std::array<PrefetchSink::Copy,kBatch> copies;
    size_t chosen = 0;
    try {
        for (int id : candidates) {
            if (unsigned(id)>=256) throw std::invalid_argument("MoE: invalid predicted ID");
            const auto key = c.index(target,id);
            if (m.by_key[key]!=empty_key || std::find(result.begin(),result.end(),id)!=result.end()) continue;
            if (!dry) {
                if (forecast.count==kBatch) break;
                // Protect the target layer's existing hits as well as all
                // current readers and outstanding predictions. Speculation
                // cannot monopolize the last eight demand destinations.
                if (m.leased.count()+kBatch>=m.keys.size()) break;
                const auto i = m.select_victim(reserved,(m.config.routing&2048)!=0,
                                                dedicated ? boundary : 0,m.keys.size(),target);
                if (i==m.keys.size()) break;
                auto& slot = c.slots[i];
                c.check_readers(key);
                CUDA_CHECK_THROW(cudaStreamWaitEvent(c.transfer,slot.last_use.value,0));
                if (sink) copies[chosen] = {i,id};
                else {
                    upload_record(target,id,i,c.transfer);
                    CUDA_CHECK_THROW(cudaEventRecord(slot.last_use.value,c.transfer));
                }
                c.counters.direct_bytes += c.stride;
                c.counters.upload_bytes += c.stride;
                ++c.counters.prefetch_uploads;
                if (m.keys[i]!=empty_key) ++c.counters.evictions;
                else {
                    ++c.counters.device_experts;
                    c.counters.peak_device_experts = (std::max)(c.counters.peak_device_experts,c.counters.device_experts);
                }
                slot.layer = target;
                slot.expert = id;
                m.assign_slot(i,key);
                m.leased.set(i);
                reserved.set(i);
                forecast.slots[forecast.count++] = i;
            }
            result[chosen++] = id;
            if (chosen==budget) break;
        }
        if (sink && !dry && chosen) {
            sink->submit(target,{copies.data(),chosen},c.transfer);
            for (size_t j=0;j<chosen;++j)
                CUDA_CHECK_THROW(cudaEventRecord(c.slots[copies[j].slot].last_use.value,c.transfer));
        }
        if (!dry && chosen && m.config.query_demand) {
            const auto status = cudaStreamQuery(c.transfer);
            if (status!=cudaErrorNotReady) CUDA_CHECK_THROW(status);
        }
    } catch (...) {
        ++c.counters.cancellations;
        clear();
        throw;
    }
    return result;
}

const uint8_t* ExpertCache::pinned_replica(size_t layer, int expert) const {
    const auto& c = *impl_;
    if (!c.direct_bytes || !c.migration || !c.migration->config.replicate ||
        unsigned(expert)>=c.count || layer>=c.host.size()/c.count)
        throw std::logic_error("Missing permanent host replica");
    return c.host[c.index(layer,expert)]->data.get();
}

void ExpertCache::migrate(size_t layer, std::span<const int> ids, cudaStream_t compute,
                          const std::function<void(size_t, const uint8_t*)>& consume,
                          std::stop_token stop, std::span<const uint8_t> row_masks,
                          std::span<const RowUse> usage,
                          const std::function<void()>& after_submit, const GroupConsumer& group,
                          const ResidentConsumer& residents, std::span<const int> projected_misses, unsigned cpu_mask,
                          std::span<const int> staged, unsigned mapped_mask, GroupStream schedule) {
    auto& c = *impl_;
    if (!c.migration || c.faulted || c.migration->active || !c.migration->generation)
        throw std::logic_error("MoE: begin a token before migration");
    if (!compute || bool(consume)==bool(group) || ids.empty() || ids.size() > kBatch || layer >= c.host.size()/c.count)
        throw std::invalid_argument("MoE: invalid migration batch");
    unsigned flags = 0;
    CUDA_CHECK_THROW(cudaStreamGetFlags(compute,&flags));
    if (!(flags & cudaStreamNonBlocking)) throw std::invalid_argument("MoE: blocking expert stream");
    auto& m = *c.migration;
    m.leave_oracle();
    static_assert(kBatch == 8);
    if (!usage.empty()) {
        if (usage.size()!=ids.size() || !row_masks.empty()) throw std::invalid_argument("MoE: usage extent");
        for (auto u : usage)
            if (!u.count || u.last>=m.rows || u.count>u.last+1)
                throw std::invalid_argument("MoE: invalid demand");
    } else if (m.rows>kBatch) throw std::invalid_argument("MoE: missing wide demand");
    else if (!row_masks.empty() || m.rows > 1) {
        if (row_masks.size() != ids.size()) throw std::invalid_argument("MoE: missing row masks");
        for (auto mask : row_masks)
            if (!mask || (mask >> m.rows)) throw std::invalid_argument("MoE: invalid row mask");
    }
    const bool early = m.config.early_demand && m.rows == 1 && usage.empty() && row_masks.empty()
                       && (!c.pipeline || c.pipeline->requested == empty_key);
    if (group && (!m.config.group_decode || !early || !after_submit || ids.size()!=kBatch))
        throw std::invalid_argument("MoE: grouped demand needs eight reserved ranks");
    if ((group && m.config.split_decode && !residents) || (residents && !group))
        throw std::invalid_argument("MoE: split decode needs both group consumers");
    if ((after_submit && !early) || (early && (!m.config.replicate || ids.size() > m.keys.size())))
        throw std::invalid_argument("MoE: early demand needs a replicated slot per rank");
    const bool projected = projected_misses.data()!=nullptr;
    const bool fifo_join = projected && (m.config.routing & 4096);
    if (cpu_mask && (!fifo_join || !c.direct_bytes || m.leased.any() || (m.config.routing & 1024) ||
                     cpu_mask>255))
        throw std::logic_error("CPU ranks require fixed pinned FIFO decode");
    if ((!staged.empty() || mapped_mask) &&
        (!fifo_join || !c.direct_bytes || m.leased.any() || (m.config.routing & 1024) ||
         cpu_mask || mapped_mask>255 || (!staged.empty() &&
            (staged.size()!=projected_misses.size() || mapped_mask))))
        throw std::logic_error("Invalid GPU-initiated delivery");
    const unsigned bypass = cpu_mask | mapped_mask;
    const bool bonus = projected && (m.config.routing & 2048);
    if (projected && (!(m.config.routing & 512) || !after_submit || !group || !early || !m.config.replicate || !m.config.native_experts))
        throw std::logic_error("Invalid projected CPU consumer");
    if (schedule!=GroupStream::expert) {
        if (!fifo_join || !c.direct_bytes || !m.config.mapped_status || !m.config.defer_status ||
            !m.config.split_decode || bypass || !staged.empty() || !projected)
            throw std::logic_error("Invalid producer-stream expert group");
        // All resident and missing projections, slot retirements, rollback
        // and the final synchronous status check now share the producer FIFO.
        // Transfer-ready waits still bridge from the independent copy FIFO.
        compute=cudaStreamLegacy;
    }
    if (m.leased.any() && (!fifo_join || layer>=40 || !m.forecasts[layer].projected))
        throw std::logic_error("MoE: projected prefetch requires a FIFO consumer");
    c.counters.last_prefetch_mask = c.counters.last_late_mask = 0;
    size_t saved = 0;
    std::array<MigrationQueue::Handle,kBatch> handles{};
    // Validate the entire route before scheduling anything. A duplicate
    // would otherwise lose its accumulation rank when the queue coalesces it.
    try {
        for (size_t r = 0; r < ids.size(); ++r) {
            if (ids[r] < 0 || size_t(ids[r]) >= c.count)
                throw std::invalid_argument("MoE: migration key out of range");
            auto& move = m.moves[r];
            move.key = c.index(layer,ids[r]);
            c.check_readers(move.key);
            handles[r] = m.queue.push({move.key,m.sequence,m.generation,r});
            for (size_t j = 0; j < r; ++j)
                if (handles[j] == handles[r]) throw std::invalid_argument("MoE: duplicate route");
        }
        if (m.config.reclaim_banks && m.keys.size() < c.slots.size() && c.pipeline->requested == empty_key)
            c.reclaim_banks();
    } catch (...) {
        m.queue.clear();
        throw;
    }

    if (m.by_key.empty()) {
        for (size_t i = 0; i < m.keys.size(); ++i) {
            const auto& slot = c.slots[i];
            m.keys[i] = slot.expert < 0 ? empty_key : c.index(slot.layer,slot.expert);
        }
    }
    for (auto& move : m.moves) move.saved = false;
    m.active = true;
    uint64_t hit_mask = 0;
    auto* pipeline = c.pipeline && c.pipeline->requested != empty_key ? c.pipeline.get() : nullptr;
    size_t soft = 0;
    try {
        const auto check_cancel = [&] {
            if (stop.stop_requested()) throw OperationCancelled("MoE: cancelled migration");
        };
        cudaEvent_t terminal = nullptr;
        if (pipeline) {
            c.ensure_layer(layer,stop);
            CUDA_CHECK_THROW(cudaStreamWaitEvent(compute,pipeline->last_use[layer%2].value,0));
        }
        std::array<const uint8_t*,kBatch> records{};
        bool split = false;
        if (early) {
            // Reserve every hit before the first eviction, including later
            // ranks. Each miss has a distinct destination and can therefore
            // wait for its previous generation without waiting on this one.
            Migration::Reserved reserved;
            for (size_t r = 0; r < ids.size(); ++r) {
                check_cancel();
                if (m.queue.next() != handles[r]) throw std::logic_error("MoE: unordered demand");
                auto& move = m.moves[r];
                QSA_RANGE("QSA.route_lookup");
                move.slot = m.lookup(move.key);
                if (move.slot == m.keys.size()) continue;
                reserved.set(move.slot);
                move.victim = move.key;
                if (m.leased[move.slot]) {
                    if (m.invisible[move.slot]) {
                        c.counters.last_late_mask |= uint64_t{1} << r;
#ifdef BLACKWELL_QSA_RESEARCH
                        char label[80];
                        std::snprintf(label,sizeof(label),"wave15.late.%zu.%d",layer,ids[r]);
                        QSA_RANGE(label);
#endif
                        records[r] = c.address(c.slots[move.slot]);
                        continue;
                    }
                    c.counters.last_prefetch_mask |= uint64_t{1} << r;
                }
                hit_mask |= uint64_t{1} << r;
            }
            if (m.leased.any()) {
                auto& forecast = m.forecasts[layer];
                // Submission order, not route order. The last late reuse
                // dominates all earlier ones until a true demand replaces
                // this terminal event in the same transfer FIFO.
                for (size_t j=0; j<forecast.count; ++j) {
                    const auto i = forecast.slots[j];
                    if (!reserved[i]) {
                        m.assign_slot(i,empty_key);
                        c.slots[i].expert = -1;
                        --c.counters.device_experts;
                        ++c.counters.evictions;
                    } else if (m.invisible[i]) terminal = c.slots[i].last_use.value;
                    m.leased.reset(i);
                    m.invisible.reset(i);
                }
                forecast = {};
                reserved |= m.leased;
            }
            // The producer has already compacted misses in ascending ID
            // order. Check the entire packet before the first overwrite.
            if (projected_misses.data()) {
                unsigned expected = 0;
                for (int r : projected_misses) {
                    if (unsigned(r)>=ids.size() || (1u<<r)<=expected)
                        throw std::logic_error("Unordered projected demand");
                    expected |= 1u<<r;
                }
                if ((bypass & expected)!=bypass) throw std::logic_error("Bypassed rank is not a miss");
                if ((expected ^ hit_mask) != (1u<<ids.size())-1)
                    throw std::logic_error("Stale projected demand");
            }
            const auto count = projected_misses.data() ? projected_misses.size() : ids.size();
            for (size_t i = 0; i < count; ++i) {
                const size_t r = projected_misses.data() ? projected_misses[i] : i;
                if ((hit_mask | bypass | c.counters.last_late_mask) & (uint64_t{1} << r)) continue;
                check_cancel();
                auto& move = m.moves[r];
                if (!staged.empty()) {
                    // GPU writes on the producer FIFO. after_submit's input
                    // event joins the producer before any missing-rank read.
                    QSA_RANGE("QSA.sm_delivery");
                    const size_t slot=staged[i];
                    if (slot>=m.keys.size() || reserved[slot] || m.keys[slot]!=empty_key ||
                        c.slots[slot].expert>=0)
                        throw std::logic_error("Stale SM destination");
                    move.slot=slot;
                    move.victim=empty_key;
                    reserved.set(slot);
                    m.assign_slot(slot,move.key);
                    c.counters.upload_bytes+=c.stride;
                    c.counters.direct_bytes+=c.stride;
                    if (m.config.inject) m.config.inject(FaultPoint::Uploaded,r);
                    continue;
                }
                {
                    QSA_RANGE("QSA.victim");
                    move.slot = m.select_victim(reserved,bonus,0,m.keys.size()-m.dedicated);
                    reserved.set(move.slot);
                    move.victim = m.keys[move.slot];
                    if (move.victim != empty_key && m.policy.protected_now(move.victim)) ++soft;
                    m.assign_slot(move.slot,move.key);
                }
                QSA_RANGE("QSA.submit");
                c.enqueue_move(r,move,c.slots[move.slot],nullptr,fifo_join);
                terminal = move.ready.value;
            }
            check_cancel();
            // Some WDDM runs defer the transfer burst until a later join.
            // Query once as an issue hint. Never poll, infer readiness or
            // skip an event. A real error uses the usual rollback path.
            if (terminal && group && m.config.query_demand) {
                QSA_RANGE("QSA.demand_query");
                const auto status = cudaStreamQuery(c.transfer);
                if (status != cudaErrorNotReady) CUDA_CHECK_THROW(status);
            }
            split = group && m.config.split_decode && hit_mask && terminal;
            if (split && !fifo_join) {
                // All eight slots remain exclusively reserved. Queue only
                // the prior-reader waits here. Missing records have not
                // crossed their ready events and cannot be exposed yet.
                for (size_t r = 0; r < kBatch; ++r) {
                    if (!(hit_mask & (uint64_t{1} << r))) continue;
                    auto& slot = c.slots[m.moves[r].slot];
                    QSA_RANGE("QSA.consume");
                    CUDA_CHECK_THROW(cudaStreamWaitEvent(compute,slot.last_use.value,0));
                    records[r] = c.address(slot);
                }
                residents(records,static_cast<unsigned>(hit_mask));
                check_cancel();
                if (m.config.query_demand) {
                    QSA_RANGE("QSA.resident_query");
                    const auto status = cudaStreamQuery(compute);
                    if (status != cudaErrorNotReady) CUDA_CHECK_THROW(status);
                }
            }
            if (after_submit) after_submit();
            // The producer FIFO already runs every hit after the previous
            // group join. The input event covers those readers. All uploads
            // are serialized on one transfer FIFO, so the final ready event
            // dominates all incoming generations. Keep every overwrite wait
            // and every terminal last-use record, including on all-hit rows.
            if (fifo_join && terminal) {
                QSA_RANGE("QSA.consume");
                CUDA_CHECK_THROW(cudaStreamWaitEvent(compute,terminal,0));
            }
        }
        for (size_t r = 0; r < ids.size(); ++r) {
            check_cancel();
            if (!early && m.queue.next() != handles[r]) throw std::logic_error("MoE: unordered demand");
            auto& move = m.moves[r];
            if (pipeline) {
                consume(r,c.bank(layer)+ids[r]*c.stride);
                if (m.config.inject) m.config.inject(FaultPoint::Consumed,r);
                if (!usage.empty()) saved += usage[r].count-1;
                else if (!row_masks.empty()) saved += std::popcount(unsigned(row_masks[r])) - 1;
                continue;
            }
            if (!early) {
                QSA_RANGE("QSA.route_lookup");
                move.slot = m.select(move.key);
                move.victim = m.keys[move.slot];
            }
            if (bypass & (1u<<r)) {
                if (bonus) m.policy.touch_decode(move.key,false);
                else m.policy.touch(move.key);
                continue;
            }
            auto& slot = c.slots[move.slot];
            if (!early && move.victim != move.key) {
                if (move.victim != empty_key && m.policy.protected_now(move.victim)) ++soft;
                QSA_RANGE("QSA.submit");
                c.enqueue_move(r,move,slot,compute,false);
                terminal = move.ready.value;
            }
            check_cancel();
            // Preserve policy touch order even when a hit issued earlier.
            if (fifo_join) {
                if (move.victim != move.key) records[r] = c.address(slot);
            } else if (!split || move.victim != move.key) {
                QSA_RANGE("QSA.consume");
                if (move.victim == move.key) {
                    hit_mask |= uint64_t{1} << r;
                    // Chain readers across caller streams for the next retirement.
                    CUDA_CHECK_THROW(cudaStreamWaitEvent(compute,slot.last_use.value,0));
                } else if (early) {
                    CUDA_CHECK_THROW(cudaStreamWaitEvent(compute,move.ready.value,0));
                }
                if (group) records[r] = c.address(slot);
                else {
                    consume(r,c.address(slot));
                    CUDA_CHECK_THROW(cudaEventRecord(slot.last_use.value,compute));
                    if (m.config.inject) m.config.inject(FaultPoint::Consumed,r);
                }
            }
            if (!early) m.assign_slot(move.slot,move.key);
            if (!usage.empty()) {
                auto u = usage[r];
                m.policy.touch(move.key, unsigned(m.rows-1-u.last), u.count);
                saved += u.count-1;
            } else if (bonus) m.policy.touch_decode(move.key,
                (hit_mask & ~c.counters.last_prefetch_mask & (uint64_t{1}<<r))!=0);
            else if (row_masks.empty()) m.policy.touch(move.key);
            else {
                const unsigned mask = row_masks[r];
                const auto demands = static_cast<unsigned>(std::popcount(mask));
                m.policy.touch(move.key, static_cast<unsigned>(m.rows) - std::bit_width(mask), demands);
                saved += demands - 1;
            }
        }
        // All victim copies precede their corresponding uploads. The last
        // upload event therefore joins both directions, including one-slot reuse.
        if (pipeline)
            CUDA_CHECK_THROW(cudaEventRecord(pipeline->last_use[layer%2].value,compute));
        if (group) {
            // Every wait precedes the final group. Even split readers retain
            // their lease through scatter and the common status copy.
            check_cancel();
            group(records);
            cudaEvent_t done = nullptr;
            for (size_t r = 0; r < kBatch; ++r) {
                if (bypass & (1u<<r)) continue;
                done = c.slots[m.moves[r].slot].last_use.value;
                CUDA_CHECK_THROW(cudaEventRecord(done,compute));
                if (m.config.inject) m.config.inject(FaultPoint::Consumed,r);
            }
            if (m.config.defer_status && layer+1 < c.host.size()/c.count) {
                // All record reads precede done. A producer-side residual may
                // still consume scratch and propagate provisional error on the
                // same FIFO before the next route visibility fence. Keep the
                // queue and cache projection private until host validation.
                // All eight ranks can read immutable host memory. Borrow
                // the unused first upload event as the common join in that case.
                if (!done) {
                    done=m.moves[0].ready.value;
                    CUDA_CHECK_THROW(cudaEventRecord(done,compute));
                }
                m.pending_cpu = bypass;
                if (schedule!=GroupStream::producer)
                    CUDA_CHECK_THROW(cudaStreamWaitEvent(nullptr,done,0));
                m.pending_handles = handles;
                m.pending_hits = hit_mask;
                m.pending_soft = soft;
                m.pending = done;
                return;
            }
            // The common status readback needs this join anyway. It also
            // proves completion of every incoming record, including the last.
            CUDA_CHECK_THROW(cudaStreamSynchronize(compute));
        } else if (terminal) {
            const auto joined = LayerStream::Clock::now();
            CUDA_CHECK_THROW(cudaEventSynchronize(terminal));
            c.counters.demand_wait_ns += LayerStream::elapsed(joined);
        }
        if (m.config.inject) m.config.inject(FaultPoint::Commit,ids.size()-1);
        check_cancel();
        for (size_t r = 0; r < ids.size(); ++r) m.queue.complete(handles[r]);
    } catch (...) {
        m.active = false;
        ++c.counters.cancellations;
        c.rollback(compute);
        clear();
        throw;
    }
    c.counters.last_victim_plus_one.fill(0);
    for (size_t r = 0; r < ids.size(); ++r) {
        if (pipeline) {
            if (!pipeline->used[ids[r]]) {
                pipeline->used[ids[r]] = 1;
                c.counters.stream_useful_bytes += c.stride;
                ++c.counters.misses;
            } else {
                ++c.counters.hits;
                hit_mask |= uint64_t{1} << r;
            }
            continue;
        }
        if (bypass & (1u<<r)) { ++c.counters.misses; continue; }
        if (m.moves[r].victim != empty_key && m.moves[r].victim != m.moves[r].key)
            c.counters.last_victim_plus_one[r] = m.moves[r].victim + 1;
        if (hit_mask & (uint64_t{1} << r)) ++c.counters.hits;
        else if (c.counters.last_late_mask & (uint64_t{1} << r)) ++c.counters.misses;
        else c.publish(r,m.moves[r]);
    }
    ++c.counters.batches;
    c.counters.grouped_savings += saved;
    c.counters.prefetch_ready += std::popcount(c.counters.last_prefetch_mask);
    c.counters.prefetch_late += std::popcount(c.counters.last_late_mask);
    c.counters.last_hit_mask = hit_mask;
    c.counters.soft_evictions += soft;
    m.active = false;
}

HostLease ExpertCache::lease_host(size_t layer, int expert) {
    if (on_device(layer, expert))
        throw std::logic_error("MoE: no RAM owner");
    ++impl_->counters.host_leases;
    const size_t key = impl_->index(layer, expert);
    return {impl_->host[key], impl_->raw, {impl_->completions, &impl_->completions[key]}};
}

size_t ExpertCache::host_completions(size_t layer, int expert) const {
    (void)on_device(layer, expert); // validate key and ownership in either tier
    return impl_->completions[impl_->index(layer, expert)].load(std::memory_order_relaxed);
}

void ExpertCache::touch_host(size_t layer, int expert) {
    auto& c = *impl_;
    if (!c.migration || !c.migration->generation || on_device(layer,expert))
        throw std::logic_error("MoE: expected RAM demand in an active token");
    c.migration->policy.touch(c.index(layer,expert));
}

bool ExpertCache::early_demand() const noexcept {
    return impl_->migration && impl_->migration->config.early_demand;
}

bool ExpertCache::precleared() const noexcept {
    return impl_->migration && impl_->migration->config.precleared;
}

size_t ExpertCache::free_slots() const {
    const auto& c = *impl_;
    if (c.host.empty() || c.faulted || (c.migration && c.migration->active))
        throw std::logic_error("MoE: unavailable exclusive cache");
    return (c.migration ? c.migration->keys.size() : c.slots.size()) - c.counters.device_experts;
}

const uint8_t* ExpertCache::projected_base() const {
    const auto& c = *impl_;
    if (!c.migration || !c.migration->config.reclaim_banks || !c.direct_bytes ||
        !c.device.get() || c.count!=256 || c.host.size()!=40*256)
        throw std::logic_error("Invalid fixed expert projection");
    return c.device.get();
}

const uint8_t* ExpertCache::mapped_layer(size_t layer) const {
    (void)projected_base();
    if (layer>=40) throw std::logic_error("Invalid mapped expert layer");
    void* device=nullptr;
    CUDA_CHECK_THROW(cudaHostGetDevicePointer(&device,impl_->host[layer*256]->data.get(),0));
    if (!device) throw std::logic_error("Unmapped expert layer");
    return static_cast<const uint8_t*>(device);
}

void ExpertCache::stage_destinations(std::span<int> slots) {
    auto& c=*impl_;
    (void)projected_base();
    auto& m=*c.migration;
    if (slots.size()>kBatch || !m.config.replicate || m.leased.any() || m.dedicated ||
        m.poisoned || (m.active && !m.pending) || m.keys.size()<2*kBatch)
        throw std::logic_error("Invalid staging pool");
    // Reserve BEFORE projection. Streaming banks are excluded while active.
    // Prior groups use the same producer FIFO and already enqueued the
    // terminal wait. Keep every pending slot out of the free set as well.
    Migration::Reserved reserved;
    if (m.pending)
        for (const auto& move:m.moves)
            if (move.slot<m.keys.size()) reserved.set(move.slot);
    for (auto& index:slots) {
        const auto i=m.select_victim(reserved,true);
        reserved.set(i);
        if (m.keys[i]!=empty_key) {
            if (m.policy.protected_now(m.keys[i])) ++c.counters.soft_evictions;
            m.assign_slot(i,empty_key);
            c.slots[i].expert=-1;
            --c.counters.device_experts;
            ++c.counters.evictions;
        }
        index=int(i);
    }
}

void ExpertCache::project_layer(int* dst, size_t layer, bool incremental) const {
    if (!dst || !impl_->migration || impl_->migration->by_key.size()!=40*256 || impl_->count!=256)
        throw std::logic_error("Missing projection storage");
    auto& m = *impl_->migration;
    if (layer>=40 || m.poisoned || (m.active && !m.pending))
        throw std::logic_error("Stale projected route");
    if (incremental && layer) {
        if (!m.pending) throw std::logic_error("Missing decode generation");
        for (const auto& move : m.moves) {
            *dst++ = move.victim==empty_key ? -1 : int(move.victim);
            *dst++ = int(move.key);
            *dst++ = int(move.slot);
        }
    } else {
        const auto first = incremental ? 0 : layer*256;
        const auto size = incremental ? 40*256 : 256;
        for (int i=0; i<size; ++i) {
            const auto slot = m.by_key[first+i];
            dst[i] = slot==empty_key ? -1 : int(slot);
        }
    }
    if (m.leased.any()) {
        if (incremental) throw std::logic_error("MoE: prefetch requires complete layer projection");
        auto& forecast = m.forecasts[layer];
        for (size_t j=0; j<forecast.count; ++j) {
            const auto i = forecast.slots[j];
            const auto& slot = impl_->slots[i];
            const auto status = cudaEventQuery(slot.last_use.value);
            if (status==cudaErrorNotReady) {
                dst[slot.expert] = -1;
                m.invisible.set(i);
            } else {
                CUDA_CHECK_THROW(status);
                m.invisible.reset(i);
#ifdef BLACKWELL_QSA_RESEARCH
                char label[80];
                std::snprintf(label,sizeof(label),"wave15.ready.%zu.%d",layer,slot.expert);
                QSA_RANGE(label);
#endif
            }
        }
        forecast.projected = true;
    }
}

int ExpertCache::projected_slot(size_t layer, int id) const {
    if (!impl_->migration || impl_->migration->by_key.size()!=40*256 || impl_->count!=256)
        throw std::logic_error("Missing projection storage");
    const auto& m = *impl_->migration;
    if (layer>=40 || unsigned(id)>=256 || m.active || m.poisoned)
        throw std::logic_error("Invalid projected lookup");
    const auto slot = m.by_key.at(layer*256+id);
    return slot==empty_key || m.invisible[slot] ? -1 : int(slot);
}

void ExpertCache::issue_oracle(size_t layer, std::span<const unsigned char,8> ids, OracleRow& row,
                               cudaEvent_t release, cudaEvent_t ready) {
    auto& c=*impl_;
    if (!c.migration || layer>=40 || !c.direct_bytes || c.count!=256 || c.host.size()!=40*256 ||
        c.slots.size()<320 || c.faulted || !ready)
        throw std::logic_error("Invalid continuous expert cache");
    auto& m=*c.migration;
    if (m.config.routing!=6656 || !m.config.replicate || !m.config.reclaim_banks || m.config.elastic ||
        m.config.inject || m.active || m.rows!=1 || !m.generation || m.leased.count()!=layer*8)
        throw std::logic_error("Invalid continuous token order");
    if (!layer && m.keys.size()<c.slots.size()) c.reclaim_banks();
    m.oracle_epoch=true;
    std::fill_n(row.table,256,-1);
    row.copied=0;
    for (unsigned r=0;r<8;++r) {
        const int id=ids[r];
        if (std::find(ids.begin(),ids.begin()+r,id)!=ids.begin()+r)
            throw std::invalid_argument("Duplicate continuous expert");
        const size_t key=c.index(layer,id);
        c.check_readers(key);
        const auto i=m.lookup(key);
        if (i<m.keys.size()) {
            if (m.leased[i] || c.slots[i].layer!=layer || c.slots[i].expert!=id)
                throw std::logic_error("Stale continuous expert");
            m.leased.set(i);
            row.table[id]=int(i);
            ++c.counters.hits;
        }
    }
    for (unsigned r=0;r<8;++r) {
        const int id=ids[r];
        if (row.table[id]>=0) continue;
        const size_t key=c.index(layer,id);
        const auto i=m.select_victim(m.leased,true,0,m.keys.size(),layer);
        if (i>=m.keys.size()) throw std::logic_error("Missing continuous expert slot");
        // No in-token reuse. The prior token completed at its terminal
        // fence. Existing last-use records also cover ordinary prefill.
        if (!row.copied && release) CUDA_CHECK_THROW(cudaStreamWaitEvent(c.transfer,release,0));
        auto& slot=c.slots[i];
        if (!m.joined_oracle[i]) {
            CUDA_CHECK_THROW(cudaStreamWaitEvent(c.transfer,slot.last_use.value,0));
            m.joined_oracle.set(i);
        }
        upload_record(layer,id,i,c.transfer);
        if (m.keys[i]!=empty_key) ++c.counters.evictions;
        else {
            ++c.counters.device_experts;
            c.counters.peak_device_experts=(std::max)(c.counters.peak_device_experts,c.counters.device_experts);
        }
        m.assign_slot(i,key);
        slot.layer=layer;
        slot.expert=id;
        m.leased.set(i);
        row.table[id]=int(i);
        row.copied|=1u<<r;
        ++c.counters.misses;
        if (layer>=2) ++c.counters.prefetch_uploads;
        c.counters.direct_bytes+=c.stride;
        c.counters.upload_bytes+=c.stride;
    }
    std::array<int,8> order{0,1,2,3,4,5,6,7};
    std::sort(order.begin(),order.end(),[&](int a,int b){return ids[a]<ids[b];});
    for (int r:order) m.policy.touch_decode(c.index(layer,ids[r]),!(row.copied&(1u<<r)));
#ifdef BLACKWELL_QSA_RESEARCH
    char label[48];
    std::snprintf(label,sizeof(label),"wave18.ready.%zu",layer);
    QSA_RANGE(label);
#endif
    CUDA_CHECK_THROW(cudaEventRecord(ready,c.transfer));
}

void ExpertCache::finish_oracle() {
    auto& m=*impl_->migration;
    if (m.leased.count()!=320) throw std::logic_error("Incomplete continuous token");
    impl_->counters.batches+=40;
    m.leased.reset();
}

bool ExpertCache::on_device(size_t layer, int expert) const {
    const auto& c = *impl_;
    if (c.host.empty() || c.faulted || (c.migration && c.migration->active) ||
        layer >= c.host.size() / c.count ||
        expert < 0 || size_t(expert) >= c.count)
        throw std::logic_error("MoE: unavailable exclusive record");
    if (c.migration && !c.migration->by_key.empty()) {
        const auto i = c.migration->lookup(c.index(layer,expert));
        if (i == c.migration->keys.size()) return false;
        if (c.slots[i].layer != layer || c.slots[i].expert != expert)
            throw std::logic_error("MoE: inconsistent expert mapping");
        return true;
    }
    const auto owners = std::count_if(c.slots.begin(), c.slots.end(), [&](const Slot& s) {
        return s.layer == layer && s.expert == expert;
    });
    const bool present = bool(c.host[c.index(layer, expert)]);
    const bool replica = c.migration && c.migration->config.replicate;
    if (replica ? (!present || owners > 1) : (owners + present != 1))
        throw std::logic_error("MoE: lost or duplicated expert");
    return owners == 1;
}

size_t ExpertCache::pinned_bytes() const { return impl_->pinned.capacity() + impl_->direct_bytes; }
size_t ExpertCache::device_bytes() const {
    size_t bytes = impl_->device.size_bytes();
    for (const auto& slab : impl_->slabs) bytes += slab.size_bytes();
    return bytes;
}

// Fixed event table. Only the active prefix participates in victim selection.
// Every retired slot remains backed by its immutable preload.
void ExpertCache::resize_replicas(size_t n) {
    auto& c = *impl_;
    if (c.slabs.empty() || !c.migration || c.faulted || c.migration->active ||
        c.migration->poisoned || !n || n>c.slots.size() || (n!=c.slots.size() && n%slab_slots))
        throw std::logic_error("MoE: invalid replica resize");
    auto& keys = c.migration->keys;
    if (n < keys.size()) {
        for (size_t i=n; i<keys.size(); ++i)
            CUDA_CHECK_THROW(cudaEventSynchronize(c.slots[i].last_use.value));
        for (size_t i=n; i<keys.size(); ++i) {
            if (c.slots[i].expert < 0) continue;
            c.slots[i].expert = -1;
            --c.counters.device_experts;
            ++c.counters.evictions;
        }
        c.slabs.resize(n/slab_slots);
    } else {
        const auto old = c.slabs.size();
        try {
            for (size_t i=keys.size(); i<n; i+=slab_slots)
                c.slabs.emplace_back((std::min)(slab_slots,n-i)*c.stride);
        } catch (...) {
            c.slabs.resize(old);
            throw;
        }
    }
    keys.resize(n); // reserved at construction
}

ExpertView ExpertCache::acquire(size_t layer, int expert) {
    if (!impl_->host.empty()) throw std::logic_error("MoE: expected a BF16 bank");
    const auto* dst = acquire_bytes(layer, expert);
    return {dst, dst + 2 * (impl_->stride / 3)};
}

const uint8_t* ExpertCache::acquire_record(size_t layer, int expert) {
    if (impl_->host.empty()) throw std::logic_error("MoE: expected exclusive preload");
    return acquire_bytes(layer, expert);
}

const uint8_t* ExpertCache::acquire_bytes(size_t layer, int expert) {
    auto& cache = *impl_;
    if (cache.borrowed || cache.faulted || cache.migration)
        throw std::logic_error("MoE: finish the active expert or clear the cache");
    const auto layers = cache.host.empty() ? cache.banks.size() : cache.host.size() / cache.count;
    if (layer >= layers || expert < 0 || static_cast<size_t>(expert) >= cache.count)
        throw std::invalid_argument("MoE: layer or expert ID out of range");

    // With at most sixteen slots a linear scan needs no dynamic lookup table.
    auto* victim = cache.slots.data();
    for (auto& candidate : cache.slots) {
        if (candidate.layer == layer && candidate.expert == expert) {
            victim = &candidate;
            break;
        }
        if (candidate.stamp < victim->stamp) victim = &candidate;
    }
    auto* dst = cache.address(*victim);
    if (victim->layer == layer && victim->expert == expert)
        ++cache.counters.hits;
    else
        cache.stage(*victim, dst, layer, expert);

    victim->stamp = cache.counters.hits + cache.counters.misses;
    cache.borrowed = victim;
    return dst;
}

void ExpertCache::release() {
    auto& cache = *impl_;
    if (!cache.borrowed) throw std::logic_error("MoE: release without an acquired expert");
    // Keep per-slot fences for the asynchronous BF16 disk path.
    if (cache.host.empty())
        CUDA_CHECK_THROW(cudaEventRecord(cache.borrowed->last_use.value, nullptr));
    cache.borrowed = nullptr;
}

bool ExpertCache::pending_group() const noexcept {
    return impl_->migration && impl_->migration->pending;
}

void ExpertCache::finish_group(std::span<const int> status, std::stop_token stop) {
    auto& c = *impl_;
    QSA_RANGE("QSA.deferred_check");
    if (!pending_group() || status.empty()) throw std::logic_error("MoE: missing deferred group or status");
    auto& m = *c.migration;
    try {
        // Normally already complete via the next route D2H. Also cover
        // standalone callers without reading pinned memory prematurely.
        auto ready = cudaEventQuery(m.pending);
        if (ready == cudaErrorNotReady) CUDA_CHECK_THROW(cudaEventSynchronize(m.pending));
        else CUDA_CHECK_THROW(ready);
        if (std::any_of(status.begin(),status.end(),[](int v){return v != 0;}))
            throw std::runtime_error("Invalid deferred expert batch");
        if (m.config.inject) m.config.inject(FaultPoint::Commit,kBatch-1);
        if (stop.stop_requested()) throw OperationCancelled("MoE: deferred publication cancelled");
        for (auto handle : m.pending_handles) m.queue.complete(handle);
    } catch (...) {
        ++c.counters.cancellations;
        clear();
        throw;
    }
    c.counters.last_victim_plus_one.fill(0);
    for (size_t r=0;r<kBatch;++r) {
        const auto& move=m.moves[r];
        if (m.pending_cpu & (1u<<r)) { ++c.counters.misses; continue; }
        if (m.pending_hits & (uint64_t{1}<<r)) ++c.counters.hits;
        else if (c.counters.last_late_mask & (uint64_t{1}<<r)) ++c.counters.misses;
        else {
            if (move.victim != empty_key) c.counters.last_victim_plus_one[r]=move.victim+1;
            c.publish(r,move);
        }
    }
    c.counters.prefetch_ready += std::popcount(c.counters.last_prefetch_mask);
    c.counters.prefetch_late += std::popcount(c.counters.last_late_mask);
    c.counters.last_hit_mask=m.pending_hits;
    c.counters.soft_evictions+=m.pending_soft;
    ++c.counters.batches;
    m.pending=nullptr;
    m.active=false;
}

void ExpertCache::clear() {
    auto& cache = *impl_;
    if (pending_group()) {
        // Replica-only. drain_slots waits for all last-use records before
        // discarding both maps, including projected but unpublished keys.
        if (cache.migration->pending_cpu==255)
            CUDA_CHECK_THROW(cudaEventSynchronize(cache.migration->pending));
        cache.migration->pending=nullptr;
        cache.migration->active=false;
    }
    if (cache.migration && cache.migration->active) throw std::logic_error("MoE: active migration");
    cache.faulted = true;
    cache.borrowed = nullptr;
    if (cache.migration) cache.drain_slots();
    else {
        CUDA_CHECK_THROW(cudaStreamSynchronize(cache.transfer));
        CUDA_CHECK_THROW(cudaStreamSynchronize(nullptr));
        for (auto& slot : cache.slots) cache.retire(slot);
    }
    cache.faulted = false;
}

CacheStats ExpertCache::stats() const noexcept { return impl_->counters; }

} // namespace blackwell::moe

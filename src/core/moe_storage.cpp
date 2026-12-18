#include "moe_storage.h"
#include "memory_pool.h"  // PinnedHostPool, DeviceBuffer, ModelConfig, SafetensorsLoader

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace blackwell::moe {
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
    const size_t stride;
    DeviceBuffer<uint8_t> device;
    PinnedHostPool pinned;
    std::vector<Slot> slots;
    // Two host buffers, up to 8 expert ranges each. Alternate halves on
    // misses, with an independent DMA completion event per range.
    std::vector<Event> copied;
    cudaStream_t transfer = nullptr;
    size_t next_host = 0;
    Slot* borrowed = nullptr;
    bool faulted = false;
    CacheStats counters;

    Impl(const ModelConfig& cfg, const SafetensorsLoader& experts, size_t capacity)
        : banks(collect_banks(cfg, experts)), count(cfg.moe.num_experts),
          stride(bytes_per_expert(cfg)), device(capacity * stride),
          pinned(2 * std::min<size_t>(capacity, 8) * stride), slots(capacity),
          copied(pinned.capacity() / stride) {
        // Last potentially throwing operation. Members own all earlier allocations.
        CUDA_CHECK_THROW(cudaStreamCreateWithFlags(&transfer, cudaStreamNonBlocking));
    }

    ~Impl() {
        // Also safe after a failed enqueue or cancellation before release().
        cudaStreamSynchronize(transfer);
        cudaStreamSynchronize(nullptr);
        cudaStreamDestroy(transfer);
    }

    void stage(Slot& slot, uint8_t* dst, size_t layer, int expert) {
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
        if (slot.expert >= 0) ++counters.evictions;
        slot.layer = layer;
        slot.expert = expert;
        ++counters.misses;
        counters.bytes_read += stride;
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

ExpertCache::~ExpertCache() = default;

ExpertView ExpertCache::acquire(size_t layer, int expert) {
    auto& cache = *impl_;
    if (cache.borrowed || cache.faulted)
        throw std::logic_error("MoE: finish the active expert or clear the cache");
    if (layer >= cache.banks.size() || expert < 0 || static_cast<size_t>(expert) >= cache.count)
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
    auto* dst = cache.device.get() + static_cast<size_t>(victim - cache.slots.data()) * cache.stride;
    if (victim->layer == layer && victim->expert == expert)
        ++cache.counters.hits;
    else
        cache.stage(*victim, dst, layer, expert);

    victim->stamp = cache.counters.hits + cache.counters.misses;
    cache.borrowed = victim;
    return {dst, dst + 2 * (cache.stride / 3)};
}

void ExpertCache::release() {
    auto& cache = *impl_;
    if (!cache.borrowed) throw std::logic_error("MoE: release without an acquired expert");
    CUDA_CHECK_THROW(cudaEventRecord(cache.borrowed->last_use.value, nullptr));
    cache.borrowed = nullptr;
}

void ExpertCache::clear() {
    auto& cache = *impl_;
    CUDA_CHECK_THROW(cudaStreamSynchronize(cache.transfer));
    CUDA_CHECK_THROW(cudaStreamSynchronize(nullptr));
    for (auto& slot : cache.slots) {
        slot.expert = -1;
        slot.stamp = 0;
    }
    cache.borrowed = nullptr;
    cache.faulted = false;
}

CacheStats ExpertCache::stats() const noexcept { return impl_->counters; }

} // namespace blackwell::moe

#include "moe_storage.h"
#include "dsv2_trace.h"
#include "memory_pool.h"  // PinnedHostPool, DeviceBuffer, ModelConfig, SafetensorsLoader

#include <algorithm>
#include <cmath>
#include <cstring>
#include <tuple>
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
#include <stdexcept>
#include <string>
#include <vector>

namespace blackwell::moe {
namespace {

// Map checkpoint tensors to packed ranges before allocating cache storage.
// No family-specific handling is needed during a RAM/VRAM swap.
using Bank = std::vector<TensorEntry>;
using Layout = ModelConfig::MoeConfig::Layout;

void check_tensor(const TensorEntry& entry, const std::vector<size_t>& shape, size_t bytes,
                  const char* dtype = "BF16") {
    // The loader already checks offsets against its header. Validate tensor
    // extent as well, so one invalid stride cannot escape into the next bank.
    if (entry.dtype != dtype || entry.shape != shape || entry.byte_size != bytes)
        throw std::runtime_error("MoE: inconsistent expert geometry for " + entry.name);
    const auto path = std::filesystem::path(entry.file_path);
    if (path.extension() != ".safetensors")
        throw std::runtime_error("MoE: expected a complete safetensors shard for " + entry.name);
    const auto length = std::filesystem::file_size(path);
    if (length > static_cast<uintmax_t>((std::numeric_limits<std::streamoff>::max)()) ||
        entry.file_offset > length || bytes > length - entry.file_offset)
        throw std::runtime_error("MoE: invalid expert range in " + entry.file_path);
}

std::vector<Bank> collect_banks(const ModelConfig& cfg, const SafetensorsLoader& experts) {
    const size_t h = cfg.hidden_dim, i = cfg.moe.intermediate_dim, e = cfg.moe.num_experts;
    const auto stride = ExpertCache::bytes_per_expert(cfg);
    const auto total = ExpertCache::host_bytes(cfg) / stride;
    const bool split = cfg.moe.layout == Layout::SplitE4M3Tensorwise;
    std::vector<Bank> banks(total);
    std::vector<std::tuple<std::string, size_t, size_t>> ranges;
    auto tensor = [&](const std::string& name, std::vector<size_t> shape, size_t bytes,
                      const char* dtype = "BF16") -> const TensorEntry& {
        const auto& t = experts.get_tensor(name);
        check_tensor(t, shape, bytes, dtype);
        ranges.emplace_back(t.file_path, t.file_offset, t.file_offset + bytes);
        return t;
    };
    for (size_t layer = cfg.moe.dense_prefix; layer < cfg.num_layers; ++layer) {
        const auto p = cfg.weight_prefix + "layers." + std::to_string(layer) + ".mlp.experts.";
        auto* bank = banks.data() + (layer - cfg.moe.dense_prefix) * e;
        if (split) {
            for (size_t id = 0; id < e; ++id) {
                const auto base = p + std::to_string(id) + ".";
                auto& parts = bank[id];
                for (std::string proj : {"gate", "up", "down"}) {
                    const auto shape = proj == "down" ? std::vector<size_t>{h,i} : std::vector<size_t>{i,h};
                    parts.push_back(tensor(base + proj + "_proj.weight", shape, h*i, "F8_E4M3"));
                }
                for (std::string proj : {"gate", "up", "down"})
                    parts.push_back(tensor(base + proj + "_proj.weight_scale_inv", {1,1}, 4, "F32"));
            }
        } else {
            const auto& gate = tensor(p + "gate_up_proj", {e, 2*i, h}, e * 4*i*h);
            const auto& down = tensor(p + "down_proj", {e, h, i}, e * 2*i*h);
            for (size_t id = 0; id < e; ++id) {
                bank[id] = {gate, down};
                for (auto& part : bank[id]) {
                    part.byte_size /= e;
                    part.file_offset += id * part.byte_size;
                }
            }
        }
    }
    std::sort(ranges.begin(), ranges.end());
    for (size_t n = 1; n < ranges.size(); ++n) {
        const auto& [path, begin, end] = ranges[n];
        if (path == std::get<0>(ranges[n-1]) && begin < std::get<2>(ranges[n-1]))
            throw std::runtime_error("MoE: overlapping projections in " + path);
    }
    return banks;
}

void read_bank(const Bank& bank, uint8_t* dst, bool fp8) {
    for (const auto& t : bank) {
        std::ifstream in(t.file_path, std::ios::binary);
        if (!in.seekg(t.file_offset).read(reinterpret_cast<char*>(dst), t.byte_size))
            throw std::runtime_error("MoE: cannot read " + t.name + " from " + t.file_path);
        dst += t.byte_size;
    }
    if (fp8) {
        float scales[3];
        std::memcpy(scales, dst - sizeof(scales), sizeof(scales));
        for (float scale : scales)
            if (!std::isfinite(scale) || scale <= 0)
                throw std::runtime_error("MoE: invalid E4M3 scale");
    }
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
    // E4M3 stores three aligned matrices followed by three FP32 scales.
    if (!cfg.hidden_dim || !cfg.moe.intermediate_dim ||
        cfg.hidden_dim > (std::numeric_limits<size_t>::max)() / 6 / cfg.moe.intermediate_dim)
        throw std::invalid_argument("MoE: invalid hidden or intermediate dimension");
    const size_t matrix = cfg.hidden_dim * cfg.moe.intermediate_dim;
    if (cfg.moe.layout == Layout::SplitE4M3Tensorwise) {
        if (matrix % alignof(float)) throw std::invalid_argument("MoE: unaligned E4M3 scales");
        return 3 * matrix + 3 * sizeof(float);
    }
    return 6 * matrix;
}

size_t ExpertCache::host_bytes(const ModelConfig& cfg) {
    const auto stride = bytes_per_expert(cfg);
    const size_t e = cfg.moe.num_experts, layers = cfg.num_layers - cfg.moe.dense_prefix;
    if (cfg.num_layers <= cfg.moe.dense_prefix || !e || e > INT_MAX ||
        layers > (std::numeric_limits<size_t>::max)() / stride / e)
        throw std::invalid_argument("MoE: empty or oversized expert banks");
    return layers * e * stride;
}

void ExpertCache::validate(const ModelConfig& cfg, const SafetensorsLoader& experts) {
    (void)collect_banks(cfg, experts);
}

struct ExpertCache::Impl {
    const std::vector<Bank> banks;
    const size_t first, count;
    const bool fp8;
    std::vector<std::unique_ptr<uint8_t[]>> host;
    Slot* restore = nullptr; // victim saved in pinned memory if H2D fails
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

    Impl(const ModelConfig& cfg, const SafetensorsLoader& experts, size_t capacity, bool exclusive)
        : banks(collect_banks(cfg, experts)), first(cfg.moe.dense_prefix), count(cfg.moe.num_experts),
          fp8(cfg.moe.layout == Layout::SplitE4M3Tensorwise), host(exclusive ? banks.size() : 0),
          stride(bytes_per_expert(cfg)), device(capacity * stride),
          pinned(2 * (exclusive ? 1 : std::min<size_t>(capacity, 8)) * stride), slots(capacity),
          copied(pinned.capacity() / stride) {
        for (size_t n = 0; n < host.size(); ++n) {
            host[n] = std::make_unique_for_overwrite<uint8_t[]>(stride);
            read_bank(banks[n], host[n].get(), fp8);
            ++counters.host_experts;
            counters.bytes_read += stride;
        }
        // Last potentially throwing operation. Members own all earlier allocations.
        CUDA_CHECK_THROW(cudaStreamCreateWithFlags(&transfer, cudaStreamNonBlocking));
    }

    ~Impl() {
        // Also safe after a failed enqueue or cancellation before release().
        cudaStreamSynchronize(transfer);
        cudaStreamSynchronize(nullptr);
        cudaStreamDestroy(transfer);
    }

    size_t index(size_t layer, int expert) const { return (layer - first) * count + expert; }

    uint8_t* address(Slot& slot) {
        return device.get() + static_cast<size_t>(&slot - slots.data()) * stride;
    }

    // Only the pinned ranges may contain transient copies. The source RAM
    // block is reused for the victim, so steady-state swaps never allocate.
    void swap_in(Slot& slot, uint8_t* dst, size_t key) {
        auto& incoming = host[key];
        if (!incoming) throw std::logic_error("MoE: missing host owner");
        auto* upload = static_cast<uint8_t*>(pinned.base());
        auto* download = upload + stride;
        dsv2::trace::Range swap("ds/swap");
        {
            dsv2::trace::Range copy("ds/pack");
            std::memcpy(upload, incoming.get(), stride);
        }
        faulted = true;
        if (slot.expert >= 0) {
            CUDA_CHECK_THROW(cudaStreamWaitEvent(transfer, slot.last_use.value, 0));
            CUDA_CHECK_THROW(cudaMemcpyAsync(download, dst, stride, cudaMemcpyDeviceToHost, transfer));
            CUDA_CHECK_THROW(cudaStreamSynchronize(transfer));
            restore = &slot;
        }
        CUDA_CHECK_THROW(cudaMemcpyAsync(dst, upload, stride, cudaMemcpyHostToDevice, transfer));
        CUDA_CHECK_THROW(cudaStreamSynchronize(transfer));
        if (restore) {
            dsv2::trace::Range copy("ds/unpack");
            std::memcpy(incoming.get(), download, stride);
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
            stage_disk(slot, dst, key);
            counters.bytes_read += stride;
        } else {
            swap_in(slot, dst, key);
        }
        if (slot.expert >= 0) ++counters.evictions;
        else ++counters.device_experts;
        slot.layer = layer;
        slot.expert = expert;
        ++counters.misses;
    }

    void stage_disk(Slot& slot, uint8_t* dst, size_t key) {
        const size_t half = copied.size() / 2;
        const size_t row = (next_host % 2) * half + next_host / 2;
        const auto ready = copied[row].value;
        auto* src = static_cast<uint8_t*>(pinned.base()) + row * stride;
        // A newly created event has no pending work. Reuse host memory only
        // after DMA ends, independently of compute still reading the GPU slot.
        CUDA_CHECK_THROW(cudaEventSynchronize(ready));
        read_bank(banks[key], src, fp8);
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

    void retire(Slot& slot) {
        if (slot.expert < 0) return;
        if (!host.empty()) {
            auto block = std::make_unique_for_overwrite<uint8_t[]>(stride);
            auto* src = static_cast<uint8_t*>(pinned.base());
            if (restore == &slot) {
                src += stride;
                restore = nullptr;
            } else {
                CUDA_CHECK_THROW(cudaMemcpy(src, address(slot), stride, cudaMemcpyDeviceToHost));
            }
            std::memcpy(block.get(), src, stride);
            host[index(slot.layer, slot.expert)] = std::move(block);
            ++counters.host_experts;
            ++counters.writebacks;
        }
        --counters.device_experts;
        slot.expert = -1;
        slot.stamp = 0;
    }
};

ExpertCache::ExpertCache(const ModelConfig& cfg, const SafetensorsLoader& experts, size_t slots, size_t host_budget) {
    const size_t stride = bytes_per_expert(cfg);
    if (!slots || slots > kDefaultSlots || slots > kBudgetBytes / stride ||
        2 * (host_budget ? 1 : std::min<size_t>(slots, 8)) > kBudgetBytes / stride)
        throw std::invalid_argument("MoE: expert slots exceed the pinned or GPU budget, "
                                    "choose 1 to 16 slots fitting 96 MiB per pool");
    if (host_budget) {
        const auto required = host_bytes(cfg);
        if (required > host_budget)
            throw std::invalid_argument("MoE: exclusive pool exceeds host budget");
#ifdef _WIN32
        MEMORYSTATUSEX mem{};
        mem.dwLength = sizeof(mem);
        if (!GlobalMemoryStatusEx(&mem) ||
            std::min(mem.ullAvailPhys, mem.ullAvailPageFile) < required ||
            std::min(mem.ullAvailPhys, mem.ullAvailPageFile) - required < (2ull << 30) + 2 * stride)
            throw std::runtime_error("MoE: insufficient free RAM or commit for exclusive cache");
#endif
    }
    impl_ = std::make_unique<Impl>(cfg, experts, slots, host_budget != 0);
}

ExpertCache::~ExpertCache() = default;

ExpertView ExpertCache::acquire(size_t layer, int expert) {
    auto& cache = *impl_;
    if (cache.borrowed || cache.faulted)
        throw std::logic_error("MoE: finish the active expert or clear the cache");
    if (layer < cache.first || layer - cache.first >= cache.banks.size() / cache.count ||
        expert < 0 || static_cast<size_t>(expert) >= cache.count)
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
    const size_t matrices = cache.stride - (cache.fp8 ? 3 * sizeof(float) : 0);
    return {dst, dst + 2 * (matrices / 3),
            cache.fp8 ? reinterpret_cast<const float*>(dst + matrices) : nullptr};
}

void ExpertCache::release() {
    auto& cache = *impl_;
    if (!cache.borrowed) throw std::logic_error("MoE: release without an acquired expert");
    CUDA_CHECK_THROW(cudaEventRecord(cache.borrowed->last_use.value, nullptr));
    cache.borrowed = nullptr;
}

void ExpertCache::clear() {
    auto& cache = *impl_;
    cache.faulted = true;
    cache.borrowed = nullptr;
    CUDA_CHECK_THROW(cudaStreamSynchronize(cache.transfer));
    CUDA_CHECK_THROW(cudaStreamSynchronize(nullptr));
    for (auto& slot : cache.slots) cache.retire(slot);
    cache.faulted = false;
}

CacheStats ExpertCache::stats() const noexcept { return impl_->counters; }

} // namespace blackwell::moe

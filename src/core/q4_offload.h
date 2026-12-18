#pragma once
#ifdef BLACKWELL_Q4_DRAFTS

#include "kernels/moe_router.cuh"
#include "memory_pool.h"
#include "moe_storage.h"
#include <algorithm>
#include <bitset>
#include <cmath>
#include <cstring>
#include <span>
#include <utility>
#include <vector>

namespace blackwell::qwen4 {

// One owner thread, legacy default stream, one outstanding device view.
// Payloads are opaque synthetic gate/up/down records including all scales.
// No export layout or quantization convention is inferred here.
class ExclusiveExperts {
    static constexpr size_t empty = size_t(-1);
    struct Slot { size_t key = empty, stamp = 0; };

public:
    using Payload = std::vector<uint8_t>;
    using Bank = std::vector<Payload>; // layer-major, then expert

    ExclusiveExperts(Bank&& bank, size_t experts, size_t slots)
        : experts_(experts), bytes_(bank.empty() ? 0 : bank.front().size()) {
        constexpr size_t cap = moe::ExpertCache::kBudgetBytes;
        if (!experts || experts > moe::kMaxRouterExperts || bank.size() % experts ||
            !bytes_ || bytes_ % 16 || bytes_ > cap || !slots || slots > bank.size() ||
            slots > moe::ExpertCache::kDefaultSlots || slots > cap / bytes_)
            throw std::invalid_argument("Invalid synthetic expert bank or budget");
        for (const auto& data : bank)
            if (data.size() != bytes_) throw std::invalid_argument("Unequal expert records");

        slots_.resize(slots);
        stage_.reserve(bytes_);
        device_.allocate(bytes_ * slots);
        host_ = std::move(bank);
    }

    ~ExclusiveExperts() {
        if (leased_ || transferring_) (void)cudaStreamSynchronize(nullptr);
    }

    size_t pinned_bytes() const { return stage_.capacity(); }
    size_t device_bytes() const { return device_.size_bytes(); }

    bool on_device(size_t layer, int expert) const {
        const auto key = index(layer, expert);
        const auto count = std::count_if(slots_.begin(), slots_.end(),
                                        [key](Slot s) { return s.key == key; });
        if (count + !host_[key].empty() != 1)
            throw std::logic_error("Lost or duplicated expert");
        return count == 1;
    }

    [[nodiscard]] const uint8_t* acquire(size_t layer, int expert) {
        if (leased_ || transferring_) throw std::logic_error("Release or cancel before reuse");
        const auto key = index(layer, expert);
        auto it = std::find_if(slots_.begin(), slots_.end(),
                               [key](Slot s) { return s.key == key; });
        if (it == slots_.end()) {
            it = std::min_element(slots_.begin(), slots_.end(),
                                  [](Slot a, Slot b) { return a.stamp < b.stamp; });
            auto* ptr = device_.get() + (it - slots_.begin()) * bytes_;
            auto* stage = static_cast<uint8_t*>(stage_.base());
            if (it->key != empty) {
                Payload victim(bytes_);
                CUDA_CHECK_THROW(cudaMemcpy(stage, ptr, bytes_, cudaMemcpyDeviceToHost));
                std::memcpy(victim.data(), stage, bytes_);
                host_[it->key].swap(victim);
                *it = {}; // On upload failure both records remain available in RAM.
            }
            std::memcpy(stage, host_[key].data(), bytes_);
            transferring_ = true;
            CUDA_CHECK_THROW(cudaMemcpy(ptr, stage, bytes_, cudaMemcpyHostToDevice));
            CUDA_CHECK_THROW(cudaStreamSynchronize(nullptr));
            transferring_ = false;
            std::memset(stage, 0, bytes_);
            Payload{}.swap(host_[key]); // release capacity, no host mirror
            it->key = key;
        }
        it->stamp = ++clock_;
        leased_ = true;
        return device_.get() + (it - slots_.begin()) * bytes_;
    }

    void release() {
        if (!leased_) throw std::logic_error("No leased expert");
        CUDA_CHECK_THROW(cudaStreamSynchronize(nullptr));
        leased_ = false;
    }

    void cancel() {
        if (leased_) release();
        if (transferring_) {
            CUDA_CHECK_THROW(cudaStreamSynchronize(nullptr));
            std::memset(stage_.base(), 0, bytes_);
            transferring_ = false;
        }
    }

    // One downloaded launch_router_topk row. Validate all ranks before handing
    // out the first lease. The callback may enqueue default-stream work only.
    template<class Consume>
    void dispatch(size_t layer, std::span<const int> ids, std::span<const float> scores,
                  Consume&& consume) {
        if (ids.empty() || ids.size() > experts_ || ids.size() != scores.size())
            throw std::invalid_argument("Invalid routing shape");
        std::bitset<moe::kMaxRouterExperts> seen;
        float sum = 0;
        for (size_t i = 0; i < ids.size(); ++i) {
            (void)index(layer, ids[i]);
            if (seen.test(ids[i]) || !std::isfinite(scores[i]) || scores[i] < 0 || scores[i] > 1)
                throw std::invalid_argument("Invalid routing rank");
            seen.set(ids[i]);
            sum += scores[i];
        }
        if (std::abs(sum - 1.0f) > 1e-4f)
            throw std::invalid_argument("Unnormalized routing scores");
        for (size_t i = 0; i < ids.size(); ++i) {
            const auto* data = acquire(layer, ids[i]);
            try {
                consume(ids[i], scores[i], data);
            } catch (...) {
                cancel();
                throw;
            }
            release();
        }
    }

private:
    size_t index(size_t layer, int expert) const {
        if (layer >= host_.size() / experts_ || expert < 0 || size_t(expert) >= experts_)
            throw std::invalid_argument("Invalid expert key");
        return layer * experts_ + size_t(expert);
    }

    size_t experts_, bytes_, clock_ = 0;
    bool leased_ = false, transferring_ = false;
    Bank host_;
    std::vector<Slot> slots_;
    PinnedHostPool stage_;
    DeviceBuffer<uint8_t> device_;
};

} // namespace blackwell::qwen4
#endif

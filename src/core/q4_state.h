#pragma once
#ifdef BLACKWELL_Q4_DRAFTS

#include "device_buffer.h"
#include "q4_cache.h"
#include "q4_decoder.h"
#include "q4_ngram.h"
#include <type_traits>

namespace blackwell::qwen4 {

// One owning thread. Append-only KV and completed groups have a visibility
// fence at the committed position. Every other mutable plane is shadowed.
// All state mutations are ordered on the legacy expert consumer stream.
class DecoderState {
    static constexpr size_t recurrent_size = 32 * 128 * 128;
    static constexpr size_t linear_size = recurrent_size + 3 * 8192;
    static constexpr size_t tails = 30 * linear_size;
    static constexpr size_t history = tails + 10 * 3 * 128;
    static constexpr size_t ple_size = 9 * 8192;
    static constexpr size_t mutable_size = history + 2 * ple_size;

    static size_t plane(int capacity, bool paged = false, bool research = false) {
        if (capacity < 4 || capacity > (paged && research ? wide_capacity : 4096)) throw std::invalid_argument("Q4 context");
        return (paged ? 0 : size_t(capacity) * 1024) + size_t(capacity / 4) * 128;
    }
    static int full(int layer) {
        if (layer < 0 || layer >= 40 || layer % 4 != 3) throw std::out_of_range("Q4 full layer");
        return layer / 4;
    }

    friend class DecoderSession;
    // Capture only. No kernels execute or transactional data changes.
    template<class Capture>
    void bind_planes(Capture&& capture) {
        if (active_ || !valid_) throw std::logic_error("Unavailable graph state");
        capture();
        std::swap(live_,pending_);
        try { capture(); }
        catch (...) { std::swap(live_,pending_); throw; }
        std::swap(live_,pending_);
    }

    int capacity_;
    QsaPath path_ = QsaPath::normal;
    PrefixCursor cursor_;
    DeviceBuffer<float> appended_, live_, pending_;
    std::unique_ptr<QsaCache> cache_;
    NgramHistory ids_;
    size_t phase_ = 0;
    bool valid_ = false, active_ = false, poisoned_ = false;

public:
    static size_t bytes(int capacity, bool paged = false) {
        return (10 * plane(capacity, paged) + 2 * mutable_size) * sizeof(float);
    }

    static size_t bytes(int capacity, bool paged, bool research) {
        if (research && !paged) throw std::invalid_argument("QSA study requires GPU pages");
        return (10 * plane(capacity,paged,research) + 2 * mutable_size) * sizeof(float);
    }

    explicit DecoderState(int capacity, KvMode mode = KvMode::legacy, QsaPath path = QsaPath::normal,
                          size_t kv_slots = 128, bool kv_async = false)
        : capacity_(capacity), path_(path), cursor_(size_t(capacity), 1),
          appended_(10 * plane(capacity, mode != KvMode::legacy,qsa_wide_path(path,mode))),
          live_(mutable_size), pending_(mutable_size) {
        if (mode != KvMode::legacy) cache_ = std::make_unique<QsaCache>(capacity,mode,path,kv_slots,kv_async);
        reset();
    }
    QsaPath path() const { return path_; }

    void reset() {
        if (active_ || poisoned_) throw std::logic_error("Unavailable Q4 chunk");
        valid_ = false;
        poisoned_ = true;
        if (cache_) cache_->reset();
        live_.zero();
        CUDA_CHECK_THROW(cudaStreamSynchronize(nullptr));
        cursor_.reset();
        ids_.reset();
        poisoned_ = false;
        valid_ = true;
    }

    size_t position() const { return cursor_.position(); }
    int capacity() const { return capacity_; }
    const NgramHistory& previous() const { return ids_; }

    float* recurrent(int layer) {
        if (layer < 0 || layer >= 40 || layer % 4 == 3) throw std::out_of_range("Q4 linear layer");
        return pending_.get() + size_t(layer - layer / 4) * linear_size;
    }
    float* conv(int layer) { return recurrent(layer) + recurrent_size; }
    QsaCache* cache() const { return cache_.get(); }
    float* k(int layer) {
        if (cache_) throw std::logic_error("No dense KV plane");
        return appended_.get() + full(layer) * plane(capacity_);
    }
    float* v(int layer) { return k(layer) + capacity_ * 512; }
    float* keys(int layer) {
        if (cache_) return appended_.get() + full(layer)*(appended_.count()/10);
        return v(layer) + capacity_ * 512;
    }
    float* tail(int layer) { return pending_.get() + tails + full(layer) * 384; }
    float* ple() { return pending_.get() + history + phase_ * ple_size; }
    float* next_ple() { return pending_.get() + history + (1 - phase_) * ple_size; }
#ifdef BLACKWELL_QSA_RESEARCH
    // transaction() normalizes the committed history to the first plane.
    void copy_ple_history(std::span<float> output) const {
        if (!valid_ || active_ || output.size()!=ple_size)
            throw std::logic_error("Invalid committed PLE snapshot");
        CUDA_CHECK_THROW(cudaMemcpy(output.data(), live_.get()+history,
                                    output.size_bytes(), cudaMemcpyDeviceToHost));
    }
#endif

    // One callback runs all layers of one token. A throw rolls back the
    // entire chunk, including earlier tokens. No partial position is exposed.
    template<class Step,class Validate=std::nullptr_t>
    void run(std::span<const uint32_t> ids, Step&& step, kv::Phase phase = kv::Phase::prefill,
             Validate validate=nullptr) {
        transaction(ids,[&](int start) {
            for (size_t i = 0; i < ids.size(); ++i) {
                step(i, start + static_cast<int>(i));
                advance_ple();
            }
        },phase,validate);
    }

    void advance_ple() { phase_ ^= 1; }

    template<class Tile,class Validate=std::nullptr_t>
    void transaction(std::span<const uint32_t> ids, Tile&& tile, kv::Phase phase,
                     Validate validate=nullptr) {
        if (!valid_ || active_) throw std::logic_error("Unavailable Q4 state");
        for (auto id : ids) if (id >= 248320) throw std::out_of_range("Q4 token");
        cursor_.begin(ids.size());
        active_ = true;
        try {
            if (cache_) cache_->begin(position(),ids.size(),phase);
            phase_ = 0;
            CUDA_CHECK_THROW(cudaMemcpyAsync(pending_.get(), live_.get(), live_.size_bytes(),
                                            cudaMemcpyDeviceToDevice, nullptr));
            tile(static_cast<int>(position()));
            if (phase_)
                CUDA_CHECK_THROW(cudaMemcpyAsync(next_ple(), ple(), ple_size * sizeof(float),
                                                cudaMemcpyDeviceToDevice, nullptr));
            if (cache_) cache_->seal();
            CUDA_CHECK_THROW(cudaStreamSynchronize(nullptr));
            // Validate mapped rows at the existing terminal fence, before
            // publishing either KV or the pending recurrent plane.
            if constexpr (!std::is_same_v<Validate,std::nullptr_t>) validate();
            if (cache_) cache_->commit();
            cursor_.finish_layer(0); // whole chunk is the sole commit unit
            std::swap(live_, pending_);
            ids_.append(ids);
            active_ = false;
        } catch (...) {
            valid_ = cudaStreamSynchronize(nullptr) == cudaSuccess;
            if (cache_ && !cache_->cancel()) valid_ = false;
            cursor_.cancel();
            active_ = false;
            poisoned_ = !valid_;
            if (poisoned_) throw std::runtime_error("Q4 state drain failed");
            throw;
        }
    }
};

} // namespace blackwell::qwen4
#endif

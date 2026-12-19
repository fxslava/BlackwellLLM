#pragma once
#ifdef BLACKWELL_Q4_DRAFTS
#include "memory_pool.h"
#include "q4_forward.h"
#include <future>
#include <atomic>
#include <stop_token>

namespace blackwell::qwen4 {

// One tile in flight. Legacy compute explicitly joins optional expert batches.
// run() drains both producer and consumer before returning or recycling storage.
class DecoderSession {
    static constexpr size_t tile = QsaCache::tile;
    static constexpr size_t row = 2048;
    static uint64_t next_sequence() {
        static std::atomic<uint64_t> next{1};
        return next.fetch_add(1,std::memory_order_relaxed);
    }
    uint64_t sequence_ = next_sequence();
    const Arithmetic arithmetic_;
    const size_t prompt_chunk_;
    DecoderState state_;
    PinnedHostPool staging_{tile * row};
    DeviceBuffer<uint8_t> rows_{tile * row};
    DeviceBuffer<float> scratch_{2 * 1024 * 1024};
    cudaStream_t transfer_ = nullptr;
    cudaEvent_t ready_ = nullptr;
    int device_ = 0;
    bool healthy_ = true, running_ = false;

public:
    explicit DecoderSession(int capacity, Arithmetic arithmetic = Arithmetic::ordered,
                            KvMode mode = KvMode::legacy, size_t prompt_chunk = tile)
        : arithmetic_(arithmetic), prompt_chunk_(prompt_chunk), state_(capacity,mode) {
        if (!prompt_chunk_ || prompt_chunk_ > tile)
            throw std::invalid_argument("Q4 prompt chunk must be in [1,64]");
        if (mode != KvMode::legacy && arithmetic != Arithmetic::bf16)
            throw std::invalid_argument("Paged QSA requires BF16");
        if (arithmetic != Arithmetic::ordered && arithmetic != Arithmetic::numpy && arithmetic != Arithmetic::bf16)
            throw std::invalid_argument("Unsupported Q4 arithmetic");
        CUDA_CHECK_THROW(cudaGetDevice(&device_));
        CUDA_CHECK_THROW(cudaStreamCreateWithFlags(&transfer_, cudaStreamNonBlocking));
        try {
            CUDA_CHECK_THROW(cudaEventCreateWithFlags(&ready_, cudaEventDisableTiming));
        } catch (...) {
            cudaStreamDestroy(transfer_);
            throw;
        }
    }

    Arithmetic arithmetic() const noexcept { return arithmetic_; }
    ~DecoderSession() {
        cudaEventDestroy(ready_);
        cudaStreamDestroy(transfer_);
    }

    void reset() {
        if (running_) throw std::logic_error("Active Q4 session");
        state_.reset();
        sequence_ = next_sequence();
    }
    size_t position() const { return state_.position(); }
    int capacity() const { return state_.capacity(); }
    kv::Traffic kv_stats() const {
        return state_.cache() ? state_.cache()->stats() : kv::Traffic{};
    }
    // K/V only. The indexer and recurrent state are independent of representation.
    kv::Budget kv_budget() const {
        if (auto* cache = state_.cache()) return cache->budget();
        return {size_t(capacity())*10*1024*sizeof(float),0,0};
    }
    size_t pinned_bytes() const { return staging_.capacity()+kv_budget().pinned; }

    // PLE reads use existing tiles. Decoder work stays causal and token-wise.
    // Each tile commits separately. The generation owner restores the prior
    // request prefix on a later failure. Only the final logits are returned.
    const float* run_prompt(std::span<const uint32_t> ids, NgramReader& reader,
                            const NgramHash& hash, float scale, ExclusiveExperts& experts,
                            const WeightLookup& weights, const Trace& trace = {},
                            std::stop_token stop = {}) {
        if (ids.empty() || ids.size() > size_t(capacity()) - position())
            throw std::out_of_range("Q4 prompt");
        for (auto id : ids)
            if (id >= decoder_detail::Step::V) throw std::out_of_range("Q4 token");
        const float* logits = nullptr;
        while (!ids.empty()) {
            const auto part = ids.first((std::min)(prompt_chunk_, ids.size()));
            logits = run(part,reader,hash,scale,experts,weights,trace,stop);
            ids = ids.subspan(part.size());
        }
        return logits;
    }

    // Returned logits are borrowed until next run/reset. Traces are provisional
    // and may abort a transaction by throwing, including between layers.
    const float* run(std::span<const uint32_t> ids, NgramReader& reader,
                     const NgramHash& hash, float scale, ExclusiveExperts& experts,
                     const WeightLookup& weights, const Trace& trace = {},
                     std::stop_token stop = {}, kv::Phase phase = kv::Phase::prefill) {
        if (phase != kv::Phase::prefill && !(phase == kv::Phase::decode && ids.size() == 1))
            throw std::invalid_argument("Q4 decode requires one token");
        if (running_ || experts.tile_active_) throw std::logic_error("Active Q4 session");
        struct Guard {
            bool& active;
            bool& tile_active;
            ~Guard() { active = tile_active = false; }
        } guard{running_,experts.tile_active_};
        running_ = experts.tile_active_ = true;
        if (!healthy_) throw std::logic_error("Rebuild Q4 session after drain failure");
        if (ids.empty() || ids.size() > tile || ids.size() > size_t(state_.capacity()) - position())
            throw std::out_of_range("Q4 tile");
        if (arithmetic_ == Arithmetic::numpy && experts.stream()) throw std::invalid_argument("Migration requires ordered Q4 arithmetic");
        if (arithmetic_ == Arithmetic::numpy && position() + ids.size() > 4) throw std::out_of_range("Q4 NumPy verification context");
        std::array<std::array<uint64_t,16>,tile> hashes;
        auto history = state_.previous();
        for (size_t i = 0; i < ids.size(); ++i) {
            hashes[i] = hash.rows(ids[i], history);
            history.append(ids.subspan(i, 1));
        }
        auto check = [&] {
            if (stop.stop_requested()) throw std::runtime_error("Cancelled Q4 tile");
        };
        check();
        auto producer = std::async(std::launch::async, [&] {
            CUDA_CHECK_THROW(cudaSetDevice(device_));
            auto* host = static_cast<uint8_t*>(staging_.base());
            reader.batch({hashes.data(), ids.size()}, {host, ids.size()*row}, stop);
            check();
            CUDA_CHECK_THROW(cudaMemcpyAsync(rows_.get(), host, ids.size()*row,
                                            cudaMemcpyHostToDevice, transfer_));
            CUDA_CHECK_THROW(cudaEventRecord(ready_, transfer_));
        });
        auto wait = [&] {
            if (producer.valid()) {
                producer.get();
                CUDA_CHECK_THROW(cudaStreamWaitEvent(nullptr, ready_, 0));
            }
            check();
        };
        const float* result = nullptr;
        try {
            state_.run(ids, [&](size_t i, int p) {
                check();
                experts.begin_token(sequence_);
                result = forward_one(int(ids[i]), p, state_, experts, weights, rows_.get() + i*row,
                                     scale, {scratch_.get(), scratch_.count()}, trace, wait, arithmetic_, stop);
                check();
            },phase);
        } catch (...) {
            if (producer.valid()) producer.wait();
            healthy_ = false;
            CUDA_CHECK_THROW(cudaStreamSynchronize(transfer_));
            experts.cancel();
            healthy_ = true;
            throw;
        }
        return result;
    }
};

} // namespace blackwell::qwen4
#endif

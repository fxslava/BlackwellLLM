#pragma once
#ifdef BLACKWELL_Q4_DRAFTS
#include "operation_cancelled.h"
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
    const bool batched_;
    const size_t scheduler_chunk_;
    DecoderState state_;
    const bool group_;
    size_t extent() const { return (std::max)(tile,prompt_chunk_); }
public:
    static constexpr size_t staging_bytes = tile * row;
    static constexpr size_t scratch_words = 2 * 1024 * 1024;
    static constexpr size_t workspace_bytes = staging_bytes + scratch_words*sizeof(float);
    static constexpr size_t staging_for(size_t width) {
        return (std::max)(tile,width)*row;
    }
    static constexpr size_t key_capacity = 128;
    static constexpr size_t lookup_bytes(size_t width) {
        return (std::max)(tile,width)*sizeof(std::array<uint64_t,16>) + key_capacity + 1;
    }
    static constexpr size_t scratch_for(size_t width) {
        return scratch_words + (width > 8 ? 40960*width : 0);
    }
    static constexpr size_t extra_scores(size_t width, size_t capacity) {
        return capacity>65536 ? (std::min)(width,tile)*(capacity/4-16384) : 0;
    }
    static constexpr size_t workspace_for(size_t width) {
        return staging_for(width) + scratch_for(width)*sizeof(float);
    }
private:
    // run() drains the PLE reader before reuse, including exceptions.
    std::vector<std::array<uint64_t,16>> hashes_ =
        std::vector<std::array<uint64_t,16>>(extent());
    std::string weight_key_;
    PinnedHostPool staging_{extent()*row};
    DeviceBuffer<uint8_t> rows_{extent()*row};
    DeviceBuffer<float> scratch_{scratch_for(batched_ ? prompt_chunk_ : 1) + extra_scores(prompt_chunk_,state_.capacity())};
    cudaStream_t transfer_ = nullptr;
    cudaEvent_t ready_ = nullptr;
    int device_ = 0;
    bool healthy_ = true, running_ = false;
    friend class Generation;
    std::unique_ptr<decoder_detail::NativeGraphs> prepare_graphs(
            unsigned mask, ExclusiveExperts& experts, const WeightLookup& weights, float scale, unsigned fusion = 0) {
        if (running_ || !healthy_ || arithmetic_!=Arithmetic::bf16 || !batched_ ||
            prompt_chunk_<=8 || !experts.mapped_status() || !experts.skip_merge_clear() ||
            state_.path()!=QsaPath::pointer || (fusion && (mask!=31 || fusion>8191 ||
                ((fusion & 512) && (fusion & 8)) || ((fusion & 1792) && (fusion & 64)) ||
                ((fusion & 7168) && !(fusion & 512)))) || mask>31 || ((mask&16) && !(mask&2)))
            throw std::logic_error("Unsupported graph session");
        auto graphs = std::make_unique<decoder_detail::NativeGraphs>(mask,
            reinterpret_cast<int*>(rows_.get()+row),state_.recurrent(0),
            (mask & 16) ? experts.route_mirror() : nullptr,fusion,&experts);
        const uint32_t dummy = 0;
        state_.bind_planes([&] {
            graphs->select(state_.recurrent(0));
            forward_tile({&dummy,1},0,state_,experts,weights,weight_key_,rows_.get(),scale,
                         {scratch_.get(),scratch_.count()},{},{},arithmetic_,{},group_,capacity()<=4096,graphs.get());
        });
        graphs->upload();
        return graphs;
    }

public:
    explicit DecoderSession(int capacity, Arithmetic arithmetic = Arithmetic::ordered,
                            KvMode mode = KvMode::legacy, size_t prompt_chunk = tile,
                            bool batched = false, QsaPath path = QsaPath::normal,
                            bool group = true, size_t scheduler_chunk = 0,
                            size_t kv_slots = 128, bool kv_async = false)
        : arithmetic_(arithmetic), prompt_chunk_(prompt_chunk), batched_(batched),
          scheduler_chunk_(scheduler_chunk ? scheduler_chunk : prompt_chunk),
          state_(validate(capacity,arithmetic,mode,prompt_chunk,batched,path),mode,path,kv_slots,kv_async),
          group_(group) {
        weight_key_.reserve(key_capacity);
        CUDA_CHECK_THROW(cudaGetDevice(&device_));
        CUDA_CHECK_THROW(cudaStreamCreateWithFlags(&transfer_, cudaStreamNonBlocking));
        try {
            CUDA_CHECK_THROW(cudaEventCreateWithFlags(&ready_, cudaEventDisableTiming));
        } catch (...) {
            cudaStreamDestroy(transfer_);
            throw;
        }
    }

    static int validate(int capacity, Arithmetic arithmetic, KvMode mode, size_t chunk, bool batched,
                        QsaPath path = QsaPath::normal) {
        if (batched && wide_prefill_path(path) && (mode==KvMode::gpu || mode==KvMode::ram) && arithmetic==Arithmetic::bf16 &&
            chunk>8 && chunk<=1024) return capacity;
        if (batched && (mode == KvMode::legacy || chunk < 2 || chunk > moe::ExpertCache::kBatch))
            throw std::invalid_argument("Batched Q4 requires paged BF16 arithmetic and chunk 2..8");
        if (!chunk || chunk > tile)
            throw std::invalid_argument("Q4 prompt chunk must be in [1,64]");
        if (mode != KvMode::legacy && arithmetic != Arithmetic::bf16)
            throw std::invalid_argument("Paged QSA requires BF16");
        if (arithmetic != Arithmetic::ordered && arithmetic != Arithmetic::numpy && arithmetic != Arithmetic::bf16)
            throw std::invalid_argument("Unsupported Q4 arithmetic");
        return capacity;
    }

    Arithmetic arithmetic() const noexcept { return arithmetic_; }
    ~DecoderSession() {
        cudaEventDestroy(ready_);
        cudaStreamDestroy(transfer_);
    }

    void reset() {
        if (running_ || !healthy_) throw std::logic_error("Unavailable Q4 session");
        state_.reset();
        sequence_ = next_sequence();
    }
    std::function<void(size_t,size_t)> on_boundary;
    void resize_kv(size_t slots) {
        if (running_ || !healthy_ || !state_.cache()) throw std::logic_error("Unavailable Q4 session");
        state_.cache()->resize(slots);
    }
    size_t position() const { return state_.position(); }
#ifdef BLACKWELL_QSA_RESEARCH
    void copy_ple_history(std::span<float> output) const {
        if (running_ || !healthy_) throw std::logic_error("Unavailable Q4 session");
        state_.copy_ple_history(output);
    }
#endif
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

    // PLE reads use existing tiles. Layer-major execution is an explicit opt-in.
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
            auto chunk = ids.first((std::min)(scheduler_chunk_, ids.size()));
            ids = ids.subspan(chunk.size());
            while (!chunk.empty()) {
                const auto part = chunk.first((std::min)(prompt_chunk_,chunk.size()));
                logits = run(part,reader,hash,scale,experts,weights,trace,stop);
                chunk = chunk.subspan(part.size());
            }
        }
        return logits;
    }

    // Returned logits are borrowed until next run/reset. Traces are provisional
    // and may abort a transaction by throwing, including between layers.
    const float* run(std::span<const uint32_t> ids, NgramReader& reader,
                     const NgramHash& hash, float scale, ExclusiveExperts& experts,
                     const WeightLookup& weights, const Trace& trace = {},
                     std::stop_token stop = {}, kv::Phase phase = kv::Phase::prefill,
                     decoder_detail::NativeGraphs* graphs = nullptr) {
        if (trace || phase != kv::Phase::decode) graphs = nullptr;
        if (phase != kv::Phase::prefill && !(phase == kv::Phase::decode && ids.size() == 1))
            throw std::invalid_argument("Q4 decode requires one token");
        if (running_ || experts.tile_active_) throw std::logic_error("Active Q4 session");
        if (on_boundary) on_boundary(position(),ids.size());
        struct Guard {
            bool& active;
            bool& tile_active;
            ~Guard() { active = tile_active = false; }
        } guard{running_,experts.tile_active_};
        running_ = experts.tile_active_ = true;
        if (!healthy_) throw std::logic_error("Rebuild Q4 session after drain failure");
        if (ids.empty() || ids.size() > extent() || ids.size() > size_t(state_.capacity()) - position())
            throw std::out_of_range("Q4 tile");
        if (arithmetic_ == Arithmetic::numpy && experts.stream()) throw std::invalid_argument("Migration requires ordered Q4 arithmetic");
        if (arithmetic_ == Arithmetic::numpy && position() + ids.size() > 4) throw std::out_of_range("Q4 NumPy verification context");
        const bool grouped = batched_ && ids.size() > 1;
        // A wide session keeps the original decode and small-batch kernels.
        // Operator research above 4096 requires the long-context ranker.
        const bool native_small = batched_ && prompt_chunk_>8 && ids.size()<=8 && capacity()<=4096;
        if (grouped && (ids.size() > prompt_chunk_ || experts.hybrid() || !experts.stream()))
            throw std::invalid_argument("Invalid batched prefill tile or expert mode");
        auto* hashes = hashes_.data();
        auto history = state_.previous();
        for (size_t i = 0; i < ids.size(); ++i) {
            hashes[i] = hash.rows(ids[i], history);
            history.append(ids.subspan(i, 1));
        }
        auto check = [&] {
            if (stop.stop_requested()) throw OperationCancelled("Cancelled Q4 tile");
        };
        check();
        // Decode uses one row of a multi-row staging allocation. Piggyback
        // position on the PLE transfer. Layer 1 waits on ready_ before the
        // first attention graph at layer 3, including on prefix replay.
        const bool descriptor = graphs && graphs->attention();
        const int start = static_cast<int>(position());
        if (graphs) graphs->select(state_.recurrent(0));
        auto producer = std::async(std::launch::async, [&] {
            QSA_RANGE("QSA.ple_reader");
            CUDA_CHECK_THROW(cudaSetDevice(device_));
            auto* host = static_cast<uint8_t*>(staging_.base());
            for (size_t i=0; i<ids.size(); i+=tile) {
                const auto n = (std::min)(tile,ids.size()-i);
                reader.batch({hashes+i,n}, {host+i*row,n*row}, stop);
            }
            check();
            if (descriptor) std::memcpy(host+row,&start,sizeof(start));
            CUDA_CHECK_THROW(cudaMemcpyAsync(rows_.get(), host, ids.size()*row+(descriptor ? sizeof(start) : 0),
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
            if (grouped) {
                state_.transaction(ids, [&](int p) {
                    check();
                    experts.begin_token(sequence_,ids.size());
                    result = forward_tile(ids,p,state_,experts,weights,weight_key_,rows_.get(),scale,
                                          {scratch_.get(),scratch_.count()},trace,wait,arithmetic_,stop,group_,native_small);
                    check();
                },phase);
            } else state_.run(ids, [&](size_t i, int p) {
                check();
                experts.begin_token(sequence_);
                try {
                    result = forward_tile(ids.subspan(i,1), p, state_, experts, weights, weight_key_, rows_.get() + i*row,
                                         scale, {scratch_.get(), scratch_.count()}, trace, wait, arithmetic_, stop, group_, native_small, graphs);
                    check();
                } catch (...) {
                    // A partial window can own KV pages on the private FIFO.
                    // Drain it before transaction() invokes cache.cancel().
                    if (graphs && graphs->continuous()) graphs->continuous()->drain();
                    throw;
                }
            },phase,[&] {
                if (graphs && graphs->continuous()) graphs->continuous()->validate(experts,stop);
            });
        } catch (...) {
            auto error = std::current_exception();
            if (producer.valid()) {
                try { producer.get(); }
                catch (const OperationCancelled&) {}
                catch (...) { error = std::current_exception(); }
            }
            healthy_ = false;
            // Cancellation can fall between a combined launch and the
            // deferred shared-branch wait in the next layer.
            if (graphs && graphs->dma()) graphs->dma()->drain();
            if (graphs && graphs->continuous()) graphs->continuous()->drain();
            const auto drained = cudaStreamSynchronize(transfer_);
            experts.cancel();
            CUDA_CHECK_THROW(drained);
            healthy_ = true;
            std::rethrow_exception(error);
        }
        return result;
    }
};

} // namespace blackwell::qwen4
#endif

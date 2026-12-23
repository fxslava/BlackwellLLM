#pragma once
#ifdef BLACKWELL_Q4_DRAFTS

#include "operation_cancelled.h"
#include "q4_session.h"
#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <numeric>
#include <random>
#include <span>
#include <vector>

namespace blackwell::qwen4 {

// One owner, one request at a time. The owner must use this object for all
// mutations of the borrowed session and expert bank until it is discarded.
class Generation {
public:
    static constexpr size_t limit = 1048576;
    static constexpr size_t history_bytes(size_t capacity) {
        return capacity * (sizeof(uint32_t) + sizeof(HybridMode) + sizeof(kv::Phase));
    }
    static constexpr size_t vocab = decoder_detail::Step::V;
    // A tile has already joined its producer, consumers and page transaction
    // when it returns. Observe that boundary without tracing individual logits.
    using Clock = std::chrono::steady_clock;
    struct Timing {
        bool detailed = false;
        Clock::time_point ready{}, selected{};
        moe::CacheStats prefilled{};
        double first_decode_ms = 0;
    };
    struct Result {
        std::vector<uint32_t> tokens;
        bool eos = false;
        bool stopped = false;
        uint32_t terminal = 0;
    };

    Generation(DecoderSession& session, NgramReader& reader, const NgramHash& hash,
               float scale, ExclusiveExperts& experts, WeightLookup weights, unsigned graph_mask = 0, unsigned fusion = 0)
        : session_(session), reader_(reader), hash_(hash), scale_(scale),
          experts_(experts), weights_(std::move(weights)), logits_(vocab),
          ids_(session.capacity()), modes_(session.capacity()), phases_(session.capacity()) {
        if (session_.position() || !weights_) throw std::invalid_argument("Q4 generation initialization");
        // Offline, one transcript per Generation. Do not retain logits during ordinary decode.
        if (const auto* path = std::getenv("BW161_TEACHER")) {
            teacher_.open(path, std::ios::binary);
            if (!teacher_) throw std::runtime_error("Missing Q4 teacher sequence");
            transcript_.open(std::string(path) + ".logits", std::ios::binary);
            if (!transcript_) throw std::runtime_error("Cannot record Q4 logits");
        }
        if (graph_mask || fusion) graphs_ = session_.prepare_graphs(graph_mask,experts_,weights_,scale_,fusion);
    }
    Generation(const Generation&) = delete;
    Generation& operator=(const Generation&) = delete;

    size_t position() const { return committed_; }

    void reset() {
        check_idle();
        healthy_ = false;
        experts_.cancel();
        session_.reset();
        experts_.reset_trace(false);
        committed_ = 0;
        resumable_ = false;
        last_ = nullptr;
        healthy_ = true;
    }

    static void admit(size_t capacity, size_t history, size_t prompt, size_t max_new) {
        const auto cap = (std::min)(capacity, limit);
        if (!prompt || !max_new) throw std::invalid_argument("Empty Q4 prompt or generation");
        if (history > cap || prompt > cap-history || max_new > cap-history-prompt)
            throw std::out_of_range("Q4 generation exceeds context");
    }

    static bool is_eos(uint32_t id) { return id == 248046 || id == 248044; }

    // prompt is an already formatted suffix, with no implicit BOS. Each
    // selected ID, even EOS or the stop sequence, advances the decoder.
    // Only visible tokens reach the callback. Streaming is provisional
    // until return; discard the request's output if a callback or run fails.
    Result generate(std::span<const uint32_t> prompt, size_t max_new,
                    const std::function<void(uint32_t)>& stream = {},
                    std::stop_token stop = {}, const Trace& trace = {},
                    HybridMode prefill = HybridMode::first, HybridMode decode = HybridMode::first,
                    std::span<const uint32_t> stop_sequence = {},
                    float temperature = 0.f, float top_p = 1.f, size_t top_k = 20, uint32_t seed = 0,
                    Timing* timing = nullptr, bool resume = false) {
        check_idle();
        if (resume) {
            if (!prompt.empty() || !stop_sequence.empty() || !resumable_ || !last_)
                throw std::invalid_argument("Q4 continuation needs an unfinished assistant reply");
            if (!max_new || max_new > size_t(session_.capacity())-committed_)
                throw std::out_of_range("Q4 continuation exceeds context");
        } else {
            admit(size_t(session_.capacity()), committed_, prompt.size(), max_new);
        }
        if (stop_sequence.size() > limit || !std::isfinite(temperature) || temperature < 0 ||
            !(top_p > 0 && top_p <= 1) || !top_k || top_k > vocab)
            throw std::invalid_argument("Invalid Q4 generation options");
        for (auto seq : {prompt, stop_sequence})
            for (auto id : seq) if (id >= vocab) throw std::out_of_range("Q4 token");
        auto check = [&] {
            if (stop.stop_requested()) throw OperationCancelled("Cancelled Q4 request");
        };
        check();
        Result result;
        result.tokens.reserve(max_new);
        auto rng = resume ? committed_rng_ : std::mt19937(seed);
        if (temperature > 0) ranks_.resize(vocab);
        experts_.set_mode(decode); // validate both policies before processing the prompt
        experts_.set_mode(prefill);

        struct Guard { bool& active; ~Guard() { active = false; } } guard{active_};
        active_ = true;
        size_t used = committed_, sent = 0;
        auto append = [&](uint32_t id, HybridMode mode, kv::Phase phase) {
            phases_[used] = phase;
            ids_[used] = id;
            modes_[used++] = mode;
        };
        for (auto id : prompt) append(id, prefill, kv::Phase::prefill);
        auto flush = [&](size_t count) {
            while (sent < count) {
                check();
                if (stream) stream(result.tokens[sent]);
                ++sent;
                check();
            }
        };
        try {
            if (graphs_ && graphs_->dma()) experts_.prepare_dma(*graphs_->dma(),max_new);
            const float* next = last_;
            if (!resume) {
                QSA_RANGE("wave3.prefill");
                next = session_.run_prompt(std::span(ids_).subspan(committed_,prompt.size()),
                    reader_,hash_,scale_,experts_,weights_,trace,stop);
            }
            if (timing) timing->ready = Clock::now();
            experts_.set_mode(decode);
            for (size_t step = 0; step < max_new; ++step) {
                check();
                uint32_t id;
                if (step == 0) {
                    QSA_RANGE("wave3.greedy");
                    id = select(next,temperature,top_p,top_k,rng);
                    if (timing && timing->detailed) {
                        timing->selected = Clock::now();
                        timing->prefilled = experts_.stats();
                    }
                } else id = select(next,temperature,top_p,top_k,rng);
                append(id,decode,kv::Phase::decode);
                if (is_eos(id)) {
                    result.eos = true;
                    result.terminal = id;
                } else {
                    result.tokens.push_back(id);
                    // Withhold only the suffix that could still become a stop.
                    auto pending = std::span(result.tokens).subspan(sent);
                    auto held = (std::min)(pending.size(),stop_sequence.size());
                    while (held && !std::equal(pending.end()-held,pending.end(),stop_sequence.begin()))
                        --held;
                    if (held && held == stop_sequence.size()) {
                        result.stopped = true;
                        result.tokens.resize(result.tokens.size()-held);
                    } else {
                        flush(result.tokens.size()-held);
                    }
                }
                check();
                const bool measure = step == 0 && timing && timing->detailed;
                const auto start = measure ? Clock::now() : Clock::time_point{};
                next = session_.run(std::span(ids_).subspan(used-1,1),
                    reader_,hash_,scale_,experts_,weights_,trace,stop,kv::Phase::decode,graphs_.get());
                if (measure)
                    timing->first_decode_ms = std::chrono::duration<double,std::milli>(Clock::now()-start).count();
                if (result.eos || result.stopped) break;
            }
            flush(result.tokens.size());
            check();
            committed_ = used;
            last_ = next;
            committed_rng_ = rng;
            resumable_ = !result.eos && stop_sequence.empty();
            return result;
        } catch (...) {
            restore();
            throw;
        }
    }

private:
    void check_idle() const {
        if (active_) throw std::logic_error("Active Q4 generation");
        if (!healthy_ || session_.position() != committed_)
            throw std::logic_error("Rebuild Q4 generation session");
    }

    // DecoderSession commits one tile. A later failure must roll back earlier
    // tiles too. Replay the bounded committed prefix without callbacks or
    // cancellation, preserving scheduling boundaries. Fail closed on error.
    void restore() {
        healthy_ = false;
        experts_.cancel();
        session_.reset();
        experts_.reset_trace(true);
        last_ = nullptr;
        for (size_t i = 0; i < committed_;) {
            size_t end = i+1;
            experts_.set_mode(modes_[i]);
            // Replaying a decode as prefill would change K/V and recurrent
            // state whenever a compressed page influenced that token.
            if (phases_[i] == kv::Phase::decode) {
                last_ = session_.run(std::span(ids_).subspan(i,1),reader_,hash_,scale_,experts_,weights_,
                             {},{},kv::Phase::decode,graphs_.get());
            } else {
                while (end < committed_ && phases_[end] == phases_[i] && modes_[end] == modes_[i]) ++end;
                last_ = session_.run_prompt(std::span(ids_).subspan(i,end-i),reader_,hash_,scale_,experts_,weights_);
            }
            i = end;
        }
        healthy_ = true;
    }

    // The existing CUDA argmax does not break ties by ID. sample_top_p
    // uses a process-wide RNG and has no top-k or deterministic retry.
    // Use one checked readback for finite validation and both selections.
    uint32_t select(const float* device, float temperature, float top_p,
                    size_t top_k, std::mt19937& rng) {
        if (!teacher_.is_open() && !temperature && graphs_ && graphs_->fused(32)) {
            static_assert(vocab == 248320);
            // forward_tile places x before the returned logits for every tile
            // size. x is dead after the transaction joins. Keep borrowed logits
            // intact and finish the packet readback before scratch is reused.
            auto* packet = session_.scratch_.get();
            CUDA_CHECK_THROW(launch_q4_checked_greedy(device,packet));
            uint32_t result[2];
            CUDA_CHECK_THROW(cudaMemcpy(result,packet,sizeof(result),cudaMemcpyDeviceToHost));
            if (result[1] || result[0] >= vocab) throw std::runtime_error("Nonfinite Q4 logits");
            return result[0];
        }
        CUDA_CHECK_THROW(cudaMemcpy(logits_.data(),device,vocab*sizeof(float),cudaMemcpyDeviceToHost));
        for (float value : logits_)
            if (!std::isfinite(value)) throw std::runtime_error("Nonfinite Q4 logits");
        if (teacher_.is_open()) {
            uint32_t id;
            if (!teacher_.read(reinterpret_cast<char*>(&id),sizeof(id)) || id >= vocab ||
                !transcript_.write(reinterpret_cast<const char*>(logits_.data()),vocab*sizeof(float)))
                throw std::runtime_error("Invalid Q4 teacher transcript");
            return id;
        }
        if (!temperature)
            return uint32_t(std::max_element(logits_.begin(),logits_.end())-logits_.begin());

        std::iota(ranks_.begin(),ranks_.end(),0u);
        std::partial_sort(ranks_.begin(), ranks_.begin()+top_k, ranks_.end(), [&](uint32_t a, uint32_t b) {
            return logits_[a] == logits_[b] ? a < b : logits_[a] > logits_[b];
        });
        const double peak = logits_[ranks_[0]];
        auto weight = [&](size_t i) { return std::exp((logits_[ranks_[i]]-peak)/temperature); };
        double sum = 0, mass = 0;
        for (size_t i = 0; i < top_k; ++i) sum += weight(i);
        size_t count = 0;
        while (count < top_k && mass < top_p*sum) mass += weight(count++);
        double draw = std::generate_canonical<double,53>(rng)*mass;
        for (size_t i = 0; i+1 < count; ++i)
            if ((draw -= weight(i)) < 0) return ranks_[i];
        return ranks_[count-1];
    }

    DecoderSession& session_;
    NgramReader& reader_;
    NgramHash hash_;
    float scale_;
    ExclusiveExperts& experts_;
    WeightLookup weights_;
    std::unique_ptr<decoder_detail::NativeGraphs> graphs_;
    std::vector<float> logits_;
    std::ifstream teacher_;
    std::ofstream transcript_;
    std::vector<uint32_t> ranks_;
    std::vector<uint32_t> ids_;
    std::vector<HybridMode> modes_;
    std::vector<kv::Phase> phases_;
    // Borrowed from the last successful run until the next run or reset.
    // Rollback rebuilds this pointer while replaying the committed prefix.
    const float* last_ = nullptr;
    std::mt19937 committed_rng_;
    bool resumable_ = false;
    size_t committed_ = 0;
    bool healthy_ = true, active_ = false;
};

} // namespace blackwell::qwen4
#endif

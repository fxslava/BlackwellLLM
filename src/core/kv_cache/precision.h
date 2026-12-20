#pragma once
#include <algorithm>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <type_traits>

namespace blackwell::kv {

enum class Step { Prefill, FinalPrefill, Decode };
enum class Residency { Ram, Vram };
enum class Precision { OriginalFP32, Compressed, Reconstructed };

struct Read {
    int sequence, layer;
    Step step;
    int first_query, query_count;
    int history_end;  // exclusive. Row i sees [0, first_query+i+1) before selection
    Precision precision;
    Residency backing; // RAM pages may be staged in VRAM for this operation
    int block = -1;    // -1 for a uniform full-history launch
    uint64_t version = 0;
};

struct ReadAudit {
    std::function<void(const Read&)> observer;
    uint64_t prefill_reads = 0, decode_reads = 0, violations = 0;

    void record(const Read& r) {
        const bool prefill = r.step != Step::Decode;
        if ((prefill && r.precision != Precision::OriginalFP32) ||
            r.first_query < 0 || r.query_count <= 0 ||
            r.history_end != int64_t(r.first_query) + r.query_count) {
            ++violations;
            throw std::logic_error("KV precision violation: incomplete or lossy prefill history");
        }
        ++(prefill ? prefill_reads : decode_reads);
        if (observer) observer(r);
    }

    // Only the original store can use the current dense launchers. Future
    // mixed readers resolve verified representations per page before launch.
    template<class T>
    void original(const T*, int seq, int layer, Step step, int first, int count,
                  int end, Residency backing) {
        static_assert(std::is_same_v<T, float>, "KV store must retain the projected FP32 values");
        record({seq, layer, step, first, count, end, Precision::OriginalFP32, backing});
    }
};

// Owned by the decoder thread. Reservation is not publication. A failed
// layer sweep leaves at most the untouched prefix reusable, never its tail.
// Publication orders work on the compute stream, not a host/device barrier.
class DecoderState {
public:
    explicit DecoderState(int original = 0) : exact_end_(original), published_(original) {}
    int exact_end() const { return exact_end_; }
    int published() const { return published_; }
    Step step() const { return step_; }

    void validate(int start, Step next, bool recurrent = false) const {
        if (start < 0 || start > exact_end_)
            throw std::runtime_error("original KV unavailable: restore exact history or replay from zero");
        if (recurrent && start && (start != exact_end_ || pending_))
            throw std::runtime_error("recurrent state requires an exact snapshot or replay from zero");
        if (next == Step::Decode && start > published_)
            throw std::runtime_error("cannot decode an unpublished prefill");
    }

    void begin(int start, int count, Step next, bool recurrent = false) {
        validate(start, next, recurrent);
        if (count <= 0 || count > INT32_MAX - start)
            throw std::invalid_argument("invalid KV query range");
        exact_end_ = start;
        published_ = std::min(published_, start);
        pending_ = start + count;
        step_ = next;
    }

    void complete() {
        if (!pending_) throw std::logic_error("no KV write pending");
        exact_end_ = pending_;
        pending_ = 0;
        if (step_ != Step::Prefill) published_ = exact_end_;
    }

    void truncate(int keep) {
        exact_end_ = std::clamp(keep, 0, exact_end_);
        published_ = std::min(published_, exact_end_);
        pending_ = 0;
    }

private:
    int exact_end_, published_;
    int pending_ = 0;
    Step step_ = Step::Decode;
};

} // namespace blackwell::kv

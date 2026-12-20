#pragma once
#include "precision.h"
#include <atomic>
#include <memory>
#include <optional>
#include <vector>

namespace blackwell::kv {

// Identity is local to a decoder. Physical addresses and codec identifiers
// belong to representations, never to the block table key.
struct PageKey {
    int sequence, layer, block;
    uint64_t version;
    bool operator==(const PageKey& b) const {
        return sequence == b.sequence && layer == b.layer && block == b.block &&
               version == b.version;
    }
};

struct Representation {
    Precision precision;
    Residency backing;
    std::shared_ptr<const void> owner;
    const void* keys;
    const void* values;
    size_t bytes;
    uint64_t format = 0; // zero reserved for original. Includes codec parameters.
    std::function<bool()> ready; // optional producer fence, polled only at admission
};

struct Page {
    const PageKey key;
    std::optional<Representation> original;

    Page(PageKey id, Representation source) : key(id), original(std::move(source)) {}
    const std::optional<Representation>& alternative() const { return verified_decode; }

private:
    friend class DeferredPages;
    std::optional<Representation> verified_decode;
};

// Invoke once per indexer-selected block in the original order. A precision
// window may request the original even in decode. Readers own their chosen
// representation independently of subsequent eviction or publication.
inline Representation acquire(const Page& page, bool prefer_compressed,
                              Read query, ReadAudit& audit) {
    if (query.sequence != page.key.sequence || query.layer != page.key.layer)
        throw std::logic_error("KV page belongs to a different sequence or layer");
    const bool use_alternative = query.step == Step::Decode && prefer_compressed && page.alternative();
    const auto& choice = use_alternative ? page.alternative() : page.original;
    if (!choice || !choice->owner || !choice->keys || !choice->values)
        throw std::runtime_error("original KV unavailable: restore or replay before continuation");
    if (query.step == Step::Decode && !use_alternative && choice->precision != Precision::OriginalFP32)
        throw std::logic_error("unverified KV cannot serve as original decode fallback");
    query.block = page.key.block;
    query.version = page.key.version;
    query.precision = choice->precision;
    query.backing = choice->backing;
    audit.record(query);
    return *choice;
}

// A sparse model supplies its own ordered block IDs. Never sort or deduplicate,
// rescore, replace a missing block, or restrict selection to a resident suffix.
inline std::vector<Representation> acquire_selected(const std::vector<Page>& pages,
        const std::vector<int>& selected, int page_size, Read query, ReadAudit& audit) {
    // A sparse selection is not evidence that omitted history may be lost.
    // The supplied table spans the required prefix, including unselected pages.
    if (page_size <= 0 || query.first_query < 0)
        throw std::invalid_argument("invalid sparse KV geometry");
    if (query.step != Step::Decode) {
        const int required = query.first_query == 0 ? 0 : (query.first_query - 1) / page_size + 1;
        if (pages.size() < static_cast<size_t>(required))
            throw std::runtime_error("sparse KV prefix is truncated");
        for (int i = 0; i < required; ++i) {
            const Page& page = pages[i];
            if (page.key.block != i || page.key.sequence != query.sequence || page.key.layer != query.layer ||
                !page.original || !page.original->owner || !page.original->keys || !page.original->values ||
                page.original->precision != Precision::OriginalFP32)
                throw std::runtime_error("sparse prefill requires the complete original prefix");
        }
    }
    std::vector<Representation> result;
    result.reserve(selected.size());
    for (int block : selected) {
        const auto& page = pages.at(block);
        if (page.key.block != block) throw std::logic_error("KV block table mismatch");
        result.push_back(acquire(page, true, query, audit));
    }
    return result;
}

// Admission and completion protocol only. No worker, CUDA launches or codec.
// Decoder thread owns the jobs and page pins. An eventual worker borrows a
// const Job until its completion fence signals, polling cancelled. Cancellation
// never releases a running worker's input or scratch reservation early.
class DeferredPages {
public:
    struct Job {
        PageKey key;
        Representation source;
        size_t reserved;
        std::atomic<bool> cancelled{false};
        Job(const Page& p, size_t bytes)
            : key(p.key), source(*p.original), reserved(bytes) {}
    };

    explicit DeferredPages(size_t byte_limit) : limit_(byte_limit) {}
    size_t reserved() const { return reserved_; }

    const Job* try_schedule(const Page& page, size_t output_and_scratch, bool bandwidth_available) {
        if (!bandwidth_available || !page.original || page.verified_decode ||
            page.original->precision != Precision::OriginalFP32 || !page.original->owner ||
            !page.original->keys || !page.original->values ||
            !output_and_scratch || output_and_scratch > limit_ - reserved_ ||
            (page.original->ready && !page.original->ready()))
            return nullptr;
        for (const auto& job : jobs_)
            if (job->key == page.key) return nullptr;
        jobs_.push_back(std::make_unique<Job>(page, output_and_scratch));
        reserved_ += output_and_scratch;
        return jobs_.back().get();
    }

    void cancel_all() {
        for (const auto& job : jobs_) job->cancelled.store(true);
    }

    // Only after worker retirement. A future codec verifier supplies the
    // checked output and transfers it into the persistent decode budget.
    bool retire(const Job* ticket, Page& current, std::optional<Representation> verified = {}) {
        auto it = std::find_if(jobs_.begin(), jobs_.end(),
                               [ticket](const auto& j) { return j.get() == ticket; });
        if (it == jobs_.end()) throw std::logic_error("unknown KV compression job");
        const auto& src = ticket->source;
        const bool publish = !ticket->cancelled.load() && ticket->key == current.key &&
            verified && verified->precision == Precision::Compressed && verified->format &&
            verified->owner && verified->owner != src.owner && verified->keys && verified->values &&
            verified->keys != src.keys && verified->keys != src.values &&
            verified->values != src.keys && verified->values != src.values &&
            verified->bytes && verified->bytes <= ticket->reserved;
        if (publish) current.verified_decode = std::move(verified);
        reserved_ -= ticket->reserved;
        jobs_.erase(it);
        return publish;
    }

private:
    size_t limit_, reserved_ = 0;
    std::vector<std::unique_ptr<Job>> jobs_;
};

} // namespace blackwell::kv

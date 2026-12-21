#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace blackwell::moe {

// One cache owner. The scheduler filters leased and migrating slots first.
// Demand history belongs to a physical record, so it survives an eviction.
class ExpertPolicy {
    struct Use {
        uint64_t generation = 0, frequency = 0, recency = 0;
    };
    std::vector<Use> uses_;
    unsigned protection_;
    bool frequency_;
    std::vector<uint64_t> priorities_; // optional decode-only hit bonus
    uint64_t sequence_ = 0, generation_ = 0, clock_ = 0;

    // Older, previous, current. A protected record remains eligible when
    // all unprotected candidates have hard leases or are absent.
    unsigned bucket(const Use& use) const noexcept {
        const auto age = generation_ - use.generation;
        if (!use.frequency || age >= protection_) return 0;
        return protection_ - static_cast<unsigned>(age);
    }

    auto rank(size_t record) const {
        const auto& use = uses_.at(record);
        return std::tuple{bucket(use), frequency_ ? use.frequency : uint64_t{0}, use.recency, record};
    }

public:
    explicit ExpertPolicy(size_t records, unsigned protection = 0, bool frequency = true)
        : protection_(protection), frequency_(protection != 0 && frequency) {
        if (protection > 2) throw std::invalid_argument("MoE: invalid protection depth");
        uses_.resize(records);
    }

    // Generation IDs are never reused, including after cancellation or reset.
    uint64_t begin_token(uint64_t sequence, size_t rows = 1) {
        if (!rows) throw std::invalid_argument("MoE: empty generation");
        if (rows > UINT64_MAX - generation_) throw std::overflow_error("MoE: generation exhausted");
        if (sequence_ != sequence) {
            reset();
            sequence_ = sequence;
        }
        generation_ += rows;
        return generation_;
    }

    // Count successful demands (hits and misses), never speculative loads.
    void touch(size_t record, unsigned age = 0, unsigned demands = 1) {
        if (!demands || age >= generation_) throw std::invalid_argument("MoE: invalid demand");
        auto& use = uses_.at(record);
        if (demands > UINT64_MAX - clock_) throw std::overflow_error("MoE: access clock exhausted");
        use.generation = generation_ - age;
        use.frequency += demands;
        clock_ += demands;
        use.recency = clock_;
        if (!priorities_.empty()) priorities_[record] = clock_;
    }

    void enable_hit_bonus() { priorities_.resize(uses_.size()); }

    void touch_decode(size_t record, bool hit) {
        touch(record);
        if (!priorities_.empty()) {
            // Four full 40-layer Top-8 passes. Recency breaks ties.
            constexpr uint64_t bonus = 4*40*8;
            priorities_[record] = hit && clock_ <= UINT64_MAX-bonus ? clock_+bonus : clock_;
        }
    }

    bool prefer_decode_victim(size_t candidate, size_t current) const {
        if (!priorities_.empty() && priorities_.at(candidate)!=priorities_.at(current))
            return priorities_[candidate]<priorities_[current];
        return prefer_victim(candidate,current);
    }

    bool protected_now(size_t record) const { return bucket(uses_.at(record)) != 0; }

    bool prefer_victim(size_t candidate, size_t current) const {
        return rank(candidate) < rank(current);
    }

    void reset() noexcept {
        for (auto& use : uses_) use = {};
        for (auto& priority : priorities_) priority = 0;
        clock_ = 0;
    }
};

} // namespace blackwell::moe

#pragma once
#ifdef BLACKWELL_Q4_DRAFTS

#include "operation_cancelled.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <stop_token>
#include <vector>

namespace blackwell::qwen4 {

// One physical interval. The caller supplies parts in numeric order.
struct NgramPart {
    std::filesystem::path path;
    uint64_t offset, bytes, row_bytes;
};

enum class NgramMode { Ssd, Ram, Hybrid };
struct NgramStats {
    uint64_t source_bytes{}, hits{}, misses{}, evictions{}, duplicates{}, resident_bytes{};
    uint64_t slot_capacity{};
};

// One read-only handle. Serialize worker access, including reconfiguration.
// The owner drains pending jobs before destruction. RAM is an immutable
// snapshot; file-backed modes recheck the complete interval on every tile.
class NgramReader {
    static constexpr size_t width = 128;
    struct Slot {
        uint64_t tag = UINT64_MAX;
        std::array<uint8_t,width> bytes;
    };
    struct Request { uint64_t row; size_t index; };
    struct Workspace {
        std::array<Request,64*16> order;
        std::array<uint8_t,64*16*width> tile;
    };
public:
    static constexpr size_t workspace_bytes = sizeof(Workspace);

    // Payload budget excludes the one fixed batch workspace. Hybrid slots
    // include their tags and only whole slots can be used.
    static uint64_t resident_bytes(NgramMode mode, uint64_t table_bytes, uint64_t budget_bytes) {
        if (!table_bytes || table_bytes % width) throw std::invalid_argument("Invalid n-gram table");
        if (mode == NgramMode::Ssd) return 0;
        if (mode == NgramMode::Ram && budget_bytes >= table_bytes) return table_bytes;
        if (mode == NgramMode::Hybrid && budget_bytes >= sizeof(Slot))
            return (std::min)(table_bytes / width, budget_bytes / sizeof(Slot)) * sizeof(Slot);
        throw std::invalid_argument("Invalid n-gram residency or insufficient budget");
    }

    // The exported parts are contiguous in numeric order. Flatten only after
    // checking this layout, including during checkpoint admission.
    static NgramPart layout(std::span<const NgramPart> parts) {
        if (parts.empty() || parts.size() > 128 || parts.front().row_bytes != width)
            throw std::invalid_argument("Invalid n-gram parts");
        auto table = checked(parts, 0, 0);
        if (table.offset > INT64_MAX || table.bytes > (uint64_t(INT64_MAX) - table.offset) / parts.size())
            throw std::invalid_argument("Oversized n-gram table");
        for (size_t i = 0; i < parts.size(); ++i) {
            const auto& p = parts[i];
            if (p.path != table.path || p.offset != table.offset + i*table.bytes ||
                p.bytes != table.bytes || p.row_bytes != width)
                throw std::invalid_argument("Noncontiguous n-gram table");
        }
        table.bytes *= parts.size();
        return table;
    }

    // Retire the previous backing first, so reload never doubles RAM use.
    void configure(std::span<const NgramPart> parts, NgramMode mode, uint64_t budget_bytes,
                   std::stop_token stop = {}) {
        std::lock_guard lock(mutex_);
        cancel_if_requested(stop);
        auto table = layout(parts);
        const auto bytes = resident_bytes(mode,table.bytes,budget_bytes);
        validate_file(table);
        if (!workspace_) workspace_ = std::make_unique_for_overwrite<Workspace>();
        table_ = {};
        ram_.reset();
        slots_.reset();
        stats_ = {};
        if (mode == NgramMode::Ram) {
            auto data = std::make_unique_for_overwrite<uint8_t[]>(table.bytes);
            for (uint64_t i = 0; i < table.bytes;) {
                cancel_if_requested(stop);
                const auto n = (std::min)(table.bytes - i, uint64_t{4} << 20);
                read_range(table.offset + i, data.get() + i, n);
                i += n;
            }
            cancel_if_requested(stop);
            ram_ = std::move(data);
            stats_.source_bytes = table.bytes;
            stats_.slot_capacity = table.bytes / width;
        } else if (mode == NgramMode::Hybrid) {
            const auto count = bytes / sizeof(Slot);
            slots_ = std::make_unique_for_overwrite<Slot[]>(count);
            stats_.slot_capacity = count;
        }
        stats_.resident_bytes = bytes;
        table_ = std::move(table);
    }

    NgramStats stats() const {
        std::lock_guard lock(mutex_);
        return stats_;
    }

    // Compute hashes from a copy of the sequence history. A worker may
    // prepare this tile during layer 0. Only publish after every row succeeds.
    void batch(std::span<const std::array<uint64_t,16>> hashes,
               std::span<uint8_t> dst, std::stop_token stop = {}) {
        std::lock_guard lock(mutex_);
        cancel_if_requested(stop);
        if (!table_.bytes || hashes.empty() || hashes.size() > 64 || dst.size() != hashes.size()*16*width)
            throw std::invalid_argument("Invalid n-gram tile");
        std::span<Request> order(workspace_->order.data(),hashes.size()*16);
        size_t next = 0;
        for (const auto& heads : hashes) {
            for (auto row : heads) {
                if (row >= table_.bytes / width) throw std::out_of_range("Unknown n-gram row");
                order[next] = {row, next};
                ++next;
            }
        }
        std::sort(order.begin(), order.end(), [](auto a, auto b) { return a.row < b.row; });
        if (!ram_) validate_file(table_);
        auto* tile = workspace_->tile.data();
        for (size_t i = 0; i < order.size(); ) {
            cancel_if_requested(stop);
            const auto [row, index] = order[i++];
            auto* out = tile + index * width;
            fetch(row, out);
            while (i < order.size() && order[i].row == row) {
                std::copy_n(out, width, tile + order[i++].index * width);
                ++stats_.duplicates;
            }
        }
        cancel_if_requested(stop);
        std::copy_n(tile, dst.size(), dst.data());
    }

    std::vector<uint8_t> read(std::span<const NgramPart> parts, size_t part, uint64_t row) {
        std::lock_guard lock(mutex_);
        const auto& p = checked(parts, part, row);
        std::vector<uint8_t> result(static_cast<size_t>(p.row_bytes));
        read_into(p, row, result.data());
        return result;
    }

    // One head-major token. Keep a complete pending row private until all
    // file reads succeed. Across a tile the caller owns the staging buffer.
    void gather(std::span<const NgramPart> parts, const std::array<uint64_t,16>& rows,
                std::span<uint8_t> dst) {
        std::lock_guard lock(mutex_);
        std::array<uint8_t,16 * width> pending;
        if (parts.empty() || dst.size() != pending.size())
            throw std::invalid_argument("Invalid n-gram gather geometry");
        const auto& first = checked(parts, 0, 0);
        if (first.row_bytes != width)
            throw std::invalid_argument("Invalid n-gram head width");
        const uint64_t per_part = first.bytes / width;
        for (size_t j = 0; j < rows.size(); ++j) {
            const uint64_t row = rows[j] % per_part;
            const auto& part = checked(parts, rows[j] / per_part, row);
            if (part.bytes != first.bytes || part.row_bytes != width)
                throw std::invalid_argument("Nonuniform n-gram parts");
            read_into(part, row, pending.data() + j * width);
        }
        std::copy(pending.begin(), pending.end(), dst.begin());
    }

private:
    static void cancel_if_requested(std::stop_token stop) {
        if (stop.stop_requested()) throw OperationCancelled("Cancelled n-gram read");
    }

    void fetch(uint64_t row, uint8_t* out) {
        if (ram_) {
            std::copy_n(ram_.get() + row*width, width, out);
            ++stats_.hits;
            return;
        }
        Slot* slot = slots_ ? &slots_[row % stats_.slot_capacity] : nullptr;
        if (slot && slot->tag == row) {
            std::copy_n(slot->bytes.data(), width, out);
            ++stats_.hits;
            return;
        }
        read_range(table_.offset + row*width, out, width);
        ++stats_.misses;
        stats_.source_bytes += width;
        if (slot) {
            if (slot->tag != UINT64_MAX) ++stats_.evictions;
            std::copy_n(out, width, slot->bytes.data());
            slot->tag = row;
        }
    }

    static const NgramPart& checked(std::span<const NgramPart> parts, size_t part, uint64_t row) {
        if (part >= parts.size()) throw std::out_of_range("Unknown n-gram part");
        const auto& p = parts[part];
        constexpr uint64_t max_row_bytes = 1u << 20;
        if (!p.row_bytes || p.row_bytes > max_row_bytes || !p.bytes || p.bytes % p.row_bytes)
            throw std::invalid_argument("Invalid n-gram part geometry");
        if (row >= p.bytes / p.row_bytes) throw std::out_of_range("Unknown n-gram row");

        return p;
    }

    void read_into(const NgramPart& p, uint64_t row, uint8_t* result) {
        validate_file(p);
        read_range(p.offset + row * p.row_bytes, result, p.row_bytes);
    }

    void validate_file(const NgramPart& p) {
        if (!file_.is_open() || path_ != p.path) {
            if (file_.is_open()) file_.close();
            path_ = p.path;
            file_.open(path_, std::ios::binary);
            if (!file_) throw std::runtime_error("Missing n-gram part");
        }
        file_.clear();
        const std::streamoff end = file_.seekg(0, std::ios::end).tellg();
        if (end < 0 || p.offset > uint64_t(end) || p.bytes > uint64_t(end) - p.offset)
            throw std::runtime_error("Truncated n-gram part");
    }

    void read_range(uint64_t offset, uint8_t* result, uint64_t bytes) {
        if (!file_.seekg(static_cast<std::streamoff>(offset)).read(
                reinterpret_cast<char*>(result), static_cast<std::streamsize>(bytes)))
            throw std::runtime_error("Short n-gram row read");
    }

    mutable std::mutex mutex_;
    NgramPart table_{};
    std::unique_ptr<uint8_t[]> ram_;
    std::unique_ptr<Slot[]> slots_;
    std::unique_ptr<Workspace> workspace_;
    NgramStats stats_;
    std::filesystem::path path_;
    std::ifstream file_;
};

// One instance per sequence. Keep only the two predecessors for order 3.
// A rewind rebuilds the window from the caller's retained token prefix.
class NgramHistory {
public:
    void append(std::span<const uint32_t> ids) noexcept {
        for (auto id : ids) {
            if (count_ == 2) {
                tokens_[0] = tokens_[1];
                tokens_[1] = id;
            } else {
                tokens_[count_++] = id;
            }
        }
    }
    void reset() noexcept { count_ = 0; }
    void rewind(std::span<const uint32_t> prefix) noexcept {
        reset();
        append(prefix.size() > 2 ? prefix.last(2) : prefix);
    }
    std::span<const uint32_t> previous() const noexcept { return {tokens_.data(), count_}; }
private:
    std::array<uint32_t, 2> tokens_{};
    size_t count_ = 0;
};

// Derived from the three checkpoint I64 tables. Append the current token
// only after a successful gather. EOS pads older positions on the next call.
struct NgramHash {
    std::array<int64_t,3> multipliers;
    std::array<int64_t,16> sizes, offsets;

    std::array<uint64_t,16> rows(uint32_t token, const NgramHistory& previous) const {
        constexpr uint32_t eos = 248044, vocab = 248320;
        constexpr int64_t capacity = 128 * 1250028;
        const auto history = previous.previous();
        const uint32_t last = history.empty() ? eos : history.back();
        const uint32_t first = history.size() < 2 || last == eos ? eos : history.front();
        const uint32_t ids[] = {token, last, first};
        int64_t products[3];
        for (size_t i = 0; i < 3; ++i) {
            if (ids[i] >= vocab || multipliers[i] <= 0 || multipliers[i] > INT64_MAX / (vocab - 1))
                throw std::invalid_argument("Invalid n-gram token or multiplier");
            products[i] = ids[i] * multipliers[i];
        }
        std::array<uint64_t,16> result;
        int64_t end = 0;
        int64_t hash = products[0] ^ products[1];
        for (size_t j = 0; j < result.size(); ++j) {
            if (offsets[j] != end || sizes[j] <= 0 || sizes[j] > capacity - end)
                throw std::invalid_argument("Invalid n-gram head interval");
            if (j == 8) hash ^= products[2];
            result[j] = end + hash % sizes[j];
            end += sizes[j];
        }
        return result;
    }
};

} // namespace blackwell::qwen4
#endif

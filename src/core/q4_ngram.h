#pragma once
#ifdef BLACKWELL_Q4_DRAFTS

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <span>
#include <stdexcept>
#include <vector>

namespace blackwell::qwen4 {

// One physical interval. The caller supplies parts in numeric order.
struct NgramPart {
    std::filesystem::path path;
    uint64_t offset, bytes, row_bytes;
};

// One caller, one open file. Parts may change files between reads.
// Recheck the full interval even on a hit so truncation is never hidden.
class NgramReader {
public:
    std::vector<uint8_t> read(std::span<const NgramPart> parts, size_t part, uint64_t row) {
        const auto& p = checked(parts, part, row);
        std::vector<uint8_t> result(static_cast<size_t>(p.row_bytes));
        read_into(p, row, result.data());
        return result;
    }

    // One head-major token. Keep a complete pending row private until all
    // file reads succeed. Across a tile the caller owns the staging buffer.
    void gather(std::span<const NgramPart> parts, const std::array<uint64_t,16>& rows,
                std::span<uint8_t> dst) {
        constexpr size_t width = 128;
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
        const auto pos = static_cast<std::streamoff>(p.offset + row * p.row_bytes);
        if (!file_.seekg(pos).read(reinterpret_cast<char*>(result),
                                   static_cast<std::streamsize>(p.row_bytes)))
            throw std::runtime_error("Short n-gram row read");
    }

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

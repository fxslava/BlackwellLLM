#pragma once
#ifdef BLACKWELL_Q4_DRAFTS

#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <span>
#include <stdexcept>
#include <vector>

namespace blackwell::qwen4 {

// A part is a byte interval, not necessarily a separate file. Export hash,
// FP8 layout and scale semantics remain gated on independent verification.
struct NgramPart {
    std::filesystem::path path;
    uint64_t offset, bytes, row_bytes;
};

// One caller, one open file. Parts may change files between reads.
// Recheck the full interval even on a hit so truncation is never hidden.
class NgramReader {
public:
    std::vector<uint8_t> read(std::span<const NgramPart> parts, size_t part, uint64_t row) {
        if (part >= parts.size()) throw std::out_of_range("Unknown n-gram part");
        const auto& p = parts[part];
        constexpr uint64_t max_row_bytes = 1u << 20;
        if (!p.row_bytes || p.row_bytes > max_row_bytes || !p.bytes || p.bytes % p.row_bytes)
            throw std::invalid_argument("Invalid n-gram part geometry");
        if (row >= p.bytes / p.row_bytes) throw std::out_of_range("Unknown n-gram row");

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
        std::vector<uint8_t> result(static_cast<size_t>(p.row_bytes));
        if (!file_.seekg(pos).read(reinterpret_cast<char*>(result.data()),
                                   static_cast<std::streamsize>(p.row_bytes)))
            throw std::runtime_error("Short n-gram row read");
        return result;
    }

private:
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

} // namespace blackwell::qwen4
#endif

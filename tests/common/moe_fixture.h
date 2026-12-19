#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef BLACKWELL_Q4_DRAFTS
#include "q4_record.h"
#include <algorithm>
#include <cstring>
#endif

namespace test_utils {

#ifdef BLACKWELL_Q4_DRAFTS
// Only the first weight of each row is nonzero. An input of 6 in column
// zero produces gate = -1.5, up = 6 or 2.625 (saturating input quantizer).
inline void fill_cpu_expert(std::span<uint8_t> dst, bool shared_input_scale) {
    using Record = blackwell::qwen4::Nvfp4Record;
    if (dst.size() != Record::raw) throw std::invalid_argument("Wrong synthetic record size");
    std::fill(dst.begin(), dst.end(), 0);
    for (size_t i = 0; i < 2048; ++i)
        dst[Record::weight_offset(0) + i * 256] = i % 2 ? 0x0b : 0x03;
    for (size_t i = 0; i < 512; ++i) {
        dst[Record::weight_offset(1) + i * 1024] = 0x0a;
        dst[Record::weight_offset(2) + i * 1024] = 0x02;
    }
    constexpr uint8_t local[] = {0x40, 0x40, 0x30};  // 2, 2, 0.5
    for (size_t i = 0; i < 3; ++i)
        std::fill_n(dst.data() + Record::block_offset(i), Record::scales / 3, local[i]);
    const float scalars[] = {1, 1, 1, .125f, shared_input_scale ? 1.f : 1.f/1024, 2};
    std::memcpy(dst.data() + Record::pair_offset(0), scalars, sizeof(scalars));
}
#endif

// Small local safetensors fixture for synthetic MoE tests. Preserve caller
// shapes and payloads independently so tests can express malformed headers.
class MoeFixtureFile {
public:
    const std::filesystem::path path = std::filesystem::temp_directory_path() /
        ("blackwell_moe_fixture_" + std::to_string(std::random_device{}()) + ".safetensors");

    MoeFixtureFile() = default;
    MoeFixtureFile(const MoeFixtureFile&) = delete;
    MoeFixtureFile& operator=(const MoeFixtureFile&) = delete;
    ~MoeFixtureFile() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }

    void add(const std::string& key, const std::vector<size_t>& shape,
             const std::vector<uint16_t>& data, const std::string& dtype = "BF16") {
        if (key.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.")
            != std::string::npos)
            throw std::invalid_argument("Invalid fixture key");
        if (entries_.tellp() != std::streampos(0)) entries_ << ',';
        entries_ << '"' << key << R"(":{"dtype":")" << dtype << R"(","shape":[)";
        for (size_t i = 0; i < shape.size(); ++i)
            entries_ << (i ? "," : "") << shape[i];
        const size_t start = payload_.size() * sizeof(uint16_t);
        payload_.insert(payload_.end(), data.begin(), data.end());
        entries_ << R"(],"data_offsets":[)" << start << ','
                 << payload_.size() * sizeof(uint16_t) << "]}";
    }

    void write() const {
        std::string header = "{" + entries_.str() + "}";
        header.resize((header.size() + 7) & ~size_t{7}, ' ');
        const uint64_t size = header.size();
        std::ofstream out(path, std::ios::binary);
        out.exceptions(std::ios::badbit | std::ios::failbit);
        out.write(reinterpret_cast<const char*>(&size), sizeof(size));
        out.write(header.data(), static_cast<std::streamsize>(size));
        out.write(reinterpret_cast<const char*>(payload_.data()),
                  static_cast<std::streamsize>(payload_.size() * sizeof(uint16_t)));
        out.close();
    }

private:
    std::ostringstream entries_;
    std::vector<uint16_t> payload_;
};

} // namespace test_utils

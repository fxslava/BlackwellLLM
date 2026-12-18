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

namespace test_utils {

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

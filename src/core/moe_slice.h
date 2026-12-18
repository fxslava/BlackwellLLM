#pragma once

#include "blackwell/config.h"
#include "moe_storage.h"
#include "safetensors.h"

namespace blackwell::moe {

// Internal test-only prefix. Construction checks the entire expected tensor
// contract before any engine buffer is allocated. No generation head exists.
struct DecoderSlice {
    static constexpr size_t context = 128;
    static constexpr size_t tile = 64;

    DecoderSlice(const std::string& index, size_t depth,
                 size_t requested_slots = ExpertCache::kDefaultSlots);
    std::string index_path;
    ModelConfig config;
    SafetensorsLoader resident;
    SafetensorsLoader experts;
    size_t slots;
    size_t planned_bytes;
};

} // namespace blackwell::moe

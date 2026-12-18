#pragma once

#include "blackwell/config.h"
#include "moe_storage.h"
#include "safetensors.h"

namespace blackwell::moe {

// Complete checkpoint schema, separate from the Qwen hybrid decoder.
// Only resident may be handed to VRAMArena.
struct Dsv2Checkpoint {
    explicit Dsv2Checkpoint(const std::string& index);
    ModelConfig config;
    SafetensorsLoader resident;
    SafetensorsLoader experts;
    size_t resident_bytes = 0;
};

// Internal test-only prefix. Construction checks the entire expected tensor
// contract before any engine buffer is allocated. No generation head exists.
struct DecoderSlice {
    static constexpr size_t context = 128;
    static constexpr size_t tile = 64;

    DecoderSlice(const std::string& index, size_t depth,
                 size_t requested_slots = ExpertCache::kDefaultSlots, size_t host_budget = 0);
    std::string index_path;
    ModelConfig config;
    SafetensorsLoader resident;
    SafetensorsLoader experts;
    size_t slots;
    size_t planned_bytes;
    size_t host_budget;
};

} // namespace blackwell::moe

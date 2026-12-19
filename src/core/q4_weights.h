#pragma once
#ifdef BLACKWELL_Q4_DRAFTS
#include "device_buffer.h"
#include "q4_ngram.h"
#include "q4_record.h"
#include "safetensors.h"
#include <cuda_bf16.h>
#include <map>

namespace blackwell::qwen4 {

// One read-only text export. Expert bytes have one owner in ExpertCache.
// Streams outlive the borrowed expert field locations and are used only on
// the loading thread. PLE readers open their own independent handles.
class TextWeights {
    std::map<std::string,std::ifstream> files_;
    std::vector<Nvfp4Record::Source> sources_;
    std::ifstream& file(const TensorEntry& tensor);
public:
    static constexpr size_t records = 40 * 256;
    static constexpr size_t bank = records * Nvfp4Record::stride;
    static constexpr size_t dense_limit = 5389ull << 20;
    static constexpr size_t upload_bytes = 16u << 20;
    static constexpr size_t ple_bytes = 128ull * 1250028 * 128;
    static size_t dense_bytes();
    std::map<std::string,DeviceBuffer<__nv_bfloat16>> dense;
    NgramHash hash{};
    float scale{};
    std::vector<NgramPart> parts;

    explicit TextWeights(const std::string& root);
    void preload(size_t id, std::span<uint8_t> dst) {
        Nvfp4Record::read(sources_.at(id),dst);
    }

    // Call only after the last preload. Golden's replay verifier can retain
    // the locations and handles to read selected records again.
    void release_preload() noexcept {
        std::vector<Nvfp4Record::Source>{}.swap(sources_);
        files_.clear();
    }
};
} // namespace blackwell::qwen4
#endif

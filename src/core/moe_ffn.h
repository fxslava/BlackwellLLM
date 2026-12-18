#pragma once

#include "blackwell/config.h"
#include "device_buffer.h"
#include "memory_pool.h"

#include <cstddef>
#include <string>
#include <vector>

namespace blackwell::moe {

class ExpertCache;

// Reusable BF16 or tensorwise E4M3 expert execution for one token or a whole prefill tile.
// The engine owns arena and cache. No weight pointers survive a call.
class Ffn {
public:
    static size_t scratch_bytes(const ModelConfig& config, size_t token_capacity);
    Ffn(const ModelConfig& config, size_t token_capacity);

    // Input and residual are separate FP32 [rows, hidden] device tensors.
    // Exceptions propagate to the engine's runtime status boundary. The last
    // kernel updates residual only after all expert reads have succeeded.
    void forward(VRAMArena& arena, ExpertCache& cache, size_t layer, size_t rows,
                 const float* normalized, float* residual);

    // White-box device views of the last successful forward, valid until reuse.
    const int* ids() const { return ids_.get(); }           // [rows, top_k]
    const float* scores() const { return scores_.get(); }   // [rows, top_k]
    const float* logits() const { return logits_.get(); }   // [rows, experts]
    const float* routed() const { return routed_.get(); }   // [rows, hidden]
    const float* shared() const { return shared_.get(); }   // [rows, hidden], gated

private:
    void group_routes(size_t rows);

    const size_t capacity_, hidden_, layers_;
    const ModelConfig::MoeConfig moe_;
    const std::string prefix_;
    PinnedHostPool host_routes_;
    std::vector<size_t> offsets_;
    DeviceBuffer<int> ids_, routes_;
    DeviceBuffer<float> logits_, scores_, packed_, gate_up_, activated_;
    DeviceBuffer<float> routed_, shared_, shared_logits_;
};

} // namespace blackwell::moe

#pragma once

#include "dsv2_mla.h"
#include "moe_ffn.h"
#include "moe_storage.h"

#include <functional>
#include <string>

namespace blackwell::dsv2 {

// Internal single-sequence validation path. Bind the arena and exclusive
// cache from the same Dsv2Checkpoint. Both must outlive the decoder.
class Decoder {
public:
    // Device bytes owned here, including compressed KV, FFN scratch and logits.
    // The caller separately budgets resident weights, arena and expert slots.
    static size_t bytes(const ModelConfig& config, size_t capacity);
    Decoder(const ModelConfig& config, VRAMArena& arena, moe::ExpertCache& cache, size_t capacity);

    Decoder(const Decoder&) = delete;
    Decoder& operator=(const Decoder&) = delete;

    // Input is a contiguous append of host IDs. Returned FP32 device logits
    // [rows,vocab] expire at the next forward/reset. A failed partial append
    // requires reset; rejected arguments leave the previous sequence intact.
    const float* forward(const int* host_tokens, size_t pos, size_t rows);
    void reset();

    // Consume device views on the default stream inside the callback only.
    // Shapes are [rows,hidden] and [rows,top_k], with null IDs on layer 0.
    std::function<void(size_t, const float*, const int*)> probe;

private:
    void run(const int* host_tokens, size_t pos, size_t rows);
    void dense(const std::string& base, size_t rows);

    enum class State { Ready, Running, Faulted };
    State state_ = State::Ready;
    size_t next_ = 0;
    const size_t capacity_;
    const ModelConfig config_;
    VRAMArena& arena_;
    moe::ExpertCache& cache_;
    Mla mla_;
    moe::Ffn ffn_;
    DeviceBuffer<int> tokens_;
    DeviceBuffer<float> residual_, norm_, logits_;
};

} // namespace blackwell::dsv2

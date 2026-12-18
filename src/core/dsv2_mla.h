#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "blackwell/config.h"
#include "device_buffer.h"
#include "kernels/dsv2_yarn.cuh"

class VRAMArena;

namespace blackwell::dsv2 {

// Single sequence, default CUDA stream. The arena only supplies resident
// weights. Expanded keys/values live in one reusable layer workspace.
class Mla {
public:
    static size_t bytes(const ModelConfig& cfg, size_t capacity);
    Mla(const ModelConfig& cfg, size_t capacity);

    // Both device tensors are [rows,2048]. Append exactly at the current
    // layer cursor. Output includes O projection, excludes residual add.
    void forward(VRAMArena& arena, size_t layer, size_t pos, size_t rows,
                 const float* normalized, float* output);
    void reset();

    // White-box device views, [layers,capacity,512] and [layers,capacity,64].
    // Only the successfully appended prefix of each layer is valid.
    const float* latent() const { return latent_.get(); }
    const float* rotary() const { return rotary_.get(); }

private:
    size_t capacity_;
    float eps_;
    Yarn yarn_;
    std::string prefix_;
    std::vector<size_t> next_;
    DeviceBuffer<float> latent_, rotary_, q_, kv_a_, expanded_, context_;
};

} // namespace blackwell::dsv2

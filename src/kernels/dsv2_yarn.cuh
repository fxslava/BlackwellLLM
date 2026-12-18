#pragma once

#include <cstddef>

struct ModelConfig;

namespace blackwell::dsv2 {

// Per-model launch parameters. The Q/K rotation uses amplitude only.
// Attention multiplies its combined 192-channel dot by attention_scale once.
struct Yarn {
    float inv_freq[32];
    float amplitude;
    float attention_scale;
};

Yarn make_yarn(const ModelConfig& config);

// Contiguous device tensors, default stream. Rotate the last 64 channels of
// Q [rows,16,192] in place and of KV-A [rows,576] into K [rows,64].
// Inputs are float2-aligned. K points to the first *new* cache row.
// pos is the absolute position for row zero, capacity the context bound.
void rotate(const Yarn& yarn, float* q, const float* kv_a, float* k_out,
            size_t pos, size_t rows, size_t capacity);

} // namespace blackwell::dsv2

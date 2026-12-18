#include "dsv2_mla.h"
#include "dsv2_trace.h"
#include "memory_pool.h"
#include "kernels/bf16_linear.cuh"
#include "kernels/dsv2_mla.cuh"
#include "kernels/rmsnorm.cuh"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace blackwell::dsv2 {

size_t Mla::bytes(const ModelConfig& c, size_t capacity) {
    // All products below are bounded by the validated Lite dimensions.
    if (!capacity || capacity > kMlaContext || capacity > c.max_position_embeddings ||
        !c.num_layers || c.num_layers > 27 || c.hidden_dim != 2048 ||
        c.num_key_value_heads != 16 || c.num_attention_heads != 16 || c.head_dim != 192 ||
        c.rotary_dim != 64 || c.mla.non_rotary_dim != 128 || c.mla.value_dim != 128 ||
        c.mla.kv_rank != 512 || !std::isfinite(c.rms_norm_eps) || c.rms_norm_eps <= 0 ||
        c.has_qkv_bias || c.has_qk_norm || c.attn_output_gate || c.norm_add_unit_offset ||
        c.quant_strategy != QuantStrategy::NONE)
        throw std::invalid_argument("MLA requires bias-free DeepSeek V2 Lite geometry and 1-128 positions");
    return sizeof(float) * capacity * (c.num_layers * (512 + 64) + 3072 + 576 + 4096 + 2048);
}

Mla::Mla(const ModelConfig& c, size_t capacity)
    : capacity_(capacity), eps_(c.rms_norm_eps), yarn_(make_yarn(c)),
      prefix_(c.weight_prefix + "layers.") {
    bytes(c, capacity);
    next_.resize(c.num_layers);
    latent_.allocate(c.num_layers * capacity * 512);
    rotary_.allocate(c.num_layers * capacity * 64);
    q_.allocate(capacity * 3072);
    kv_a_.allocate(capacity * 576);
    expanded_.allocate(capacity * 4096);
    context_.allocate(capacity * 2048);
}

void Mla::reset() {
    // No stale row can be consumed: every valid prefix is overwritten before
    // it is projected again. All appends execute in default-stream order.
    std::fill(next_.begin(), next_.end(), 0);
}

void Mla::forward(VRAMArena& arena, size_t layer, size_t pos, size_t rows,
                  const float* normalized, float* output) {
    if (!normalized || !output || !rows || layer >= next_.size() ||
        pos != next_[layer] || pos >= capacity_ || rows > capacity_ - pos)
        throw std::invalid_argument("MLA requires contiguous in-range rows and valid device tensors");

    arena.ensure_layer_ready(static_cast<int>(layer));
    const auto base = prefix_ + std::to_string(layer) + ".self_attn.";
    const auto* wq = arena.get_weight_ptr(base + "q_proj.weight");
    const auto* wa = arena.get_weight_ptr(base + "kv_a_proj_with_mqa.weight");
    const auto* gamma = arena.get_weight_ptr(base + "kv_a_layernorm.weight");
    const auto* wb = arena.get_weight_ptr(base + "kv_b_proj.weight");
    const auto* wo = arena.get_weight_ptr(base + "o_proj.weight");

    launch_bf16_gemv_batched(wq, normalized, q_, 3072, 2048, rows);
    CUDA_CHECK_THROW(cudaGetLastError());
    launch_bf16_gemv_batched(wa, normalized, kv_a_, 576, 2048, rows);
    CUDA_CHECK_THROW(cudaGetLastError());

    auto* latent = latent_.get() + layer * capacity_ * 512;
    auto* rotary = rotary_.get() + layer * capacity_ * 64;
    {
        trace::Range span("ds/yarn", layer);
        rotate(yarn_, q_, kv_a_, rotary + pos * 64, pos, rows, capacity_);
    }
    CUDA_CHECK_THROW(cudaGetLastError());
    // Pack the 512-wide latent without the rotary tail into temporary space
    // reused by KV-B below. Keep normalized activations and cache in FP32.
    constexpr size_t pitch = 512 * sizeof(float);
    CUDA_CHECK_THROW(cudaMemcpy2DAsync(expanded_.get(), pitch, kv_a_.get(), 576 * sizeof(float),
                                       pitch, rows, cudaMemcpyDeviceToDevice));
    launch_rmsnorm_kernel(expanded_, latent + pos * 512, gamma, rows, 512, eps_, false, true);
    CUDA_CHECK_THROW(cudaGetLastError());

    launch_bf16_gemv_batched(wb, latent, expanded_, 4096, 512, pos + rows);
    CUDA_CHECK_THROW(cudaGetLastError());
    CUDA_CHECK_THROW(mla_attention(q_, expanded_, rotary, context_, pos, rows, yarn_.attention_scale));
    launch_bf16_gemv_batched(wo, context_, output, 2048, 2048, rows);
    CUDA_CHECK_THROW(cudaGetLastError());
    next_[layer] = pos + rows;
}

} // namespace blackwell::dsv2

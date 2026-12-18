#include "dsv2_decoder.h"
#include "dsv2_trace.h"

#include "kernels/bf16_linear.cuh"
#include "kernels/dsv2_decoder.cuh"
#include "kernels/embedding.cuh"
#include "kernels/moe_experts.cuh"
#include "kernels/rmsnorm.cuh"

#include <stdexcept>
#include <string>

namespace blackwell::dsv2 {
namespace {

size_t checked_capacity(const ModelConfig& c, VRAMArena& arena,
                        const moe::ExpertCache& cache, size_t capacity) {
    Decoder::bytes(c, capacity);
    const auto stats = cache.stats();
    const auto experts = (c.num_layers - c.moe.dense_prefix) * c.moe.num_experts;
    // A disk cache never has host owners. Check the packed size as well as
    // the owner count, including when a smoke probe has warmed GPU slots.
    if (!stats.host_experts || stats.host_experts + stats.device_experts != experts ||
        stats.bytes_read != moe::ExpertCache::host_bytes(c) ||
        arena.num_gpu_layers() != c.num_layers)
        throw std::invalid_argument("DSV2 requires resident BF16 weights and exclusive FP8 experts");
    return capacity;
}

} // namespace

size_t Decoder::bytes(const ModelConfig& c, size_t capacity) {
    const auto& m = c.moe;
    if (!capacity || capacity > 128 || capacity > c.max_position_embeddings ||
        c.hidden_dim != 2048 || c.intermediate_dim != 10944 || c.vocab_size != 102400 ||
        c.num_layers != 27 || c.weight_prefix != "model." || c.tie_word_embeddings ||
        c.norm_add_unit_offset || c.rms_norm_eps != 1e-6f || c.has_qkv_bias ||
        c.attn_output_gate || c.has_qk_norm || !c.layer_types.empty() ||
        c.has_sandwich_norms || c.mlp_fused_gate_up ||
        m.layout != ModelConfig::MoeConfig::Layout::SplitE4M3Tensorwise ||
        m.dense_prefix != 1 || m.num_experts != 64 || m.top_k != 6 ||
        m.intermediate_dim != 1408 || m.shared_intermediate_dim != 2816 ||
        m.normalize_topk || m.gated_shared)
        throw std::invalid_argument("Unsupported DSV2 Lite decoder layout or context");
    return Mla::bytes(c, capacity) + moe::Ffn::scratch_bytes(c, capacity) +
           capacity * (sizeof(int) + sizeof(float) * (2 * c.hidden_dim + c.vocab_size));
}

Decoder::Decoder(const ModelConfig& config, VRAMArena& arena, moe::ExpertCache& cache, size_t capacity)
    : capacity_(checked_capacity(config, arena, cache, capacity)), config_(config),
      arena_(arena), cache_(cache), mla_(config_, capacity_), ffn_(config_, capacity_),
      tokens_(capacity_), residual_(capacity_ * config_.hidden_dim),
      norm_(capacity_ * config_.hidden_dim), logits_(capacity_ * config_.vocab_size) {}

void Decoder::reset() {
    if (state_ == State::Running) throw std::logic_error("DSV2 reset during forward");
    state_ = State::Faulted;
    cache_.clear(); // drain default and transfer streams before resetting KV
    mla_.reset();
    next_ = 0;
    state_ = State::Ready;
}

const float* Decoder::forward(const int* host_tokens, size_t pos, size_t rows) {
    if (state_ != State::Ready) throw std::logic_error("DSV2 decoder busy or requires reset");
    if (!host_tokens || !rows || pos != next_ || rows > capacity_ - next_)
        throw std::invalid_argument("DSV2 needs a nonempty contiguous append within capacity");
    for (size_t t = 0; t < rows; ++t)
        if (host_tokens[t] < 0 || static_cast<size_t>(host_tokens[t]) >= config_.vocab_size)
            throw std::invalid_argument("DSV2 token outside vocabulary");

    state_ = State::Running;
    try {
        run(host_tokens, pos, rows);
        // Commit positions only after the last asynchronous error can surface.
        CUDA_CHECK_THROW(cudaStreamSynchronize(nullptr));
    } catch (...) {
        state_ = State::Faulted;
        throw;
    }
    next_ += rows;
    state_ = State::Ready;
    return logits_.get();
}

void Decoder::run(const int* host_tokens, size_t pos, size_t rows) {
    const size_t h = config_.hidden_dim;
    const auto& prefix = config_.weight_prefix;
    CUDA_CHECK_THROW(cudaMemcpy(tokens_.get(), host_tokens, rows * sizeof(int), cudaMemcpyHostToDevice));
    launch_bf16_embedding_kernel(tokens_, arena_.get_weight_ptr(prefix + "embed_tokens.weight"),
                                 residual_, rows, h);
    CUDA_CHECK_THROW(cudaGetLastError());

    // Keep activations in FP32. The dense residual-norm helper rounds to BF16.
    const auto normalize = [&](const std::string& name) {
        launch_rmsnorm_kernel(residual_, norm_, arena_.get_weight_ptr(name),
                              rows, h, config_.rms_norm_eps, false, true);
        CUDA_CHECK_THROW(cudaGetLastError());
    };
    for (size_t layer = 0; layer < config_.num_layers; ++layer) {
        trace::Range span("ds/layer", layer);
        const auto base = prefix + "layers." + std::to_string(layer) + ".";
        normalize(base + "input_layernorm.weight");
        mla_.forward(arena_, layer, pos, rows, norm_, logits_);
        add_residual_2048(residual_, logits_, rows);
        CUDA_CHECK_THROW(cudaGetLastError());
        normalize(base + "post_attention_layernorm.weight");
        if (layer == 0)
            dense(base + "mlp.", rows);
        else
            ffn_.forward(arena_, cache_, layer, rows, norm_, residual_);
        if (probe) probe(layer, residual_.get(), layer == 0 ? nullptr : ffn_.ids());
    }

    trace::Range head("ds/logits");
    normalize(prefix + "norm.weight");
    launch_bf16_gemv_batched(arena_.get_weight_ptr("lm_head.weight"), norm_, logits_,
                             config_.vocab_size, h, rows);
    CUDA_CHECK_THROW(cudaGetLastError());
}

void Decoder::dense(const std::string& base, size_t rows) {
    trace::Range span("ds/dense");
    // Before the LM head the logits buffer can hold three [rows,10944]
    // planes. Down may reuse gate after the FP32 SwiGLU consumes it.
    const size_t h = config_.hidden_dim, width = config_.intermediate_dim;
    float* gate = logits_.get();
    float* up = gate + rows * width;
    float* activated = up + rows * width;
    launch_bf16_gemv_batched(arena_.get_weight_ptr(base + "gate_proj.weight"), norm_, gate, width, h, rows);
    CUDA_CHECK_THROW(cudaGetLastError());
    launch_bf16_gemv_batched(arena_.get_weight_ptr(base + "up_proj.weight"), norm_, up, width, h, rows);
    CUDA_CHECK_THROW(cudaGetLastError());
    moe::expert_swiglu(gate, up, width, rows, width, activated);
    CUDA_CHECK_THROW(cudaGetLastError());
    launch_bf16_gemv_batched(arena_.get_weight_ptr(base + "down_proj.weight"), activated, gate, h, width, rows);
    CUDA_CHECK_THROW(cudaGetLastError());
    add_residual_2048(residual_, gate, rows);
    CUDA_CHECK_THROW(cudaGetLastError());
}

} // namespace blackwell::dsv2

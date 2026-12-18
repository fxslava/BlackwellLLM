#include "moe_ffn.h"
#include "dsv2_trace.h"
#include "moe_storage.h"
#include "kernels/bf16_linear.cuh"
#include "kernels/moe_experts.cuh"
#include "kernels/moe_router.cuh"

#include <algorithm>
#include <climits>
#include <numeric>
#include <stdexcept>

namespace blackwell::moe {

size_t Ffn::scratch_bytes(const ModelConfig& cfg, size_t capacity) {
    const auto& m = cfg.moe;
    const size_t width = std::max(m.intermediate_dim, m.shared_intermediate_dim);
    // GEMV uses grid.y for the row count. The router and grouped route
    // positions use signed int indices. These bounds also protect all products.
    if (!capacity || capacity > 65535 || !cfg.num_layers || cfg.num_layers > INT_MAX ||
        !cfg.hidden_dim || cfg.hidden_dim > INT_MAX || !m.intermediate_dim ||
        !m.shared_intermediate_dim || width > INT_MAX / 2 || !m.top_k ||
        m.top_k > m.num_experts || m.num_experts > kMaxRouterExperts ||
        cfg.quant_strategy != QuantStrategy::NONE)
        throw std::invalid_argument("MoE FFN requires valid BF16 routing and shared expert geometry");
    return capacity * (sizeof(float) * (3 * cfg.hidden_dim + 3 * width + 1 +
                                        m.num_experts + m.top_k) + sizeof(int) * 2 * m.top_k);
}

Ffn::Ffn(const ModelConfig& cfg, size_t capacity)
    : capacity_(capacity), hidden_(cfg.hidden_dim), layers_(cfg.num_layers),
      moe_(cfg.moe), prefix_(cfg.weight_prefix + "layers.") {
    scratch_bytes(cfg, capacity);
    const size_t width = std::max(moe_.intermediate_dim, moe_.shared_intermediate_dim);
    const size_t pairs = capacity * moe_.top_k;
    offsets_.resize(moe_.num_experts + 1);
    host_routes_.reserve(2 * pairs * sizeof(int));
    ids_.allocate(pairs);
    routes_.allocate(pairs);
    scores_.allocate(pairs);
    logits_.allocate(capacity * moe_.num_experts);
    packed_.allocate(capacity * hidden_);
    gate_up_.allocate(capacity * 2 * width);
    activated_.allocate(capacity * width);
    routed_.allocate(capacity * hidden_);
    shared_.allocate(capacity * hidden_);
    shared_logits_.allocate(capacity);
}

void Ffn::group_routes(size_t rows) {
    // The expert cache needs the selected IDs on the host. A stable counting
    // sort is O(rows*k + experts). Only route indices cross back to the GPU.
    const size_t pairs = rows * moe_.top_k;
    auto* ids = static_cast<int*>(host_routes_.base());
    auto* routes = ids + pairs;
    CUDA_CHECK_THROW(cudaMemcpy(ids, ids_.get(), pairs * sizeof(int), cudaMemcpyDeviceToHost));
    std::fill(offsets_.begin(), offsets_.end(), 0);
    for (size_t p = 0; p < pairs; ++p) {
        if (ids[p] < 0 || static_cast<size_t>(ids[p]) >= moe_.num_experts)
            throw std::runtime_error("MoE router produced a nonfinite row or invalid expert ID");
        ++offsets_[ids[p]];
    }
    // Inclusive ends become exclusive starts when filling backwards. The
    // sentinel at num_experts remains the total number of routes.
    std::partial_sum(offsets_.begin(), offsets_.end(), offsets_.begin());
    for (size_t p = pairs; p > 0; --p)
        routes[--offsets_[ids[p - 1]]] = static_cast<int>(p - 1);
    CUDA_CHECK_THROW(cudaMemcpy(routes_.get(), routes, pairs * sizeof(int), cudaMemcpyHostToDevice));
}

void Ffn::forward(VRAMArena& arena, ExpertCache& cache, size_t layer, size_t rows,
                  const float* normalized, float* residual) {
    if (!normalized || !residual || !rows || rows > capacity_ || layer < moe_.dense_prefix || layer >= layers_)
        throw std::invalid_argument("MoE FFN input, layer, or token count out of range");

    dsv2::trace::Range span("ds/moe", layer);
    const size_t h = hidden_, k = moe_.top_k, e = moe_.num_experts;
    const size_t width = moe_.intermediate_dim, shared_width = moe_.shared_intermediate_dim;
    arena.ensure_layer_ready(static_cast<int>(layer));
    const auto base = prefix_ + std::to_string(layer) + ".mlp.";
    const auto* gate = arena.get_weight_ptr(base + "gate.weight");
    const auto shared = base + (moe_.gated_shared ? "shared_expert." : "shared_experts.");
    const auto* shared_gate = arena.get_weight_ptr(shared + "gate_proj.weight");
    const auto* shared_up = arena.get_weight_ptr(shared + "up_proj.weight");
    const auto* shared_down = arena.get_weight_ptr(shared + "down_proj.weight");
    const auto* shared_scale = moe_.gated_shared ? arena.get_weight_ptr(base + "shared_expert_gate.weight") : nullptr;

    launch_bf16_gemv_batched(gate, normalized, logits_, e, h, rows);
    CUDA_CHECK_THROW(cudaGetLastError());
    CUDA_CHECK_THROW(launch_router_topk(logits_, ids_, scores_, static_cast<int>(rows),
                                        static_cast<int>(e), static_cast<int>(k), nullptr, moe_.normalize_topk));
    {
        dsv2::trace::Range group("ds/routes", layer);
        group_routes(rows);
    }
    CUDA_CHECK_THROW(cudaMemsetAsync(routed_.get(), 0, rows * h * sizeof(float)));

    // Ascending expert ID matches the reference reduction order. Top-k is
    // unique per token, so each group fits in one tile and scatter needs no
    // atomics. Reuse shared_ for each down projection before the shared FFN.
    for (size_t id = 0; id < e; ++id) {
        const size_t count = offsets_[id + 1] - offsets_[id];
        if (!count) continue;
        const int* group = routes_.get() + offsets_[id];
        gather_rows(normalized, group, count, h, k, packed_);
        CUDA_CHECK_THROW(cudaGetLastError());
        const auto weights = cache.acquire(layer, static_cast<int>(id));
        // No throwing calls between acquisition and recording last use.
        if (weights.scales)
            expert_e4m3_gemv(weights.gate_up, weights.scales, packed_, gate_up_, count, 2 * width, h, width);
        else
            launch_bf16_gemv_batched(weights.gate_up, packed_, gate_up_, 2 * width, h, count);
        expert_swiglu(gate_up_, gate_up_.get() + width, 2 * width, count, width, activated_);
        if (weights.scales)
            expert_e4m3_gemv(weights.down, weights.scales + 2, activated_, shared_, count, h, width, h);
        else
            launch_bf16_gemv_batched(weights.down, activated_, shared_, h, width, count);
        cache.release();
        CUDA_CHECK_THROW(cudaGetLastError());
        scatter_add(shared_, group, scores_, count, h, k, routed_);
        CUDA_CHECK_THROW(cudaGetLastError());
    }

    auto* up = gate_up_.get() + rows * shared_width;
    launch_bf16_gemv_batched(shared_gate, normalized, gate_up_, shared_width, h, rows);
    launch_bf16_gemv_batched(shared_up, normalized, up, shared_width, h, rows);
    expert_swiglu(gate_up_, up, shared_width, rows, shared_width, activated_);
    launch_bf16_gemv_batched(shared_down, activated_, shared_, h, shared_width, rows);
    if (shared_scale) launch_bf16_gemv_batched(shared_scale, normalized, shared_logits_, 1, h, rows);
    CUDA_CHECK_THROW(cudaGetLastError());
    finish_ffn(routed_, shared_, shared_scale ? shared_logits_.get() : nullptr, rows, h, residual);
    CUDA_CHECK_THROW(cudaGetLastError());
}

} // namespace blackwell::moe

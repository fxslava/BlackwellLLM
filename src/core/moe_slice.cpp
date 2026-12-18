#include "moe_slice.h"
#include "moe_ffn.h"
#include "kernels/moe_router.cuh"
#include "ssm/ssm_state_pool.h"
#include <algorithm>
#include <filesystem>
#include <iostream>
#include <stdexcept>

namespace blackwell::moe {
namespace {

ModelConfig prefix(const std::string& index, size_t depth) {
    auto c = ConfigLoader::load_from_json(
        (std::filesystem::path(index).parent_path() / "config.json").string());
    if (!c.moe.enabled() || depth == 0 || depth > c.num_layers || depth > 128)
        throw std::invalid_argument("Invalid MoE decoder prefix length or model");
    // Limits of the gated-attention, convolution and projection kernels used
    // by this white-box path. Keep checkpoint names out of the scheduler.
    const auto& l = c.linear;
    if (c.head_dim != 256 || c.rotary_dim % 2 || l.key_head_dim != 128 ||
        l.value_head_dim != 128 || l.conv_kernel_dim != 4 ||
        c.hidden_dim > 16384 || c.hidden_dim % 8 || c.vocab_size > (1u << 20) ||
        c.num_attention_heads > 256 || l.num_value_heads > 256 ||
        c.moe.num_experts > kMaxRouterExperts || c.moe.intermediate_dim > 65536 ||
        c.moe.shared_intermediate_dim > 65536 || c.moe.intermediate_dim % 8 ||
        c.moe.shared_intermediate_dim % 8)
        throw std::invalid_argument("Unsupported MoE slice kernel geometry");
    c.num_layers = depth;
    c.layer_types.resize(depth);
    return c;
}

// Use a single schema for both key selection and post-read shape checks.
template<class Add>
void visit_resident(const ModelConfig& c, Add add) {
    const size_t h = c.hidden_dim, s = c.moe.shared_intermediate_dim;
    const auto& l = c.linear;
    const size_t v = l.num_value_heads * l.value_head_dim;
    const size_t conv = 2 * l.num_key_heads * l.key_head_dim + v;
    const size_t q = c.num_attention_heads * c.head_dim;
    const size_t kv = c.num_key_value_heads * c.head_dim;

    add(c.weight_prefix + "embed_tokens.weight", {c.vocab_size, h});
    for (size_t i = 0; i < c.num_layers; ++i) {
        const auto p = c.weight_prefix + "layers." + std::to_string(i) + ".";
        add(p + "input_layernorm.weight", {h});
        add(p + "post_attention_layernorm.weight", {h});
        if (c.mla.kv_rank) {
            const auto a = p + "self_attn.";
            const auto rank = c.mla.kv_rank, vdim = c.mla.value_dim;
            add(a + "q_proj.weight", {q, h});
            add(a + "kv_a_proj_with_mqa.weight", {rank + c.rotary_dim, h});
            add(a + "kv_a_layernorm.weight", {rank});
            add(a + "kv_b_proj.weight", {c.num_attention_heads * (c.mla.non_rotary_dim + vdim), rank});
            add(a + "o_proj.weight", {h, c.num_attention_heads * vdim});
            const bool dense = i < c.moe.dense_prefix;
            const size_t width = dense ? c.intermediate_dim : s;
            if (!dense) add(p + "mlp.gate.weight", {c.moe.num_experts, h});
            const auto base = p + (dense ? "mlp." : "mlp.shared_experts.");
            add(base + "gate_proj.weight", {width, h});
            add(base + "up_proj.weight", {width, h});
            add(base + "down_proj.weight", {h, width});
            continue;
        }
        add(p + "mlp.gate.weight", {c.moe.num_experts, h});
        add(p + "mlp.shared_expert_gate.weight", {1, h});
        add(p + "mlp.shared_expert.gate_proj.weight", {s, h});
        add(p + "mlp.shared_expert.up_proj.weight", {s, h});
        add(p + "mlp.shared_expert.down_proj.weight", {h, s});
        if (c.layer_types[i] == AttnKind::Linear) {
            const auto a = p + "linear_attn.";
            add(a + "in_proj_qkv.weight", {conv, h});
            add(a + "in_proj_a.weight", {l.num_value_heads, h});
            add(a + "in_proj_b.weight", {l.num_value_heads, h});
            add(a + "in_proj_z.weight", {v, h});
            add(a + "conv1d.weight", {conv, 1, l.conv_kernel_dim});
            add(a + "dt_bias", {l.num_value_heads});
            add(a + "A_log", {l.num_value_heads});
            add(a + "norm.weight", {l.value_head_dim});
            add(a + "out_proj.weight", {h, v});
        } else {
            const auto a = p + "self_attn.";
            add(a + "q_proj.weight", {2 * q, h});
            add(a + "k_proj.weight", {kv, h});
            add(a + "v_proj.weight", {kv, h});
            add(a + "q_norm.weight", {c.head_dim});
            add(a + "k_norm.weight", {c.head_dim});
            add(a + "o_proj.weight", {h, q});
        }
    }
    if (c.mla.kv_rank) {
        add(c.weight_prefix + "norm.weight", {h});
        add("lm_head.weight", {c.vocab_size, h});
    }
}

SafetensorsLoader::Selection resident_keys(const ModelConfig& c) {
    SafetensorsLoader::Selection keys;
    visit_resident(c, [&](const std::string& name, std::initializer_list<size_t>) {
        keys.insert(name);
    });
    return keys;
}

SafetensorsLoader::Selection expert_keys(const ModelConfig& c) {
    SafetensorsLoader::Selection keys;
    for (size_t i = c.moe.dense_prefix; i < c.num_layers; ++i) {
        const auto p = c.weight_prefix + "layers." + std::to_string(i) + ".mlp.experts.";
        if (c.moe.layout == ModelConfig::MoeConfig::Layout::SplitE4M3Tensorwise) {
            for (size_t e = 0; e < c.moe.num_experts; ++e)
                for (const char* proj : {"gate", "up", "down"}) {
                    const auto name = p + std::to_string(e) + "." + proj + "_proj.weight";
                    keys.insert(name);
                    keys.insert(name + "_scale_inv");
                }
            continue;
        }
        keys.insert(p + "gate_up_proj");
        keys.insert(p + "down_proj");
    }
    return keys;
}

size_t validate_weights(const ModelConfig& c, const SafetensorsLoader& resident,
                        const SafetensorsLoader& experts) {
    size_t weights = 0;
    visit_resident(c, [&](const std::string& name, std::initializer_list<size_t> shape) {
        const auto& w = resident.get_tensor(name);
        size_t bytes = sizeof(uint16_t);
        for (size_t dim : shape) bytes *= dim;
        if (w.dtype != "BF16" || w.shape != std::vector<size_t>(shape) || w.byte_size != bytes)
            throw std::runtime_error("Invalid BF16 tensor shape or byte count for " + name);
        weights += (bytes + 15) & ~size_t(15);
    });
    ExpertCache::validate(c, experts);
    return weights;
}

ModelConfig dsv2_config(const std::string& index) {
    auto c = ConfigLoader::load_from_json(
        (std::filesystem::path(index).parent_path() / "config.json").string());
    if (!c.mla.kv_rank) throw std::invalid_argument("Expected DeepSeek V2 Lite FP8");
    return c;
}

} // namespace

Dsv2Checkpoint::Dsv2Checkpoint(const std::string& index)
    : config(dsv2_config(index)), resident(index, resident_keys(config)),
      experts(index, expert_keys(config)),
      resident_bytes(validate_weights(config, resident, experts)) {}

DecoderSlice::DecoderSlice(const std::string& index, size_t depth, size_t requested_slots, size_t ram_budget)
    : index_path(index), config(prefix(index, depth)),
      resident(index, resident_keys(config)), experts(index, expert_keys(config)),
      slots(requested_slots), planned_bytes(0), host_budget(ram_budget) {
    if (host_budget && ExpertCache::host_bytes(config) > host_budget)
        throw std::invalid_argument("MoE prefix exceeds exclusive host budget");
    const auto& c = config;
    const size_t weights = validate_weights(c, resident, experts);
    const auto per_expert = ExpertCache::bytes_per_expert(c);
    if (!slots || slots > ExpertCache::kDefaultSlots || slots > ExpertCache::kBudgetBytes / per_expert ||
        2 * std::min<size_t>(slots, 8) > ExpertCache::kBudgetBytes / per_expert)
        throw std::invalid_argument("MoE expert slots outside the 96 MiB cache budget");

    const auto g = ssm::SsmGeometry::from_config(c);
    const size_t state = 4 * (g.rec_elems_per_seq() + g.conv_elems_per_seq());
    const size_t full = depth - g.num_linear_layers;
    const size_t kv = c.num_key_value_heads * c.head_dim;
    // Dedicated FP32 KV plus arena FP32 and paged BF16 bookkeeping stores.
    const size_t cache = context * kv * (8 * full + 12 * depth);
    const size_t q = c.num_attention_heads * c.head_dim;
    const size_t v = g.num_heads * g.value_head_dim;
    // Upper bounds for token rows, mixer workspaces and delta-rule tile.
    const size_t scratch = Ffn::scratch_bytes(c, tile) + 4 * tile * (
        3 * c.hidden_dim + 5 * q + 2 * kv + c.vocab_size + 1 +
        3 * g.conv_dim + 8 * v + 4 * g.num_heads);
    constexpr size_t MiB = 1ull << 20;
    // Fixed margin for CUDA allocator alignment, small untiled buffers and page tables.
    const size_t fixed = weights + state + cache + scratch + 64 * MiB;
    size_t free = 0, total = 0;
    CUDA_CHECK_THROW(cudaMemGetInfo(&free, &total));
    const size_t budget = std::min(9216 * MiB, free - std::min(free, 1536 * MiB));
    if (budget < fixed + per_expert)
        throw std::runtime_error("MoE slice requires at least " + std::to_string(fixed + per_expert) +
            " bytes, current VRAM budget " + std::to_string(budget) + ". Reduce prefix depth.");
    slots = std::min(slots, (budget - fixed) / per_expert);
    planned_bytes = fixed + slots * per_expert;
    std::cout << "[MoE] layers=" << depth << " resident=" << weights << " recurrent=" << state
              << " KV=" << cache << " slots=" << slots << " planned=" << planned_bytes
              << " budget=" << budget << " bytes\n";
}

} // namespace blackwell::moe

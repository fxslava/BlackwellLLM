#include "blackwell/config.h"
#include <nlohmann/json.hpp>
#include <climits>
#include <filesystem>
#include <limits>
#include <fstream>
#include <iostream>
#include <stdexcept>

// Map the raw JSON quantization fields to an internal QuantStrategy.
// All ambiguity is resolved here so no other code ever inspects strings or bit widths.
static QuantStrategy resolve_quant_strategy(const std::string& method, int bits) {
    // Weight-only packed int4: AWQ and GPTQ both use the same packed-weight path.
    if (method == "awq" || method == "gptq") {
        if (bits != 4)
            throw std::runtime_error(
                "ConfigLoader: quant_method \"" + method + "\" requires bits=4, got " +
                std::to_string(bits));
        return QuantStrategy::WEIGHT_ONLY_PACKED;
    }

    // Per-row FP8 weights with per-token activation scaling.
    if (method == "fp8") {
        return QuantStrategy::ROWWISE_FP8;
    }

    // 🎯 HUGGINGFACE/NEURAL MAGIC MUTANT CHECKPOINT WORKAROUND:
    // Some official vLLM/Neural Magic export scripts for FP8 models generate a corrupted
    // quantization_config block where "quant_method" is set to "compressed-tensors", but
    // "bits" mistakenly retains the baseline model's value (16) instead of 8.
    // Since "compressed-tensors" with bits=4 is handled as AWQ/Packed, any other bit width
    // (8 or mislabelled 16) in the Neural Magic ecosystem signifies a row-wise FP8 execution path.
    //
    // NOTE: this legacy heuristic only fires for the FLAT compressed-tensors manifest (a
    // top-level "bits" field). The newer config_groups / pack-quantized schema is detected
    // ahead of this call and routed to COMPRESSED_TENSORS_INT4 directly.
    if (method == "compressed-tensors") {
        if (bits == 4) {
            return QuantStrategy::WEIGHT_ONLY_PACKED;
        } else {
            // Fallback for both proper 8-bit and mislabelled 16-bit FP8 manifests
            return QuantStrategy::ROWWISE_FP8;
        }
    }

    // 5-bit companded-E8 lattice (docs/E8W5_FORMAT_SPEC.md). Emitted by
    // tools/e8w5_convert.py, which writes quant_method="e8w5", bits=5, group_size=128.
    // The group size is a format constant, not a tunable: 128 weights is 16 E8 blocks is
    // 640 bits, the smallest unit at which a 5-bit stream is 16-byte aligned.
    if (method == "e8w5") {
        if (bits != 5)
            throw std::runtime_error(
                "ConfigLoader: quant_method \"e8w5\" requires bits=5, got " +
                std::to_string(bits));
        return QuantStrategy::E8W5_LATTICE;
    }

    // Explicit unquantized path.
    if (method == "none") {
        return QuantStrategy::NONE;
    }

    throw std::runtime_error(
        "ConfigLoader: unrecognised quantization configuration "
        "(quant_method=\"" + method + "\", bits=" + std::to_string(bits) + "). "
        "Supported combinations: awq/4, gptq/4, fp8/8, compressed-tensors/8, e8w5/5, none.");
}

// Keep checkpoint-specific names here. The runtime sees only validated
// geometry, independent of the model name and of the attention schedule.
static ModelConfig::MoeConfig parse_moe(const nlohmann::json& root, const nlohmann::json& t,
                                        const std::string& model_type) {
    const auto root_type = root.value("model_type", std::string());
    // Dense exporters can include null or zero placeholders for optional fields.
    const auto active = [&t](const char* key) {
        const auto it = t.find(key);
        return it != t.end() && !it->is_null() && *it != 0;
    };
    if (model_type.find("moe") == std::string::npos && root_type.find("moe") == std::string::npos &&
        !active("num_experts") && !active("num_experts_per_tok") &&
        !active("moe_intermediate_size") && !active("n_routed_experts") &&
        !active("num_local_experts"))
        return {};

    if (root_type != "qwen3_5_moe" || model_type != "qwen3_5_moe_text" ||
        !root.contains("text_config") ||
        (root.contains("architectures") &&
         root.at("architectures") != nlohmann::json::array({"Qwen3_5MoeForConditionalGeneration"})))
        throw std::runtime_error("ConfigLoader: unsupported MoE layout for " + model_type);
    if (t.value("dtype", "") != "bfloat16" || root.contains("quantization_config") ||
        t.contains("quantization_config") || t.value("hidden_act", "") != "silu")
        throw std::runtime_error("ConfigLoader: Qwen MoE requires unquantized BF16 weights and SiLU");
    if (!t.value("attn_output_gate", false) || t.value("attention_bias", false) ||
        t.value("decoder_sparse_step", 1) != 1 ||
        (t.contains("mlp_only_layers") && !t.at("mlp_only_layers").empty()))
        throw std::runtime_error("ConfigLoader: expected gated, bias-free attention and MoE in every layer");

    // JSON arithmetic conversions otherwise silently wrap negatives or truncate
    // fractions. Each of these dimensions is passed to signed-int kernel APIs.
    auto positive = [&t](const char* key) -> size_t {
        const auto it = t.find(key);
        if (it == t.end() || !it->is_number_unsigned() || *it == 0 ||
            it->get<nlohmann::json::number_unsigned_t>() > INT_MAX)
            throw std::runtime_error(std::string("ConfigLoader: expected positive int for ") + key);
        return it->get<size_t>();
    };
    const ModelConfig::MoeConfig moe{
        positive("num_experts"), positive("num_experts_per_tok"),
        positive("moe_intermediate_size"), positive("shared_expert_intermediate_size")};
    if (moe.top_k > moe.num_experts)
        throw std::runtime_error("ConfigLoader: num_experts_per_tok exceeds num_experts");
    const size_t hidden = positive("hidden_size");
    // Fused BF16 gate/up tensor [experts, 2 * intermediate, hidden].
    if (moe.intermediate_dim > INT_MAX / 2 ||
        moe.num_experts > (std::numeric_limits<size_t>::max)() / 4 / hidden / moe.intermediate_dim)
        throw std::runtime_error("ConfigLoader: MoE fused gate/up tensor size overflows");

    positive("vocab_size");
    positive("num_key_value_heads");
    positive("linear_conv_kernel_dim");
    const size_t q = positive("num_attention_heads") * positive("head_dim");
    const size_t kh = positive("linear_num_key_heads"), vh = positive("linear_num_value_heads");
    const size_t dk = positive("linear_key_head_dim"), dv = positive("linear_value_head_dim");
    if (q > INT_MAX / 2 || dk != dv || vh % kh != 0 || 2 * kh * dk + vh * dv > INT_MAX)
        throw std::runtime_error("ConfigLoader: invalid MoE attention projection geometry");

    const size_t layers = positive("num_hidden_layers");
    if (!t.contains("layer_types") || !t.at("layer_types").is_array() ||
        t.at("layer_types").size() != layers)
        throw std::runtime_error("ConfigLoader: MoE requires one layer_types entry per layer");
    const size_t interval = t.contains("full_attention_interval") ? positive("full_attention_interval") : 0;
    size_t index = 0;
    for (const auto& kind : t.at("layer_types")) {
        ++index;
        if ((kind != "full_attention" && kind != "linear_attention") ||
            (interval && (kind == "full_attention") != (index % interval == 0)))
            throw std::runtime_error("ConfigLoader: invalid MoE attention kind or schedule at layer " +
                                     std::to_string(index - 1));
    }
    return moe;
}

// Only the local Lite tensorwise export is understood. Its BF16 sibling
// shares config.json, so the sidecar is mandatory before selecting E4M3.
static ModelConfig parse_dsv2(const nlohmann::json& j, const std::string& path) {
    using json = nlohmann::json;
    static const json expected = json::parse(R"({
        "architectures":["DeepseekV2ForCausalLM"], "torch_dtype":"bfloat16",
        "hidden_size":2048, "intermediate_size":10944, "num_hidden_layers":27,
        "vocab_size":102400, "tie_word_embeddings":false, "hidden_act":"silu",
        "num_attention_heads":16, "num_key_value_heads":16, "attention_bias":false,
        "q_lora_rank":null, "kv_lora_rank":512, "qk_nope_head_dim":128,
        "qk_rope_head_dim":64, "v_head_dim":128, "rope_theta":10000,
        "moe_intermediate_size":1408, "n_routed_experts":64, "n_shared_experts":2,
        "first_k_dense_replace":1, "moe_layer_freq":1, "num_experts_per_tok":6,
        "scoring_func":"softmax", "topk_method":"greedy", "norm_topk_prob":false,
        "n_group":1, "topk_group":1, "routed_scaling_factor":1,
        "bos_token_id":100000, "eos_token_id":100001, "rms_norm_eps":0.000001,
        "max_position_embeddings":163840,
        "rope_scaling":{"type":"yarn","factor":40,"beta_fast":32,"beta_slow":1,
                        "mscale":0.707,"mscale_all_dim":0.707,"original_max_position_embeddings":4096}
    })");
    for (const auto& [key, value] : expected.items())
        if (!j.contains(key) || j.at(key) != value)
            throw std::runtime_error("ConfigLoader: unsupported DeepSeek V2 Lite field " + key);
    std::ifstream sidecar(std::filesystem::path(path).parent_path() / "runtime_fp8.json");
    json fp8;
    if (!sidecar || j.contains("quantization_config") || j.contains("text_config"))
        throw std::runtime_error("ConfigLoader: require routed-only runtime_fp8.json");
    sidecar >> fp8;
    if (fp8.value("format", "") != "routed_e4m3fn_tensorwise" ||
        fp8.at("quantized_tensors") != 4992 || fp8.at("tensor_bytes") != 17018137088ull)
        throw std::runtime_error("ConfigLoader: unsupported DeepSeek V2 FP8 manifest");

    ModelConfig c{};
    c.weight_prefix = "model.";
    c.hidden_dim = j.at("hidden_size");
    c.intermediate_dim = j.at("intermediate_size");
    c.num_layers = j.at("num_hidden_layers");
    c.num_attention_heads = j.at("num_attention_heads");
    c.num_key_value_heads = j.at("num_key_value_heads");
    c.vocab_size = j.at("vocab_size");
    c.max_position_embeddings = j.at("max_position_embeddings");
    c.rms_norm_eps = j.at("rms_norm_eps");
    c.rope_theta = j.at("rope_theta");
    c.rotary_dim = j.at("qk_rope_head_dim");
    const auto& r = j.at("rope_scaling");
    c.mla = {j.at("kv_lora_rank"), j.at("qk_nope_head_dim"), j.at("v_head_dim"),
             r.at("factor"), r.at("beta_fast"), r.at("beta_slow"), r.at("mscale"),
             r.at("mscale_all_dim"), r.at("original_max_position_embeddings")};
    c.head_dim = c.mla.non_rotary_dim + c.rotary_dim;
    c.moe = {j.at("n_routed_experts"), j.at("num_experts_per_tok"), j.at("moe_intermediate_size"),
             j.at("moe_intermediate_size").get<size_t>() * j.at("n_shared_experts").get<size_t>(),
             ModelConfig::MoeConfig::Layout::SplitE4M3Tensorwise, j.at("first_k_dense_replace"),
             j.at("norm_topk_prob"), false};
    c.quant_strategy = QuantStrategy::NONE; // resident BF16 weights only
    c.quant_method = "none";
    c.quant_bits = 16;
    return c;
}

ModelConfig ConfigLoader::load_from_json(const std::string& json_path) {
    std::ifstream f(json_path);
    if (!f.is_open())
        throw std::runtime_error("ConfigLoader: cannot open " + json_path);

    nlohmann::json j;
    f >> j;

    // Multimodal / hybrid checkpoints (Qwen3.5: "Qwen3_5ForConditionalGeneration")
    // nest every language-model hyperparameter under "text_config". Legacy flat
    // checkpoints (Qwen2.5) keep them at the document root. Resolve a single "text
    // root" so the rest of the parser is layout-agnostic.
    const nlohmann::json& t =
        (j.contains("text_config") && j.at("text_config").is_object()) ? j.at("text_config") : j;

    const std::string model_type = t.value("model_type", j.value("model_type", std::string("unknown")));

    if (model_type == "deepseek_v2") return parse_dsv2(j, json_path);

    // ----- Checkpoint family ------------------------------------------------
    // GLM-4 ships under three spellings: "glm" (GLM-4-9B-Chat-hf, HF-native
    // tensor names), "glm4" (the 0414 series, HF-native + sandwich norms) and
    // "chatglm" (THUDM trust_remote_code, transformer.encoder.* tensor names).
    // Only the first two are servable here — see the rejection below.
    std::string architectures;
    if (j.contains("architectures") && j.at("architectures").is_array())
        for (const auto& a : j.at("architectures"))
            if (a.is_string()) architectures += a.get<std::string>() + ";";

    const bool is_chatglm_native =
        model_type == "chatglm" || architectures.find("ChatGLM") != std::string::npos;
    const bool is_glm = model_type == "glm" || model_type == "glm4" || is_chatglm_native ||
                        architectures.find("Glm") != std::string::npos;

    // THUDM-native checkpoints lay their decoder out as transformer.encoder.layers.N.*
    // with a FUSED query_key_value projection, an embedding under
    // transformer.embedding.word_embeddings and the head under
    // transformer.output_layer -- a different tensor namespace end to end, not a
    // prefix swap. Refuse here, where the message can still be actionable, rather
    // than failing later on a missing "model.layers.0.self_attn.q_proj.weight".
    if (is_chatglm_native)
        throw std::runtime_error(
            "ConfigLoader: " + json_path + " is a THUDM-native GLM checkpoint "
            "(model_type=\"chatglm\"), whose weights are named transformer.encoder.* with a "
            "fused query_key_value projection. This engine serves the HF-native GLM layout "
            "(model.layers.N.self_attn.{q,k,v,o}_proj + mlp.gate_up_proj). Use the \"-hf\" "
            "variant of the checkpoint (e.g. THUDM/glm-4-9b-chat-hf) or re-export it with "
            "transformers >= 4.46.");

    ModelConfig cfg{};
    cfg.moe = parse_moe(j, t, model_type);

    // Required dimensions. Four of them have a THUDM spelling; the canonical key
    // always wins, and every supported non-GLM checkpoint carries only that one,
    // so the alias lookup never fires for them and their parse is unchanged.
    auto dim = [&t, &json_path](const char* key, const char* alias) -> size_t {
        if (t.contains(key))   return t.at(key).get<size_t>();
        if (t.contains(alias)) return t.at(alias).get<size_t>();
        throw std::runtime_error("ConfigLoader: " + json_path +
                                 " is missing required field \"" + key +
                                 "\" (alias \"" + alias + "\")");
    };

    cfg.hidden_dim          = t.at("hidden_size").get<size_t>();
    cfg.num_attention_heads = t.at("num_attention_heads").get<size_t>();
    cfg.intermediate_dim    = cfg.moe.enabled() ? 0 : dim("intermediate_size", "ffn_hidden_size");
    cfg.num_layers          = dim("num_hidden_layers",   "num_layers");
    cfg.num_key_value_heads = dim("num_key_value_heads", "multi_query_group_num");
    cfg.vocab_size          = dim("vocab_size",          "padded_vocab_size");

    if (cfg.hidden_dim == 0 || (!cfg.moe.enabled() && cfg.intermediate_dim == 0) || cfg.num_layers == 0 ||
        cfg.num_attention_heads == 0 || cfg.num_key_value_heads == 0 || cfg.vocab_size == 0)
        throw std::runtime_error("ConfigLoader: " + json_path +
                                 " declares a zero-sized model dimension");
    if (cfg.num_attention_heads % cfg.num_key_value_heads != 0)
        throw std::runtime_error(
            "ConfigLoader: num_attention_heads (" + std::to_string(cfg.num_attention_heads) +
            ") is not a multiple of num_key_value_heads (" +
            std::to_string(cfg.num_key_value_heads) + "); GQA grouping would be broken");

    // head_dim: "kv_channels" is the THUDM spelling of the same quantity.
    cfg.head_dim            = t.value("head_dim",
                              t.value("kv_channels", cfg.hidden_dim / cfg.num_attention_heads));
    if (cfg.head_dim == 0)
        throw std::runtime_error("ConfigLoader: head_dim resolved to zero");

    // Trained positional range. 0 == unspecified (the runtime validator treats it
    // as unbounded rather than rejecting every context length).
    cfg.max_position_embeddings = t.value("max_position_embeddings",
                                  t.value("seq_length", size_t{0}));

    // GLM writes the same field as "layernorm_epsilon", and its value (1.5625e-07)
    // is two orders below this default -- silently defaulting it would shift every
    // norm in the model, so the alias is not cosmetic.
    cfg.rms_norm_eps        = t.value("rms_norm_eps", t.value("layernorm_epsilon", 1e-6f));
    cfg.tie_word_embeddings = j.value("tie_word_embeddings", t.value("tie_word_embeddings", false));
    cfg.attn_output_gate    = t.value("attn_output_gate", false);

    // Multimodal Qwen3.5 nests the decoder under model.language_model.*; flat
    // checkpoints keep it at model.*. Keyed on the same text_config nesting the
    // dimensions were read from, so the two always agree.
    cfg.weight_prefix = j.contains("text_config") ? "model.language_model." : "model.";

    // Qwen3.5 uses zero-centered (1+weight) RMSNorm on its plain norms (NOT the
    // gated SSM norm). Key on the text model_type so other families keep plain weight.
    cfg.norm_add_unit_offset = (model_type == "qwen3_5_text" || model_type == "qwen3_5_moe_text");

    // RoPE. Qwen3.5 wraps the parameters in a "rope_parameters" object and applies a
    // PARTIAL rotary (only head_dim * partial_rotary_factor channels are rotated).
    // Flat checkpoints expose a top-level "rope_theta" and rotate the full head.
    if (t.contains("rope_parameters") && t.at("rope_parameters").is_object()) {
        const auto& rp = t.at("rope_parameters");
        cfg.rope_theta = rp.value("rope_theta", 10000.0f);
        const float prf = rp.value("partial_rotary_factor", 1.0f);
        cfg.rotary_dim = static_cast<size_t>(static_cast<double>(cfg.head_dim) * prf);
        if (cfg.rotary_dim == 0 || cfg.rotary_dim > cfg.head_dim)
            cfg.rotary_dim = cfg.head_dim;
        if (rp.value("mrope_interleaved", false))
            std::cerr << "[ConfigLoader] WARNING: config requests interleaved M-RoPE "
                      << "(mrope_section) but the RoPE kernel applies vanilla 1D rotate_half; "
                      << "multimodal positional encoding will be WRONG.\n";
    } else {
        // Flat checkpoints. "partial_rotary_factor" sits at the (text) root for
        // GLM-4 and is absent for Llama/Qwen2.5, whose default 1.0 rotates the
        // whole head -- so this stays byte-identical for them.
        cfg.rope_theta = t.value("rope_theta", 10000.0f);
        // THUDM spelling: base 10000 scaled by "rope_ratio" (500 for the 128k
        // chat checkpoints). Only consulted when rope_theta is absent.
        if (!t.contains("rope_theta") && t.contains("rope_ratio"))
            cfg.rope_theta = 10000.0f * t.at("rope_ratio").get<float>();

        const float prf = t.value("partial_rotary_factor", 1.0f);
        cfg.rotary_dim = static_cast<size_t>(static_cast<double>(cfg.head_dim) * prf);
        if (cfg.rotary_dim == 0 || cfg.rotary_dim > cfg.head_dim)
            cfg.rotary_dim = cfg.head_dim;
        // Both pairings rotate CHANNEL PAIRS, so an odd rotary span has a lone
        // channel no kernel can place. Round down rather than silently rotating
        // one channel too many.
        cfg.rotary_dim &= ~size_t{1};
        if (cfg.rotary_dim == 0)
            throw std::runtime_error(
                "ConfigLoader: partial_rotary_factor " + std::to_string(prf) +
                " resolves to a rotary span below 2 channels for head_dim " +
                std::to_string(cfg.head_dim));
    }

    // ----- GLM-4 topology ---------------------------------------------------
    // Three deltas from the Llama/Qwen shape this engine already serves, all of
    // them config-level: the rotary pairing, the fused MLP in-projection, and
    // (0414 only) the sandwich norms. Everything else -- GQA, SwiGLU, RMSNorm,
    // separate q/k/v with bias, an untied lm_head -- is already the common path.
    if (is_glm) {
        cfg.rope_pairing      = RopePairing::Interleaved;
        cfg.mlp_fused_gate_up = true;
        cfg.has_sandwich_norms = (model_type == "glm4");
    }

    // Qwen2-family checkpoints (incl. Qwen2.5-Coder) hardcode q/k/v bias in the
    // modeling code and OMIT "attention_bias" from config.json entirely, so for
    // model_type "qwen2" the key's absence means true, not false. Qwen3/Qwen3.5
    // dropped the bias (and added q_norm/k_norm instead), so they set it false.
    // GLM-4 always carries q/k/v bias (and never an o_proj one); its THUDM
    // spelling of the flag is "add_qkv_bias".
    cfg.has_qkv_bias = t.value("attention_bias",
                       t.value("add_qkv_bias", model_type == "qwen2" || is_glm));

    // q_norm/k_norm (per-head RMSNorm before RoPE) ships with the Qwen3 family.
    // This is a config-level heuristic; the weight binder makes the authoritative
    // decision by probing for the q_norm tensor and may override this flag.
    cfg.has_qk_norm = (model_type.rfind("qwen3", 0) == 0);

    // ----- Hybrid layer topology (Qwen3.5: interleaved linear-attention + full) ----
    // "layer_types" enumerates each layer as "linear_attention" or "full_attention".
    // Absent => legacy uniform full-attention; layer_types stays empty and downstream
    // treats every layer as AttnKind::Full.
    cfg.full_attention_interval = t.value("full_attention_interval", 0);
    if (t.contains("layer_types") && t.at("layer_types").is_array()) {
        cfg.layer_types.reserve(cfg.num_layers);
        for (const auto& lt : t.at("layer_types")) {
            const std::string s = lt.get<std::string>();
            cfg.layer_types.push_back(s == "full_attention" ? AttnKind::Full : AttnKind::Linear);
        }
        if (cfg.layer_types.size() != cfg.num_layers)
            throw std::runtime_error(
                "ConfigLoader: layer_types length (" + std::to_string(cfg.layer_types.size()) +
                ") != num_hidden_layers (" + std::to_string(cfg.num_layers) + ")");
    }

    // Linear-attention (SSM) block geometry. Only consulted for AttnKind::Linear
    // layers; defaults are harmless for pure-Full models.
    cfg.linear.num_key_heads   = t.value("linear_num_key_heads",   size_t{0});
    cfg.linear.num_value_heads = t.value("linear_num_value_heads", size_t{0});
    cfg.linear.key_head_dim    = t.value("linear_key_head_dim",    size_t{0});
    cfg.linear.value_head_dim  = t.value("linear_value_head_dim",  size_t{0});
    cfg.linear.conv_kernel_dim = t.value("linear_conv_kernel_dim", size_t{0});

    // RoPE frequency rescaling. The "llama3" wavelength-band rescaling IS honored
    // by the RoPE kernels (apply_rope_scaling, gated by cfg.rope_scaling_type).
    // Other schemes (YaRN / linear) are not yet implemented, so warn loudly for
    // those -- their angles coincide at pos=0 but diverge for every later position.
    if (t.contains("rope_scaling") && !t.at("rope_scaling").is_null()) {
        const auto& rs = t.at("rope_scaling");
        const std::string rope_type =
            rs.value("rope_type", rs.value("type", "unknown"));
        if (rope_type == "llama3") {
            cfg.rope_scaling_type      = 1;
            cfg.rope_scaling_factor    = rs.value("factor", 8.0f);
            cfg.rope_low_freq_factor   = rs.value("low_freq_factor", 1.0f);
            cfg.rope_high_freq_factor  = rs.value("high_freq_factor", 4.0f);
            cfg.rope_orig_max_pos =
                static_cast<float>(rs.value("original_max_position_embeddings", 8192));
        } else {
            std::cerr << "[ConfigLoader] WARNING: config declares rope_scaling (rope_type=\""
                      << rope_type << "\") which is NOT implemented (only \"llama3\" is); "
                      << "the RoPE kernel falls back to vanilla rotate_half, WRONG for pos >= 1.\n";
        }
    }

    // The decode attention kernel attends over the full causal prefix.
    if (t.value("use_sliding_window", false))
        throw std::runtime_error(
            "ConfigLoader: use_sliding_window=true is not supported by the attention kernel.");

    // ----- Quantization -----------------------------------------------------------
    // Two manifest schemas are supported:
    //   (a) flat: quantization_config.{quant_method,bits,group_size}   (AWQ / GPTQ / NM-FP8)
    //   (b) compressed-tensors "pack-quantized": the real bit width / group size live
    //       inside config_groups.<group>.weights.{num_bits,group_size,symmetric}.
    if (j.contains("quantization_config")) {
        const auto& qc = j.at("quantization_config");
        const std::string method =
            qc.value("quant_type", qc.value("quant_method", std::string("none")));
        const std::string format = qc.value("format", std::string());

        if (format == "pack-quantized" && qc.contains("config_groups") &&
            qc.at("config_groups").is_object() && !qc.at("config_groups").empty()) {
            // (b) compressed-tensors PACK-quantized int4. Read the first config
            // group's weight spec — every Linear target in this checkpoint shares one
            // group. Only "pack-quantized" routes here; other compressed-tensors
            // formats (e.g. FP8 "naive-quantized", whose weights carry null group_size
            // and type "float") deliberately fall through to the flat legacy path
            // below so the existing ROWWISE_FP8 routing is preserved byte-for-byte.
            const auto& weights = qc.at("config_groups").begin().value().at("weights");
            // null-safe: a present-but-null field must behave like a missing one.
            auto int_or = [](const nlohmann::json& o, const char* k, int d) {
                auto it = o.find(k);
                return (it != o.end() && it->is_number_integer()) ? it->get<int>() : d;
            };
            cfg.quant_bits       = int_or(weights, "num_bits", 4);
            cfg.quant_group_size = int_or(weights, "group_size", 128);
            cfg.quant_method     = method.empty() ? "compressed-tensors" : method;

            const bool symmetric = weights.value("symmetric", true);
            if (!symmetric)
                throw std::runtime_error(
                    "ConfigLoader: asymmetric compressed-tensors pack-quant is not supported "
                    "(only symmetric int4 weight_packed/weight_scale).");
            if (cfg.quant_bits != 4)
                throw std::runtime_error(
                    "ConfigLoader: compressed-tensors pack-quant expected num_bits=4, got " +
                    std::to_string(cfg.quant_bits));

            cfg.quant_strategy = QuantStrategy::COMPRESSED_TENSORS_INT4;
        } else {
            // (a) flat manifest — legacy path.
            cfg.quant_bits       = qc.value("bits", 16);
            cfg.quant_group_size = qc.value("group_size", 128);
            cfg.quant_strategy   = resolve_quant_strategy(method, cfg.quant_bits);
            cfg.quant_method     = method; // kept for VRAMArena weight-routing (memory_pool.cpp)
            // E8W5's 128-weight group is a property of the bit layout, so a checkpoint
            // claiming anything else is malformed rather than merely unusual: the kernel
            // indexes scales as q >> 2 off a 4-uint4-per-group assumption.
            if (cfg.quant_strategy == QuantStrategy::E8W5_LATTICE &&
                cfg.quant_group_size != 128)
                throw std::runtime_error(
                    "ConfigLoader: e8w5 requires group_size=128, got " +
                    std::to_string(cfg.quant_group_size));
        }
    } else {
        cfg.quant_bits       = 16;
        cfg.quant_group_size = 128;
        cfg.quant_strategy   = QuantStrategy::NONE;
        cfg.quant_method     = "none";
    }

    return cfg;
}

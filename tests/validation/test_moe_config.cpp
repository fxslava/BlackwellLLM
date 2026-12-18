// CPU-only. Keep sparse geometry testable even while generation is disabled.
#include "blackwell/runtime_config.h"
#include "safetensors.h"
#include <gtest/gtest.h>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>

namespace {

// One complete hybrid cycle. No dense intermediate_size is present.
constexpr char kConfig[] = R"({
  "model_type":"qwen3_5_moe",
  "architectures":["Qwen3_5MoeForConditionalGeneration"],
  "text_config":{
    "model_type":"qwen3_5_moe_text", "dtype":"bfloat16", "hidden_act":"silu",
    "hidden_size":2048, "vocab_size":248320, "num_hidden_layers":4,
    "num_experts":256, "num_experts_per_tok":8,
    "moe_intermediate_size":512, "shared_expert_intermediate_size":768,
    "num_attention_heads":16, "num_key_value_heads":2, "head_dim":256,
    "attn_output_gate":true, "full_attention_interval":4,
    "layer_types":["linear_attention","linear_attention","linear_attention","full_attention"],
    "linear_num_key_heads":16, "linear_num_value_heads":32,
    "linear_key_head_dim":128, "linear_value_head_dim":128, "linear_conv_kernel_dim":4,
    "rope_parameters":{"partial_rotary_factor":0.25, "rope_theta":10000000}
  }
})";

class MoEConfig : public ::testing::Test {
protected:
    std::filesystem::path path = std::filesystem::temp_directory_path() /
        ("blackwell_moe_" + std::to_string(std::random_device{}()) + ".json");

    void TearDown() override {
        std::filesystem::remove(path);
        std::filesystem::remove(std::filesystem::path(path).replace_extension(".safetensors"));
    }

    ModelConfig parse(const std::string& body = kConfig) const {
        std::ofstream out(path);
        out.exceptions(std::ios::failbit | std::ios::badbit);
        out << body;
        out.close();
        return ConfigLoader::load_from_json(path.string());
    }

    void reject(const std::string& from, const std::string& to) const {
        SCOPED_TRACE(from + " => " + to);
        std::string body(kConfig);
        const auto pos = body.find(from);
        ASSERT_NE(pos, std::string::npos);
        body.replace(pos, from.size(), to);
        EXPECT_THROW(parse(body), std::runtime_error);
    }
};

TEST_F(MoEConfig, DeepseekLiteRequiresTensorwiseManifestAndGreedyRouting) {
    const auto dir = path;
    ASSERT_TRUE(std::filesystem::create_directory(dir));
    path /= "config.json";
    const auto manifest = dir / "runtime_fp8.json";
    struct Cleanup {
        std::filesystem::path cfg, manifest, dir;
        ~Cleanup() {
            std::error_code ec;
            for (const auto& p : {cfg, manifest, dir}) std::filesystem::remove(p, ec);
        }
    } cleanup{path, manifest, dir};
    std::string body = R"({
        "model_type":"deepseek_v2","architectures":["DeepseekV2ForCausalLM"],
        "vocab_size":102400,"hidden_size":2048,"intermediate_size":10944,
        "num_hidden_layers":27,"num_attention_heads":16,"num_key_value_heads":16,
        "kv_lora_rank":512,"q_lora_rank":null,"qk_nope_head_dim":128,
        "qk_rope_head_dim":64,"v_head_dim":128,"rope_theta":10000,
        "attention_bias":false,"rms_norm_eps":1e-6,"tie_word_embeddings":false,
        "torch_dtype":"bfloat16","hidden_act":"silu","max_position_embeddings":163840,
        "rope_scaling":{"type":"yarn","factor":40,"original_max_position_embeddings":4096,
                        "mscale":0.707,"mscale_all_dim":0.707,"beta_fast":32,"beta_slow":1},
        "bos_token_id":100000,"eos_token_id":100001,"n_routed_experts":64,
        "n_shared_experts":2,"moe_intermediate_size":1408,"num_experts_per_tok":6,
        "first_k_dense_replace":1,"moe_layer_freq":1,"n_group":1,"topk_group":1,
        "scoring_func":"softmax","topk_method":"greedy","routed_scaling_factor":1.0,
        "norm_topk_prob":false
    })";
    EXPECT_THROW(parse(body), std::runtime_error);
    std::ofstream(manifest) << R"({"format":"routed_e4m3fn_tensorwise",
        "quantized_tensors":4992,"tensor_bytes":17018137088})";
    const auto model = parse(body);
    EXPECT_EQ(model.moe.layout, ModelConfig::MoeConfig::Layout::SplitE4M3Tensorwise);
    EXPECT_EQ(model.moe.dense_prefix, 1u);
    EXPECT_EQ(model.moe.shared_intermediate_dim, 2816u);
    EXPECT_FALSE(model.moe.normalize_topk);
    EXPECT_FALSE(model.moe.gated_shared);
    EXPECT_EQ(model.head_dim, 192u);
    EXPECT_EQ(model.rotary_dim, 64u);
    EXPECT_EQ(model.mla.kv_rank, 512u);
    EXPECT_EQ(model.mla.yarn_factor, 40);
    EXPECT_THROW(blackwell::build_and_validate_runtime(
        model, blackwell::derive_capabilities(model), blackwell::InferenceConfig{}), std::runtime_error);
    body.replace(body.rfind("false"), 5, "true");
    EXPECT_THROW(parse(body), std::runtime_error);
}

TEST_F(MoEConfig, ParsesHybridGeometryWithoutDenseWidth) {
    const auto model = parse();
    ASSERT_TRUE(model.moe.enabled());
    EXPECT_EQ(model.moe.num_experts, 256u);
    EXPECT_EQ(model.moe.top_k, 8u);
    EXPECT_EQ(model.moe.intermediate_dim, 512u);
    EXPECT_EQ(model.moe.shared_intermediate_dim, 768u);
    EXPECT_EQ(model.intermediate_dim, 0u);
    EXPECT_TRUE(model.norm_add_unit_offset);
    EXPECT_TRUE(model.has_qk_norm);
    EXPECT_EQ(model.quant_strategy, QuantStrategy::NONE);
    EXPECT_EQ(model.weight_prefix, "model.language_model.");
    EXPECT_EQ(model.rotary_dim, 64u);
    EXPECT_EQ(model.num_attention_heads * model.head_dim, 4096u);
    const auto caps = blackwell::derive_capabilities(model);
    EXPECT_EQ(caps.num_linear_attention_layers, 3);
    EXPECT_EQ(caps.num_full_attention_layers, 1);
}

TEST_F(MoEConfig, RejectsInvalidRoutingAndSizes) {
    reject(R"("num_experts":256)", R"("num_experts":0)");
    reject(R"("num_experts_per_tok":8)", R"("num_experts_per_tok":257)");
    reject(R"("num_experts_per_tok":8)", R"("num_experts_per_tok":0)");
    reject(R"("num_experts_per_tok":8)", R"("num_experts_per_tok":1.5)");
    reject(R"("moe_intermediate_size":512)", R"("moe_intermediate_size":-1)");
    reject(R"("moe_intermediate_size":512)", R"("moe_intermediate_size":2147483647)");
    reject(R"("shared_expert_intermediate_size":768,)", "");
    reject(R"("hidden_size":2048)", R"("hidden_size":18446744073709551615)");
}

TEST_F(MoEConfig, RejectsUnsupportedSchemaOrAttention) {
    reject("qwen3_5_moe_text", "unknown_sparse");
    reject("Qwen3_5MoeForConditionalGeneration", "UnknownForCausalLM");
    reject("bfloat16", "float16");
    reject("silu", "relu");
    reject(R"("text_config":)", R"("quantization_config":{"quant_method":"awq","bits":4},"text_config":)");
    reject("linear_attention", "unknown_attention");
    reject("linear_attention", "full_attention");
    reject(R"("num_hidden_layers":4)", R"("num_hidden_layers":5)");
    reject(R"("linear_num_value_heads":32)", R"("linear_num_value_heads":31)");
    reject(R"("linear_num_key_heads":16)", R"("linear_num_key_heads":0)");
    reject(R"("linear_value_head_dim":128)", R"("linear_value_head_dim":64)");
}

TEST_F(MoEConfig, RefusesDenseRuntimeBeforeOpeningShards) {
    const auto model = parse();
    EXPECT_THROW(blackwell::build_and_validate_runtime(
        model, blackwell::derive_capabilities(model), blackwell::InferenceConfig{}), std::runtime_error);
}

TEST_F(MoEConfig, DenseDefaultsRemainIndependent) {
    const auto dense = parse(R"({
        "model_type":"qwen2", "hidden_size":256, "intermediate_size":512,
        "num_experts":0, "n_routed_experts":null, "num_local_experts":null,
        "num_hidden_layers":1, "num_attention_heads":4, "num_key_value_heads":2,
        "vocab_size":1024
    })");
    EXPECT_FALSE(dense.moe.enabled());
    EXPECT_EQ(dense.intermediate_dim, 512u);
    EXPECT_FALSE(dense.norm_add_unit_offset);
}

TEST_F(MoEConfig, SparseIndexOnlyOpensRequiredShards) {
    // Missing layers are allowed only outside the explicit projection set.
    const auto shard = std::filesystem::path(path).replace_extension(".safetensors");
    const auto name = shard.filename().string();
    const std::string header = R"({"gate":{"dtype":"BF16","shape":[1,1],"data_offsets":[0,2]},
                                  "extra":{"dtype":"BF16","shape":[1],"data_offsets":[2,4]}})";
    const uint64_t size = header.size();
    std::ofstream(shard, std::ios::binary).write(reinterpret_cast<const char*>(&size), 8)
        .write(header.data(), size).write("abcd", 4);
    std::ofstream(path) << R"({"weight_map":{"gate":")" << name
                        << R"(","absent":")" << name
                        << R"(","partial":"gate.safetensors.part","later":"missing.safetensors"}})";
    const SafetensorsLoader selected(path.string(), {"gate"});
    EXPECT_EQ(selected.get_tensor("gate").byte_size, 2u);
    EXPECT_FALSE(selected.has_tensor("extra"));
    EXPECT_THROW(SafetensorsLoader(path.string(), {}), std::invalid_argument);
    for (const char* bad : {"absent", "partial", "later", "unknown"}) {
        SCOPED_TRACE(bad);
        EXPECT_THROW(SafetensorsLoader(path.string(), {bad}), std::runtime_error);
    }
}

} // namespace

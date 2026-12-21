// CPU-only. Keep sparse geometry testable even while generation is disabled.
#include "blackwell/runtime_config.h"
#include "safetensors.h"
#include "moe_storage.h"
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
    reject("qwen3_5_moe", "qwen4_moe");
    reject("qwen3_5_moe_text", "qwen4_moe_text");
    reject("Qwen3_5MoeForConditionalGeneration", "Qwen4MoeForConditionalGeneration");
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

TEST_F(MoEConfig, JointRangesRejectCrossLayerAndResidentAliases) {
    auto cfg = parse();
    cfg.num_layers = 2;
    cfg.hidden_dim = cfg.moe.intermediate_dim = cfg.moe.num_experts = 1;
    cfg.weight_prefix.clear();
    const auto shard = std::filesystem::path(path).replace_extension(".safetensors");
    const auto name = shard.filename().string();
    std::ofstream(path) << R"({"weight_map":{"resident":")" << name << R"("}})";
    const auto check = [&](int gate, int resident) {
        const std::string header =
            R"({"layers.0.mlp.experts.gate_up_proj":{"dtype":"BF16","shape":[1,2,1],"data_offsets":[0,4]},)"
            R"("layers.0.mlp.experts.down_proj":{"dtype":"BF16","shape":[1,1,1],"data_offsets":[4,6]},)"
            R"("layers.1.mlp.experts.gate_up_proj":{"dtype":"BF16","shape":[1,2,1],"data_offsets":[)"
            + std::to_string(gate) + "," + std::to_string(gate + 4) + "]},"
            R"("layers.1.mlp.experts.down_proj":{"dtype":"BF16","shape":[1,1,1],"data_offsets":[10,12]},)"
            R"("resident":{"dtype":"BF16","shape":[1],"data_offsets":[)"
            + std::to_string(resident) + "," + std::to_string(resident + 2) + "]}}";
        const uint64_t size = header.size();
        std::ofstream(shard, std::ios::binary).write(reinterpret_cast<const char*>(&size), 8)
            .write(header.data(), size).write("abcdefghijklmn", 14);
        SafetensorsLoader selected(path.string(), {"resident"});
        blackwell::moe::ExpertCache::validate(cfg, SafetensorsLoader(shard.string()), &selected);
    };
    EXPECT_NO_THROW(check(6, 12)); // exact adjacency
    EXPECT_THROW(check(4, 12), std::runtime_error);
    EXPECT_THROW(check(6, 8), std::runtime_error);
    EXPECT_THROW(check(6, 13), std::runtime_error); // past EOF
}

} // namespace

#ifdef BLACKWELL_Q4_DRAFTS
#include "q4_decoder.h"

namespace {
TEST(Q4CpuDecoder, BudgetsExclusiveRecordsAndDisjointStreams) {
    constexpr size_t MiB = 1ull << 20;
    blackwell::qwen4::PrefixBudget b{16, 2048, 32, 16, 7*MiB, MiB,
                                    MiB, MiB, MiB, MiB, MiB, MiB, 273*MiB, 12288*MiB};
    const auto plan = plan_prefix(b);
    EXPECT_EQ(plan.slots, 12u); // 96 MiB device pool
    EXPECT_EQ(plan.mix_bytes, MiB);
    EXPECT_EQ(plan.device_bytes, 102*MiB);
    EXPECT_EQ(plan.pinned_bytes, 16*MiB);
    auto real = b;
    real.packed_bytes = 1572864;
    real.scale_bytes = 196632;
    EXPECT_EQ(plan_prefix(real).pinned_bytes, 2u * 1769504);
    EXPECT_THROW(plan_prefix(b,true),std::invalid_argument); // pinned budget
    real.records = 10240;
    real.requested_slots = 1024;
    real.ram_budget = 32768*MiB;
    const auto async = plan_prefix(real,true);
    EXPECT_EQ(async.slots,1024u);
    EXPECT_EQ(async.pinned_bytes,16u*1769504);
    real.free_vram = async.device_bytes + 1536*MiB - 1;
    EXPECT_THROW(plan_prefix(real,true),std::runtime_error);
    real.requested_slots = blackwell::moe::ExpertCache::kMaxMigrationSlots+1;
    EXPECT_THROW(plan_prefix(real,true),std::invalid_argument);
    EXPECT_EQ(plan.peak_host_bytes, b.ram_budget);
    b.free_vram = (1536 + 6 + 8)*MiB;
    EXPECT_EQ(plan_prefix(b).slots, 1u);
    --b.free_vram;
    EXPECT_THROW(plan_prefix(b), std::runtime_error);
    b.free_vram = 0;
    EXPECT_THROW(plan_prefix(b), std::runtime_error);
    b.free_vram = 12288*MiB;
    ++b.host_other;
    EXPECT_THROW(plan_prefix(b), std::runtime_error);
    --b.host_other;
    b.resident = 9216*MiB;
    EXPECT_THROW(plan_prefix(b), std::runtime_error);
    b.resident = MiB;
    b.requested_slots = 17;
    EXPECT_THROW(plan_prefix(b), std::invalid_argument);
    b.requested_slots = 1;
    b.rows = (std::numeric_limits<size_t>::max)();
    EXPECT_THROW(plan_prefix(b), std::overflow_error);
    b.rows = 16;
    b.scale_bytes = (std::numeric_limits<size_t>::max)();
    EXPECT_THROW(plan_prefix(b), std::overflow_error);
}

TEST(Q4CpuDecoder, CancelRollbackRetryAndReset) {
    blackwell::qwen4::PrefixCursor cursor(4, 2);
    cursor.begin(3);
    cursor.finish_layer(0);
    EXPECT_EQ(cursor.position(), 0u);
    cursor.finish_layer(1);
    EXPECT_THROW(cursor.begin(2), std::out_of_range);
    cursor.begin(1);
    EXPECT_THROW(cursor.begin(1), std::logic_error);
    EXPECT_THROW(cursor.finish_layer(1), std::logic_error);
    cursor.finish_layer(0);
    cursor.cancel();
    EXPECT_EQ(cursor.position(), 3u);
    EXPECT_THROW(cursor.finish_layer(1), std::logic_error);
    cursor.begin(1);
    cursor.finish_layer(0);
    cursor.finish_layer(1);
    EXPECT_EQ(cursor.position(), 4u);
    cursor.reset();
    cursor.begin(4);
    cursor.finish_layer(0);
    cursor.reset();
    EXPECT_EQ(cursor.position(), 0u);
    EXPECT_NO_THROW(cursor.begin(4));
}
} // namespace
#endif

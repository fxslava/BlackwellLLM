#include "blackwell/inference_session.h"
#ifdef BLACKWELL_Q4_DRAFTS
#include "core/q4_tuning.h"
#include "core/q4_weights.h"
#endif
#include <gtest/gtest.h>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <type_traits>

namespace {
using namespace blackwell;

static_assert(!std::is_copy_constructible_v<InferenceSession>);
static_assert(std::is_nothrow_move_constructible_v<InferenceSession>);

class InferenceChat : public testing::Test {
protected:
    std::filesystem::path dir = std::filesystem::temp_directory_path() /
        ("blackwell chat " + std::to_string(std::random_device{}()));
    ChatOptions options;
    bool created = false;

    void SetUp() override {
        created = std::filesystem::create_directory(dir);
        ASSERT_TRUE(created);
        options.model_dir = dir.string();
    }
    void TearDown() override {
        if (created) {
            std::filesystem::remove(dir / "config.json");
            std::filesystem::remove(dir);
        }
    }
    void write(const std::string& text) {
        std::ofstream file(dir / "config.json");
        file.exceptions(std::ios::failbit | std::ios::badbit);
        file << text;
        file.close();
    }

    void write_qwen35(bool moe) {
        const std::string prefix = moe ? R"({"model_type":"qwen3_5_moe","text_config":{
            "model_type":"qwen3_5_moe_text","dtype":"bfloat16","hidden_act":"silu",
            "attn_output_gate":true,"num_experts":256,"num_experts_per_tok":8,
            "moe_intermediate_size":512,"shared_expert_intermediate_size":768,)"
          : R"({"model_type":"qwen3_5","text_config":{
            "model_type":"qwen3_5_text","intermediate_size":8192,)";
        write(prefix + R"("vocab_size":248320,"max_position_embeddings":4096,
            "hidden_size":2048,"num_hidden_layers":4,"full_attention_interval":4,
            "num_attention_heads":16,"num_key_value_heads":4,"head_dim":256,
            "layer_types":["linear_attention","linear_attention","linear_attention","full_attention"],
            "linear_num_key_heads":16,"linear_num_value_heads":32,"linear_key_head_dim":128,
            "linear_value_head_dim":128,"linear_conv_kernel_dim":4}})");
    }
};

TEST_F(InferenceChat, SparseQwen35IsInspectableButCannotUseDenseChat) {
    write_qwen35(true);
    const auto model = inspect_model(options.model_dir);
    EXPECT_EQ(model.architecture,"qwen3_5_moe_text");
    EXPECT_FALSE(model.qwen4);
    EXPECT_FALSE(model.available);
    EXPECT_EQ(model.capabilities.num_linear_attention_layers,3);
    EXPECT_THROW(resolve_chat(options),std::runtime_error);
}

TEST_F(InferenceChat, ResolvesExplicitDenseHybridWithoutOpeningWeights) {
    write_qwen35(false);
    auto effective = resolve_chat(options);
    ASSERT_TRUE(effective.dense);
    EXPECT_FALSE(effective.q4);
    EXPECT_EQ(effective.model.architecture,"qwen3_5_text");
    EXPECT_EQ(effective.model.capabilities.num_linear_attention_layers,3);
    EXPECT_EQ(effective.max_context_length,4096u);
    EXPECT_EQ(effective.temperature,0.f);
    EXPECT_EQ(effective.top_p,1.f);
    EXPECT_EQ(effective.max_new_tokens,64u);
    options.request.max_context_length = 512;
    options.system_prompt = "custom";
    options.overrides.batched_gemm_threshold = 7;
    options.overrides.num_gpu_layers = 100;
    options.execution = Execution::gpu;
    effective = resolve_chat(options);
    EXPECT_EQ(effective.max_context_length,512u);
    EXPECT_EQ(effective.system_prompt,options.system_prompt);
    EXPECT_EQ(effective.dense->batched_gemm_threshold,7u);
    EXPECT_EQ(effective.dense->num_gpu_layers,4u);
    EXPECT_NE(describe(effective).find("context=512"),std::string::npos);
    options.q4.kv = KvStorage::gpu;
    EXPECT_THROW(resolve_chat(options),std::invalid_argument);
    options.q4 = {};
    options.q4.batched_prefill = true;
    EXPECT_THROW(resolve_chat(options),std::invalid_argument);
    options.q4 = {};
    options.execution = Execution::dynamic;
    EXPECT_THROW(resolve_chat(options),std::invalid_argument);
    options.execution.reset();
    options.autotune = false;
    EXPECT_THROW(resolve_chat(options),std::invalid_argument);
    options.autotune = true;
    options.request.max_context_length = 4097;
    EXPECT_THROW(resolve_chat(options),std::invalid_argument);
    options.request.max_context_length = options.max_new_tokens;
    EXPECT_THROW(resolve_chat(options),std::invalid_argument);
}

TEST_F(InferenceChat, InvalidRequestsFailBeforeModelInitialization) {
    EXPECT_THROW((void)InferenceSession{options},std::runtime_error);
    for (const auto* body : {"{", R"({"model_type":"unknown"})", R"({"model_type":"qwen4_moe"})"}) {
        write(body);
        EXPECT_THROW(inspect_model(options.model_dir),std::invalid_argument);
    }
    std::filesystem::remove(dir / "config.json");
    auto bad = options;
    bad.request.temperature = (std::numeric_limits<float>::quiet_NaN)();
    EXPECT_THROW(resolve_chat(bad),std::invalid_argument);
    bad = options;
    bad.request.top_p = 0;
    EXPECT_THROW(resolve_chat(bad),std::invalid_argument);
    bad = options;
    bad.request.max_batch_size = 2;
    EXPECT_THROW(resolve_chat(bad),std::invalid_argument);
    bad = options;
    bad.request.require_branching = true;
    EXPECT_THROW(resolve_chat(bad),std::invalid_argument);
}

std::string q4_metadata() {
    // All topology and quantization fields are synthetic. No tokenizer,
    // safetensor index, device query or model storage is needed.
    std::string config = R"({"model_type":"qwen4_moe","architectures":["Qwen4MoeForConditionalGeneration"],
      "text_config":{"model_type":"qwen4_moe_text","dtype":"bfloat16","hidden_size":2048,
      "num_hidden_layers":40,"vocab_size":248320,"hidden_act":"silu","num_attention_heads":16,
      "num_key_value_heads":2,"head_dim":256,"full_attention_interval":4,"attention_bias":false,
      "tie_word_embeddings":false,"indexer_n_heads":4,"indexer_kv_heads":1,"indexer_head_dim":128,
      "indexer_budget":2048,"indexer_compress_ratio":4,"output_gate_type":"sigmoid",
      "linear_num_key_heads":16,"linear_num_value_heads":32,"linear_key_head_dim":128,
      "linear_value_head_dim":128,"linear_conv_kernel_dim":4,"num_experts":256,
      "num_experts_per_tok":8,"moe_intermediate_size":512,"shared_expert_intermediate_size":512,
      "hc_count":4,"hc_lowrank":256,"heads_per_ngram":8,"ngram_size":3,"split_ngram_parts":128,
      "ngram_vocab_size_base":10000000,"ple_embed_dim":2048,"ple_conv_kernel_size":4,
      "ple_layer_ids":[2],"partial_rotary_factor":0.25,"rms_norm_eps":1e-6,
      "max_position_embeddings":4096,"rope_parameters":{"rope_theta":10000000,
      "partial_rotary_factor":0.25,"rope_type":"default"},"layer_types":[)";
    for (int i=0; i<10; ++i) {
        if (i) config += ",";
        config += R"("linear_attention","linear_attention","linear_attention","full_attention")";
    }
    config += R"(]},"quantization_config":{"quant_method":"modelopt","quant_algo":"MIXED_PRECISION",
      "quantized_layers":{"model.language_model.layers.1.ple.ple_embedding.ngram_embedding":{"quant_algo":"FP8"})";
    for (int i=0; i<40; ++i)
        config += R"(,"model.language_model.layers.)" + std::to_string(i) +
                  R"(.mlp.experts":{"quant_algo":"NVFP4","group_size":16})";
    config += "}}}";
    return config;
}

TEST_F(InferenceChat, RecognizesOnlySupportedQ4LayoutAndGuardsDraftAdmission) {
    const auto config=q4_metadata();
    write(config);
    const auto model = inspect_model(options.model_dir);
    EXPECT_TRUE(model.qwen4);
    EXPECT_EQ(model.context_limit,4096u);
    EXPECT_EQ(model.capabilities.num_full_attention_layers,10);
#ifdef BLACKWELL_Q4_DRAFTS
    EXPECT_TRUE(model.available);
    auto reject = [&](ChatOptions o) { EXPECT_THROW(resolve_chat(o),std::invalid_argument); };
    auto bad = options;
    bad.request.max_context_length = 4097;
    reject(bad);
    bad = options;
    bad.q4.kv = KvStorage::ram_int8;
    bad.preference = Preference::quality;
    reject(bad);
    bad.preference = Preference::balanced;
    bad.q4.arithmetic = ArithmeticMode::ordered;
    reject(bad);
    bad = options;
    bad.execution = Execution::gpu;
    bad.q4.teams = 1;
    reject(bad);
    bad = options;
    bad.q4.chunk = 65;
    reject(bad);
    bad.q4.batched_prefill = true;
    bad.q4.chunk = 8;
    reject(bad); // CPU-first
    bad.execution = Execution::gpu;
    for (size_t chunk : {1u,9u,64u}) {
        bad.q4.chunk = chunk;
        reject(bad);
    }
    bad.q4.chunk = 8;
    bad.q4.kv = KvStorage::legacy;
    reject(bad);
    bad = options;
    bad.execution = Execution::gpu;
    bad.pinned_bytes = 1;
    reject(bad);
#else
    EXPECT_FALSE(model.available);
    EXPECT_THROW((void)InferenceSession{options},std::invalid_argument);
#endif
    for (const auto* key : {"indexer_budget", "num_key_value_heads", "group_size"}) {
        auto wrong = config;
        const auto pos = wrong.find(':',wrong.find(key));
        ASSERT_NE(pos,std::string::npos);
        wrong[pos+1] = '9';
        write(wrong);
        EXPECT_THROW(inspect_model(options.model_dir),std::invalid_argument) << key;
    }
}

TEST_F(InferenceChat, DenseRejectsEvenAutomaticQ4Options) {
    write_qwen35(false);
    options.q4.prefill_mode = PrefillMode::automatic;
    EXPECT_THROW(resolve_chat(options),std::invalid_argument);
    options.q4 = {};
    options.q4.prefill_width = 1;
    EXPECT_THROW(resolve_chat(options),std::invalid_argument);
    options.q4 = {};
    options.q4.residency = ExpertResidency::automatic;
    EXPECT_THROW(resolve_chat(options),std::invalid_argument);
    options.q4 = {};
    options.q4.transfer = ExpertTransfer::automatic;
    EXPECT_THROW(resolve_chat(options),std::invalid_argument);
    options.q4 = {};
    options.q4.attention_backend = AttentionBackend::automatic;
    EXPECT_THROW(resolve_chat(options),std::invalid_argument);
    options.q4 = {};
    options.q4.diagnostics = true;
    EXPECT_THROW(resolve_chat(options),std::invalid_argument);
}

#ifdef BLACKWELL_Q4_DRAFTS
TEST_F(InferenceChat, RejectsInconsistentWidePlansBeforeDeviceAdmission) {
    write(q4_metadata());
    options.execution=Execution::gpu;
    options.q4.prefill_mode=PrefillMode::wide;
    auto reject = [](ChatOptions bad) { EXPECT_THROW(resolve_chat(bad),std::invalid_argument); };
    for (size_t w : {0u,1u,8u,1025u}) {
        auto bad=options;
        bad.q4.prefill_width=w;
        reject(bad);
    }
    for (auto kv : {KvStorage::legacy,KvStorage::gpu_int8,KvStorage::ram_int8}) {
        auto bad=options;
        bad.q4.kv=kv;
        reject(bad);
    }
    auto bad=options;
    bad.q4.dynamic_budget=true;
    reject(bad);
    bad.q4.dynamic_budget=false;
    bad.q4.kv_slots=1;
    reject(bad);
    bad=options;
    bad.execution=Execution::cpu_first;
    reject(bad);
    bad.execution=Execution::dynamic;
    reject(bad);
    bad=options;
    bad.q4.batched_prefill=true;
    reject(bad);
    bad=options;
    bad.q4.prefill_mode=PrefillMode::serial;
    bad.q4.prefill_width=2;
    reject(bad);
    bad.q4.prefill_mode=PrefillMode::small_batch;
    bad.q4.prefill_width=9;
    reject(bad);
    bad=options;
    bad.q4.transfer=static_cast<ExpertTransfer>(99);
    reject(bad);
    bad=options;
    bad.q4.residency=static_cast<ExpertResidency>(99);
    reject(bad);
    bad=options;
    bad.q4.prefill_mode=static_cast<PrefillMode>(99);
    reject(bad);
    for (auto transfer : {ExpertTransfer::late,ExpertTransfer::eager}) {
        bad=options;
        bad.q4.transfer=transfer;
        bad.q4.residency=ExpertResidency::exclusive;
        reject(bad);
        bad.q4.residency=ExpertResidency::replicated;
        bad.q4.slots=512;
        reject(bad);
        bad.q4.slots=513;
        bad.q4.chunk=8;
        reject(bad);
        bad.q4.prefill_mode=PrefillMode::small_batch;
        reject(bad);
    }
}

using Q4WideChat = InferenceChat;
TEST_F(Q4WideChat, ExplicitTensorOnlyAndOrderedOverflow) {
    write(q4_metadata());
    options.execution=Execution::gpu;
    options.q4.slots=16;
    options.q4.prefill_mode=PrefillMode::wide;
    options.q4.kv=KvStorage::ram;
    using A = AttentionBackend;
    for (auto selection : {A::automatic,A::reference,A::simt,A::tensor_core}) {
        options.q4.attention_backend=selection;
        const auto config=resolve_chat(options);
        ASSERT_TRUE(config.q4);
        EXPECT_EQ(config.q4->tensor,selection==A::tensor_core);
        EXPECT_EQ(config.q4->attention_backend,selection==A::automatic ? A::reference : selection);
        EXPECT_NE(describe(config).find("overflow_attention=reference"),std::string::npos);
    }
    options.q4.attention_backend=static_cast<A>(99);
    EXPECT_THROW(resolve_chat(options),std::invalid_argument);
    options.q4.tensor=true;
    options.q4.attention_backend=A::reference;
    EXPECT_THROW(resolve_chat(options),std::invalid_argument);
    options.q4.attention_backend.reset();
    EXPECT_TRUE(resolve_chat(options).q4->tensor);
    options.q4.kv=KvStorage::gpu;
    options.q4.prefill_mode=PrefillMode::serial;
    EXPECT_THROW(resolve_chat(options),std::invalid_argument);
}

TEST_F(Q4WideChat, AutomaticFallbackAndExplicitWidthUseSyntheticMetadata) {
    // Successful resolve_chat checks current RAM and VRAM availability.
    // No model, tokenizer, session or driver allocation is requested.
    write(q4_metadata());
    options.execution=Execution::gpu;
    options.q4.slots=16;
    const auto original=resolve_chat(options).q4.value();
    EXPECT_FALSE(original.batched_prefill);
    EXPECT_EQ(original.prefill_mode,PrefillMode::serial);
    EXPECT_EQ(original.prefill_width,1u);
    EXPECT_EQ(original.residency,ExpertResidency::exclusive);
    options.q4.prefill_mode=PrefillMode::automatic;
    const auto wide=resolve_chat(options).q4.value();
    EXPECT_EQ(wide.prefill_mode,PrefillMode::wide);
    EXPECT_GT(wide.prefill_width,8u);
    EXPECT_GT(wide.device_workspace,original.device_workspace);
    EXPECT_EQ(wide.transfer,ExpertTransfer::demand);
    EXPECT_TRUE(wide.fallback.empty());
    options.q4.kv=KvStorage::legacy;
    const auto legacy=resolve_chat(options).q4.value();
    EXPECT_EQ(legacy.prefill_mode,PrefillMode::serial);
    EXPECT_FALSE(legacy.fallback.empty());
    options.q4.kv.reset();
    options.vram_bytes=wide.vram_bytes-1;
    const auto limited=resolve_chat(options);
    const auto& narrow=limited.q4.value();
    EXPECT_EQ(narrow.prefill_mode,PrefillMode::small_batch);
    EXPECT_EQ(narrow.prefill_width,8u);
    EXPECT_EQ(narrow.slots,16u);
    EXPECT_FALSE(narrow.fallback.empty());
    EXPECT_NE(describe(limited).find(narrow.fallback),std::string::npos);
    EXPECT_EQ(limited.q4->residency,ExpertResidency::exclusive);
    options.q4.residency=ExpertResidency::replicated;
    const auto fixed_placement=resolve_chat(options).q4.value();
    EXPECT_EQ(fixed_placement.prefill_width,8u);
    EXPECT_EQ(fixed_placement.residency,ExpertResidency::replicated);
    options.q4.residency.reset();
    options.q4.prefill_width=wide.prefill_width;
    EXPECT_THROW(resolve_chat(options),std::runtime_error);
    options.vram_bytes.reset();
    options.q4.chunk=111;
    options.q4.residency=ExpertResidency::exclusive;
    options.q4.prefill_width=65;
    const auto odd=resolve_chat(options).q4.value();
    EXPECT_EQ(odd.prefill_width,65u);
    EXPECT_EQ(odd.chunk,111u);
    EXPECT_EQ(odd.residency,ExpertResidency::exclusive);
}

TEST_F(Q4WideChat, AutomaticWidthRespectsGenerationReservationAndLogicalChunk) {
    write(q4_metadata());
    options.execution=Execution::gpu;
    options.q4.slots=16;
    options.q4.prefill_mode=PrefillMode::automatic;
    options.request.max_context_length=384;
    options.max_new_tokens=64;
    const auto full=resolve_chat(options).q4.value();
    EXPECT_EQ(full.prefill_width,320u);
    EXPECT_EQ(full.chunk,320u);
    options.request.max_context_length=331;
    options.max_new_tokens=12;
    options.q4.chunk=1024;
    const auto bounded=resolve_chat(options).q4.value();
    EXPECT_EQ(bounded.chunk,1024u);
    EXPECT_EQ(bounded.prefill_width,319u);
    for (const size_t chunk : {1u,2u,8u,9u,111u}) {
        SCOPED_TRACE(chunk);
        options.q4.chunk=chunk;
        const auto plan=resolve_chat(options).q4.value();
        EXPECT_EQ(plan.prefill_width,chunk);
        EXPECT_EQ(plan.prefill_mode,chunk==1 ? PrefillMode::serial :
                  chunk<=8 ? PrefillMode::small_batch : PrefillMode::wide);
        EXPECT_TRUE(plan.fallback.empty());
    }
    options.q4.prefill_width=512;
    const auto pinned=resolve_chat(options).q4.value();
    EXPECT_EQ(pinned.prefill_width,512u);
    EXPECT_EQ(pinned.chunk,111u);
}

TEST(Q4CpuDecoder, WideBudgetsChargeScratchAndHostBankIndependently) {
    using namespace blackwell::qwen4;
    constexpr size_t MiB=1ull<<20;
    Q4Plan p;
    p.schedule=Execution::gpu;
    p.batched_prefill=true;
    p.prefill_mode=PrefillMode::wide;
    p.chunk=1024;
    p.ram_budget=65536*MiB;
    p.vram_budget=9216*MiB;
    p.pinned_budget=96*MiB;
    for (size_t n : {9u,32u,64u,65u,128u,256u,512u,1024u}) {
        p.prefill_width=n;
        p.residency=ExpertResidency::exclusive;
        plan_chat_resources(p,384,513,false);
        const auto staging=(std::max)(n,size_t{64})*2048;
        EXPECT_EQ(p.device_workspace,8*MiB+40960*n*sizeof(float)+staging);
        auto replica=p;
        replica.residency=ExpertResidency::replicated;
        replica.transfer=ExpertTransfer::late;
        plan_chat_resources(replica,384,513,false);
        EXPECT_EQ(replica.ram_bytes,p.ram_bytes);
        EXPECT_EQ(replica.vram_bytes,p.vram_bytes);
        EXPECT_EQ(replica.pinned_bytes,p.pinned_bytes);
        EXPECT_GE(p.ram_bytes,TextWeights::bank+p.pinned_bytes);
        auto tight=p;
        tight.pinned_budget=p.pinned_bytes-1;
        tight.slots=0;
        EXPECT_THROW(plan_chat_resources(tight,384,513,false),std::invalid_argument);
        EXPECT_EQ(tight.slots,0u);
    }
}

TEST(Q4CpuDecoder, FullCheckpointCapacityBudgetSweep) {
    using namespace blackwell::qwen4;
    constexpr size_t MiB=1ull<<20;
    for (auto context : {4096,8192,16384,32768,65536,131072,262144,524288,1048576}) {
        for (auto kv : {KvStorage::gpu,KvStorage::ram}) {
            Q4Plan p;
            p.schedule=Execution::gpu;
            p.batched_prefill=true;
            p.prefill_mode=PrefillMode::wide;
            p.prefill_width=p.chunk=128;
            p.kv=kv;
            p.kv_slots=kv==KvStorage::ram ? 128 : 0;
            p.ram_budget=44000*MiB;
            p.vram_budget=9216*MiB;
            p.pinned_budget=96*MiB;
            if (kv==KvStorage::gpu && context>=131072) {
                EXPECT_THROW(plan_chat_resources(p,context,1024,true),std::invalid_argument);
                continue;
            }
            plan_chat_resources(p,context,1024,true);
            ASSERT_EQ(p.vram_bytes,p.model_device+p.expert_device+p.state_device+p.kv_device+
                      p.device_workspace+p.device_allowance);
            ASSERT_LE(p.ram_bytes,p.ram_budget);
            ASSERT_LE(p.vram_bytes,p.vram_budget);
            ASSERT_LE(p.pinned_bytes,p.pinned_budget);
            std::printf("[plan] ctx=%d ram=%d slots=%zu experts=%zu kv=%zu kv_host=%zu state=%zu "
                        "scratch=%zu pinned=%zu gpu_plan=%zu host_plan=%zu\n",
                        context,kv==KvStorage::ram,p.slots,p.expert_device,p.kv_device,p.kv_host,
                        p.state_device,p.device_workspace,p.pinned_bytes,p.vram_bytes,p.ram_bytes);
        }
    }
}

TEST(Q4CpuDecoder, ChatAdmissionChecksAllBudgetsBeforePublication) {
    using namespace blackwell::qwen4;
    constexpr size_t MiB = 1u << 20;
    EXPECT_EQ(TextWeights::dense_bytes(),5650704640ull);
    Q4Plan plan;
    plan.kv = KvStorage::ram_int8;
    plan.ram_budget = 65536*MiB;
    plan.vram_budget = 9216*MiB;
    plan.pinned_budget = 96*MiB;
    plan_chat_resources(plan,384,4,false);
    ASSERT_EQ(plan.slots,4u);
    const auto pages = QsaCache::estimate(384,KvMode::ram_int8);
    const auto ple = NgramReader::resident_bytes(NgramMode::Hybrid,TextWeights::ple_bytes,64*MiB);
    const auto factors = 40u*256*6*sizeof(float);
    EXPECT_EQ(plan.ram_bytes,TextWeights::bank + factors + ple + pages.host +
              plan.host_workspace + plan.host_allowance + plan.pinned_bytes);
    EXPECT_GE(plan.vram_bytes,TextWeights::dense_bytes()+4*Nvfp4Record::stride);
    plan.ram_budget = plan.ram_bytes;
    plan.vram_budget = plan.vram_bytes;
    plan.pinned_budget = plan.pinned_bytes;
    EXPECT_NO_THROW(plan_chat_resources(plan,384,4,false));
    for (auto axis : {&Q4Plan::ram_budget,&Q4Plan::vram_budget,&Q4Plan::pinned_budget}) {
        auto short_plan = plan;
        --(short_plan.*axis);
        short_plan.slots = short_plan.vram_bytes = short_plan.pinned_bytes = short_plan.ram_bytes = 0;
        const auto deny = [&](bool automatic) {
            if (axis == &Q4Plan::pinned_budget) {
                EXPECT_THROW(plan_chat_resources(short_plan,384,4,automatic),std::invalid_argument);
            } else {
                EXPECT_THROW(plan_chat_resources(short_plan,384,4,automatic),std::runtime_error);
            }
        };
        deny(false);
        EXPECT_EQ(short_plan.slots,0u);
        EXPECT_EQ(short_plan.vram_bytes,0u);
        EXPECT_EQ(short_plan.pinned_bytes,0u);
        EXPECT_EQ(short_plan.ram_bytes,0u);
        if (axis == &Q4Plan::vram_budget) {
            plan_chat_resources(short_plan,384,4,true);
            EXPECT_EQ(short_plan.slots,3u);
            EXPECT_EQ(short_plan.vram_bytes+Nvfp4Record::stride,plan.vram_bytes);
        } else {
            deny(true);
        }
    }
}

TEST(Q4CpuDecoder, AutomaticResourceTuningPreservesExplicitLimits) {
    using namespace blackwell::qwen4;
    EXPECT_EQ(tune_teams(4,1,2,true,false),2u);
    EXPECT_EQ(tune_teams(4,2,12,true,false),3u);
    EXPECT_THROW(tune_teams(4,1,2,true,true),std::invalid_argument);
    EXPECT_THROW(tune_teams(4,1,2,false,false),std::invalid_argument);
    EXPECT_THROW(tune_teams(4,0,12,true,false),std::invalid_argument);
    constexpr size_t MiB = 1ull << 20;
    PrefixBudget b{16,2048,32,2,1572864,196632,MiB,MiB,MiB,MiB,MiB,MiB,273*MiB,12288*MiB};
    b.free_vram = 1536*MiB + plan_prefix(b,true).device_bytes;
    b.requested_slots = 4;
    EXPECT_EQ(tune_prefix(b,true,false).slots,2u);
    EXPECT_THROW(tune_prefix(b,true,true),std::runtime_error);
    EXPECT_THROW(tune_prefix(b,false,false),std::runtime_error);
    b.ram_budget = 1;
    for (bool automatic : {false,true}) {
        EXPECT_THROW(tune_prefix(b,automatic,false),std::runtime_error);
        auto empty = b;
        empty.requested_slots = 0;
        EXPECT_THROW(tune_prefix(empty,automatic,false),std::invalid_argument);
    }
}
#endif
} // namespace

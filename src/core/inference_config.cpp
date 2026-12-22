#include "blackwell/inference_config.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <nlohmann/json.hpp>

#ifdef BLACKWELL_Q4_DRAFTS
#include "q4_generation.h"
#include "q4_tuning.h"
#include "q4_budget.h"
#include "q4_weights.h"
#include <windows.h>
#endif

namespace blackwell {
namespace {
using Json = nlohmann::json;
constexpr size_t MiB = 1u << 20;
constexpr size_t chat_limit = 1048576;

void require(bool ok, const std::string& reason) {
    if (!ok) throw std::invalid_argument(reason);
}

void check_q4_metadata(const Json& root) {
    require(root.at("architectures") == Json::array({"Qwen4MoeForConditionalGeneration"}),
            "Unsupported Qwen4 architecture. Expected Qwen4MoeForConditionalGeneration");
    const auto& text = root.at("text_config");
    const Json facts = {
        {"model_type","qwen4_moe_text"}, {"dtype","bfloat16"}, {"hidden_size",2048},
        {"num_hidden_layers",40}, {"vocab_size",248320}, {"hidden_act","silu"},
        {"num_attention_heads",16}, {"num_key_value_heads",2}, {"head_dim",256},
        {"full_attention_interval",4}, {"attention_bias",false}, {"tie_word_embeddings",false},
        {"indexer_n_heads",4}, {"indexer_kv_heads",1}, {"indexer_head_dim",128},
        {"indexer_budget",2048}, {"indexer_compress_ratio",4}, {"output_gate_type","sigmoid"},
        {"linear_num_key_heads",16}, {"linear_num_value_heads",32},
        {"linear_key_head_dim",128}, {"linear_value_head_dim",128}, {"linear_conv_kernel_dim",4},
        {"num_experts",256}, {"num_experts_per_tok",8}, {"moe_intermediate_size",512},
        {"shared_expert_intermediate_size",512}, {"hc_count",4}, {"hc_lowrank",256},
        {"heads_per_ngram",8}, {"ngram_size",3}, {"split_ngram_parts",128},
        {"ngram_vocab_size_base",10000000}, {"ple_embed_dim",2048}, {"ple_conv_kernel_size",4},
        {"ple_layer_ids",Json::array({2})}, {"partial_rotary_factor",0.25}, {"rms_norm_eps",1e-6}
    };
    for (const auto& [key,value] : facts.items())
        require(text.at(key) == value, "Qwen4 requires text_config." + key + "=" + value.dump());
    const auto& rope = text.at("rope_parameters");
    require(rope.at("rope_theta")==10000000 && rope.at("partial_rotary_factor")==0.25 &&
            rope.at("rope_type")=="default" && text.at("max_position_embeddings").is_number_unsigned() &&
            text.at("max_position_embeddings").get<size_t>() >= 4,
            "Unsupported Qwen4 rotary geometry or positional range");
    const auto& q = root.at("quantization_config");
    require(q.at("quant_method")=="modelopt" && q.at("quant_algo")=="MIXED_PRECISION",
            "Qwen4 requires the ModelOpt NVFP4 export");
    const auto& quant = q.at("quantized_layers");
    const auto& layers = text.at("layer_types");
    require(layers.is_array() && layers.size()==40, "Qwen4 requires 40 layer types");
    require(quant.at("model.language_model.layers.1.ple.ple_embedding.ngram_embedding").at("quant_algo")=="FP8",
            "Qwen4 requires FP8 PLE n-gram embeddings");
    for (size_t i=0; i<40; ++i) {
        require(layers.at(i)==(i%4==3 ? "full_attention" : "linear_attention"),
                "Qwen4 attention type mismatch at layer " + std::to_string(i));
        const auto& experts=quant.at("model.language_model.layers."+std::to_string(i)+".mlp.experts");
        require(experts.at("quant_algo")=="NVFP4" && experts.at("group_size")==16,
                "Qwen4 requires NVFP4 expert groups of 16 at layer " + std::to_string(i));
    }
}

ModelInfo inspect(const std::string& dir, ModelConfig& dense) {
    require(!dir.empty(), "Provide a nonempty model directory");
    const auto path = dir + "/config.json";
    std::ifstream input(path);
    if (!input) throw std::runtime_error("Cannot open model metadata " + path);
    ModelInfo info;
    try {
        const auto root=Json::parse(input);
        info.architecture=root.value("model_type",std::string{});
        if (info.architecture=="qwen4_moe") {
            check_q4_metadata(root);
            info.qwen4=true;
#ifndef BLACKWELL_Q4_DRAFTS
            info.available=false;
#endif
            info.context_limit=(std::min)(chat_limit,root.at("text_config").at("max_position_embeddings").get<size_t>());
            info.capabilities.is_hybrid=true;
            info.capabilities.requires_ssm_subsystem=true;
            info.capabilities.num_full_attention_layers=10;
            info.capabilities.num_linear_attention_layers=30;
            return info;
        }
        if (root.contains("text_config") && root.at("text_config").is_object())
            info.architecture=root.at("text_config").value("model_type",info.architecture);
        require(info.architecture=="qwen3_5_text" || info.architecture=="qwen2" || info.architecture=="qwen3" ||
                info.architecture=="llama" || info.architecture=="glm" || info.architecture=="glm4" ||
                info.architecture=="chatglm" || info.architecture=="qwen3_5_moe_text",
                "Unsupported chat architecture '" + info.architecture + "' in " + path);
        dense=ConfigLoader::load_from_json(path);
        info.capabilities=derive_capabilities(dense);
        info.available=!dense.moe.enabled();
        info.context_limit=dense.max_position_embeddings;
        return info;
    } catch (const Json::exception& e) {
        throw std::invalid_argument("Invalid checkpoint metadata in " + path + ": " + e.what());
    }
}

bool has_q4_options(const Q4Overrides& o) {
    return o.batched_prefill || o.schedule || o.teams || o.threads || o.slots || o.chunk || o.protection ||
           o.ple || o.kv || o.arithmetic || o.prefill_mode || o.prefill_width ||
           o.residency || o.transfer || o.pinned_experts || o.early_demand || o.reclaim_banks || o.precleared || o.group_decode || o.query_demand || o.mapped_status || o.early_shared || o.fusion || o.native_graphs || o.graph_decode || o.split_decode || o.skip_merge_clear || o.async_route || o.defer_status || o.diagnostics || o.reasoning_effort!="off" ||
           o.kv_slots || o.kv_async || o.dynamic_budget || o.attention_backend || o.tensor || o.reserve_mib!=1536;
}

void validate_text_request(const ChatOptions& o) {
    const auto& r=o.request;
    const auto& a=o.overrides;
    require(r.max_batch_size==1 && !r.require_branching, "Interactive chat supports one non-branching sequence");
    require(!r.audio_streaming.enable && !a.audio_streaming_mode && !a.audio_window_size_ms &&
            !a.audio_hop_size_ms && !a.audio_overlap_reconciliation && !a.audio_reconciliation_threshold &&
            !a.audio_max_reconciliation_rewind_tokens && !a.audio_left_edge_ms && !a.audio_right_edge_ms,
            "Audio streaming controls are unavailable in text chat");
    require(std::isfinite(r.temperature) && r.temperature>=0.f, "temperature must be finite and >= 0");
    require(r.top_p>0 && r.top_p<=1, "top_p must be in (0, 1]");
    require(o.preference>=Preference::balanced && o.preference<=Preference::performance,
            "Invalid chat preference");
    require(!o.execution || (*o.execution>=Execution::cpu_first && *o.execution<=Execution::dynamic),
            "Invalid execution preference");
}

#ifdef BLACKWELL_Q4_DRAFTS
static_assert(chat_limit == qwen4::Generation::limit);

// Resolve scheduling separately from byte admission. A missing mode preserves
// the historical CPU-first or explicitly batched path.
void resolve_prefill(Q4Plan& plan, const Q4Overrides& p, size_t prompt_capacity) {
    const bool gpu=plan.schedule==Execution::gpu;
    const bool capable=gpu && (plan.kv==KvStorage::gpu || plan.kv==KvStorage::ram) && plan.arithmetic==ArithmeticMode::bf16;
    require(!p.batched_prefill || (!p.prefill_mode && !p.prefill_width),
            "--batched-prefill conflicts with prefill mode or width");
    auto mode=p.prefill_mode.value_or(p.batched_prefill ? PrefillMode::small_batch :
        p.prefill_width ? PrefillMode::automatic : PrefillMode::serial);
    require(mode>=PrefillMode::automatic && mode<=PrefillMode::wide,"Invalid Qwen4 prefill mode");
    // A second transaction can reload an entire expert bank. Bound an
    // unpinned automatic tile by the usable prompt and scheduler window.
    size_t ceiling=1;
    if (mode==PrefillMode::automatic)
        ceiling=(std::min)({size_t{1024},prompt_capacity,p.chunk.value_or(prompt_capacity)});
    else if (mode==PrefillMode::wide) ceiling=256;
    else if (mode==PrefillMode::small_batch) ceiling=p.batched_prefill ? p.chunk.value_or(8) : 8;
    const auto width=p.prefill_width.value_or(ceiling);
    require(width && width<=1024,"Qwen4 prefill width must be in [1,1024]");
    if (mode==PrefillMode::automatic) {
        if (!capable && !p.prefill_width) {
            mode=PrefillMode::serial;
            ceiling=1;
            plan.fallback="wide_requires_gpu_bf16";
        } else mode=width>8 ? PrefillMode::wide : width>1 ? PrefillMode::small_batch : PrefillMode::serial;
    }
    const bool wide=mode==PrefillMode::wide;
    plan.prefill_mode=mode;
    plan.batched_prefill=mode!=PrefillMode::serial;
    plan.prefill_width=p.prefill_width.value_or(ceiling);
    require(wide ? capable && plan.prefill_width>8 :
            plan.batched_prefill ? gpu && plan.prefill_width>=2 && plan.prefill_width<=8 :
            plan.prefill_width==1,"Wide requires GPU scheduling, original BF16 KV and width 9..1024. Small requires GPU and width 2..8. Serial requires width 1");
    plan.chunk=p.chunk.value_or(plan.batched_prefill ? plan.prefill_width : qwen4::QsaCache::tile);
    require(plan.chunk && plan.chunk<=(plan.batched_prefill ? 1024u : 64u),
            "Qwen4 logical chunk must be 1..64 serial or 1..1024 batched");
    plan.transfer=p.transfer.value_or(ExpertTransfer::demand);
    if (plan.transfer==ExpertTransfer::automatic) plan.transfer=ExpertTransfer::demand;
    require(plan.transfer>=ExpertTransfer::demand && plan.transfer<=ExpertTransfer::late,
            "Invalid expert transfer policy");
    const bool stream=plan.transfer!=ExpertTransfer::demand;
    plan.residency=p.residency.value_or(wide ? ExpertResidency::automatic : ExpertResidency::exclusive);
    if (plan.residency==ExpertResidency::automatic)
        plan.residency=wide ? ExpertResidency::replicated : ExpertResidency::exclusive;
    require(plan.residency==ExpertResidency::exclusive ||
            (gpu && plan.residency==ExpertResidency::replicated),"Replicated experts require GPU scheduling");
    require(!stream || (wide && plan.chunk>8 && plan.residency==ExpertResidency::replicated),
            "Streaming requires wide replicated prefill and chunk > 8");
    plan.pinned_experts=p.pinned_experts;
    plan.early_demand=p.early_demand;
    plan.reclaim_banks=p.reclaim_banks;
    plan.precleared=p.precleared;
    plan.group_decode=p.group_decode;
    plan.query_demand=p.query_demand;
    plan.mapped_status=p.mapped_status;
    require(!p.mapped_status || p.group_decode,"mapped-status requires grouped decode");
    require(!p.early_shared || p.async_route,"early-shared requires async-route");
    plan.early_shared=p.early_shared;
    require(!p.early_shared || p.group_decode,"early-shared requires grouped decode");
    require(!p.graph_decode || !p.split_decode,"Graph and resident split are separate experiments");
    plan.graph_decode=p.graph_decode;
    require(!p.graph_decode || p.group_decode,"graph-decode requires grouped decode");
    plan.split_decode=p.split_decode;
    require(!p.split_decode || p.group_decode,"split-decode requires grouped decode");
    plan.skip_merge_clear=p.skip_merge_clear;
    require(!p.skip_merge_clear || p.group_decode,"skip-merge-clear requires grouped decode");
    plan.async_route=p.async_route;
    require(!p.async_route || p.group_decode,"async-route requires grouped decode");
    plan.defer_status=p.defer_status;
    require(!p.defer_status || p.group_decode,"defer-status requires grouped decode");
    require(!p.query_demand || p.group_decode,"Demand query requires grouped decode");
    require(!p.group_decode || (p.early_demand && plan.arithmetic==ArithmeticMode::bf16),
            "Grouped decode requires early demand and native BF16");
    require(!p.precleared || gpu, "Status reuse requires GPU expert execution");
    require(!p.reclaim_banks || stream,"Bank reclaim requires streaming expert transfer");
    require(!p.early_demand || (plan.residency==ExpertResidency::replicated && !p.dynamic_budget),
            "Early demand requires fixed replicated expert storage");
    plan.diagnostics=p.diagnostics;
}

Q4Plan resolve_q4(const ChatOptions& o, size_t context) {
    using namespace qwen4;
    const auto& a=o.overrides;
    const auto& r=o.request;
    require(!a.kv_mode && !a.num_gpu_layers && !a.paged_branch_factor &&
            !a.batched_gemm_threshold && !a.attention_split_k_max && !a.compress_kv &&
            !a.tq_key_bits && !a.tq_value_bits && !a.tq_sink_tokens && !a.tq_recent_tokens &&
            !a.tq_sign_seed && !a.kv_vram_cache_pages && !a.kv_ram_slots && !a.kv_disk_slots &&
            !a.kv_spill_path && !a.load_progress && !r.compress_kv && r.attention_split_k_max==0 &&
            r.batched_gemm_threshold==InferenceConfig{}.batched_gemm_threshold,
            "Dense layer, split-K, TurboQuant and KV manager overrides are unavailable for Qwen4");
    const auto& p=o.q4;
    Q4Plan plan;
    plan.schedule=p.schedule.value_or(o.execution.value_or(
        o.preference==Preference::performance ? Execution::dynamic : Execution::cpu_first));
    plan.arithmetic=p.arithmetic.value_or(ArithmeticMode::bf16);
    plan.kv=p.kv.value_or(plan.arithmetic==ArithmeticMode::ordered ? KvStorage::legacy : KvStorage::gpu);
    plan.ple=p.ple.value_or(PleStorage::hybrid);
    plan.reasoning_effort=p.reasoning_effort;
    require(p.reasoning_effort=="off" || p.reasoning_effort=="low" || p.reasoning_effort=="high" ||
            p.reasoning_effort=="xhigh","Invalid Qwen4 reasoning effort");
    plan.fit_generation=p.fit_generation;
    resolve_prefill(plan,p,context-(plan.fit_generation ? 1 : o.max_new_tokens));
    require(context<=4096 || (plan.prefill_mode==PrefillMode::wide && context<=wide_capacity),
            "Contexts over 4096 require --execution gpu --prefill-mode wide and fit the QSA position range");
    const bool managed=plan.prefill_mode==PrefillMode::wide && plan.kv==KvStorage::ram;
    require(managed || !(p.kv_slots || p.kv_async || p.dynamic_budget),
            "KV slots, async transfers and dynamic residency require --kv ram --execution gpu --prefill-mode wide");
    require(!p.dynamic_budget || (plan.residency==ExpertResidency::replicated && plan.transfer==ExpertTransfer::demand),
            "Dynamic budgets require replicated experts and demand transfers");
    using A = AttentionBackend;
    const auto requested_backend=p.attention_backend.value_or(p.tensor ? A::tensor_core : A::automatic);
    require(requested_backend>=A::automatic && requested_backend<=A::tensor_core,"Invalid Qwen4 attention backend");
    require(!p.tensor || requested_backend==A::tensor_core,"Conflicting Qwen4 attention overrides");
    // There is no admitted automatic MMA crossover. Preserve small native transactions.
    plan.attention_backend=requested_backend==A::automatic ? A::reference : requested_backend;
    plan.tensor=plan.attention_backend==A::tensor_core;
    plan.native_graphs=p.native_graphs;
    require(!p.fusion || (p.native_graphs == 31 && p.fusion <= 8191),
            "Decode fusion requires --native-graphs 31 and a supported fusion mask");
    require(!(p.fusion & 1792) || (!(p.fusion & 64) && p.reclaim_banks && p.pinned_experts &&
            (!(p.fusion & 1024) || (p.fusion & 512)) && !((p.fusion & 512) && (p.fusion & 8))),
            "Asynchronous routing requires pinned reclaimed banks, separate shared and expanded scales");
    require(!(p.fusion & 6144) || ((p.fusion & 512) && p.protection.value_or(1)==0),
            "Hit bonus and FIFO join require GPU residency and LRU");
    plan.fusion=p.fusion;
    require(!p.native_graphs || (p.native_graphs<=31 && (!(p.native_graphs&16) || (p.native_graphs&2)) &&
            managed && !plan.tensor &&
            p.split_decode && p.mapped_status && p.async_route && p.defer_status && p.skip_merge_clear &&
            !p.early_shared && !p.dynamic_budget && plan.schedule==Execution::gpu),
            "Native graphs require mapped11 split GPU decode with fixed wide RAM reference attention. Mapped route needs router capture");
    require(!plan.tensor || plan.prefill_mode==PrefillMode::wide, "Tensor attention requires wide prefill");
    require(p.reserve_mib>0 && p.reserve_mib<=65536,"Invalid GPU reserve");
    plan.reserve_mib=p.reserve_mib;
    plan.kv_slots=managed ? (p.kv_slots ? p.kv_slots : (std::min)(size_t{128},10*((context+15)/16))) : 0;
    require(plan.kv_slots<=10*((context+15)/16),"More KV slots than logical pages");
    plan.kv_async=p.kv_async;
    plan.dynamic_budget=p.dynamic_budget;
    plan.protection=p.protection.value_or(1);
    require(plan.schedule>=Execution::cpu_first && plan.schedule<=Execution::dynamic,
            "Invalid Qwen4 scheduling policy");
    require(plan.arithmetic==ArithmeticMode::bf16 || plan.arithmetic==ArithmeticMode::ordered,
            "Qwen4 arithmetic must be bf16 or ordered");
    require(plan.kv>=KvStorage::gpu && plan.kv<=KvStorage::legacy, "Invalid Qwen4 KV representation");
    require(plan.arithmetic!=ArithmeticMode::ordered || plan.kv==KvStorage::legacy,
            "Ordered Qwen4 requires legacy KV. Select bf16 for paged KV");
    require(o.preference!=Preference::quality || (plan.arithmetic==ArithmeticMode::bf16 &&
            plan.kv!=KvStorage::ram_int8 && plan.kv!=KvStorage::gpu_int8),
            "Quality preference requires original BF16 with no INT8 decode");

    require(plan.protection<=2, "Expert protection depth must be 0, 1 or 2");
    require(!p.slots || (*p.slots && *p.slots<=moe::ExpertCache::kMaxMigrationSlots),
            "Qwen4 expert slots must be in [1,1213]");
    require(plan.ple>=PleStorage::hybrid && plan.ple<=PleStorage::ssd, "Invalid Qwen4 PLE placement");
    const bool hybrid=plan.schedule!=Execution::gpu;
    if (hybrid) {
        plan.threads=p.threads.value_or(1);
        plan.teams=tune_teams(p.teams.value_or(4),plan.threads,
                              std::thread::hardware_concurrency(),o.autotune,p.teams.has_value());
        require(cpu::resolve(cpu::Isa::ordered)==cpu::Isa::ordered,
                "Qwen4 hybrid execution requires AVX-512F/DQ. Select GPU execution");
    } else {
        require(!p.teams && !p.threads, "GPU-only execution has no CPU expert teams or threads");
        plan.teams=plan.threads=0;
    }

    plan.pinned_budget=o.pinned_bytes.value_or(moe::ExpertCache::kBudgetBytes);
    MEMORYSTATUSEX host{};
    host.dwLength=sizeof(host);
    if (!GlobalMemoryStatusEx(&host)) throw std::runtime_error("Cannot query available host memory");
    const size_t available=(std::min)(host.ullAvailPhys,host.ullAvailPageFile);
    plan.ram_budget=(std::min)({available-(std::min)(available,8192*MiB),
                                o.ram_bytes.value_or(SIZE_MAX),65536*MiB});
    // WDDM charges a second reservation against system commit. Keep
    // managed RAM and virtual commit separate even on a large pagefile.
    const size_t commit=host.ullAvailPageFile;
    plan.commit_budget=(std::min)(commit-(std::min)(commit,2048*MiB),o.ram_bytes.value_or(SIZE_MAX));
    // Reject invalid fixed constraints without initializing CUDA.
    const auto requested=p.slots.value_or(1024);
    const bool adaptive=o.autotune && !p.slots;
    plan.vram_budget=(std::min)(o.vram_bytes.value_or(SIZE_MAX),9216*MiB);
    auto admit=[&] {
        try {
            plan_chat_resources(plan,context,requested,adaptive);
        } catch (const std::exception&) {
            if (p.pinned_experts || p.early_demand || p.prefill_mode!=PrefillMode::automatic || p.prefill_width ||
                managed || plan.tensor || context>4096 || plan.prefill_mode!=PrefillMode::wide || plan.transfer!=ExpertTransfer::demand) throw;
            plan.prefill_mode=PrefillMode::small_batch;
            plan.prefill_width=8;
            if (p.residency.value_or(ExpertResidency::automatic)==ExpertResidency::automatic)
                plan.residency=ExpertResidency::exclusive;
            plan.fallback="wide_budget";
            plan_chat_resources(plan,context,requested,adaptive);
        }
        require(!plan.early_demand || plan.slots >= 8 + (plan.transfer==ExpertTransfer::demand ? 0 : 512),
                "Early demand needs eight persistent slots");
        require(plan.transfer==ExpertTransfer::demand || plan.slots>512,
                "Streaming needs two 256-expert banks plus at least one persistent slot");
    };
    admit();
    size_t free=0,total=0;
    CUDA_CHECK_THROW(cudaMemGetInfo(&free,&total));
    plan.vram_budget=(std::min)(free-(std::min)(free,plan.reserve_mib*MiB),plan.vram_budget);
    if (plan.vram_bytes>plan.vram_budget) admit();
    plan.commit_estimate=plan.ram_bytes+
        (plan.dynamic_budget ? plan.vram_budget : plan.vram_bytes)-plan.device_allowance;
    require(plan.commit_estimate<=plan.commit_budget,
            "Qwen4 needs " + std::to_string(plan.commit_estimate) +
            " bytes of Windows commit including GPU mappings. Reduce --ctx or increase --ram-mib and available commit");
    return plan;
}
#endif

} // namespace

#ifdef BLACKWELL_Q4_DRAFTS
void qwen4::plan_chat_resources(Q4Plan& target, size_t context, size_t requested_slots, bool adaptive) {
    auto plan = target;
    using Cache = moe::ExpertCache;
    require(context>=4 && context<=Generation::limit && requested_slots && requested_slots<=Cache::kMaxMigrationSlots,
            "Invalid Q4 resource geometry");
    const bool hybrid = plan.schedule!=Execution::gpu;
    require(!hybrid || (plan.teams && plan.threads && plan.teams<=6/plan.threads), "Invalid Q4 worker count");
    require(!plan.batched_prefill || !hybrid, "Batched prefill requires GPU expert execution");
    const auto mode = cache_mode(plan.kv);
    const bool wide=plan.prefill_mode==PrefillMode::wide;
    const auto width=plan.prefill_width;
    DecoderSession::validate(static_cast<int>(context),
        plan.arithmetic==ArithmeticMode::bf16 ? Arithmetic::bf16 : Arithmetic::ordered,
        mode,plan.batched_prefill ? width : plan.chunk,plan.batched_prefill,
        wide ? QsaPath::pointer : QsaPath::normal);
    const auto pages = mode==KvMode::legacy ? kv::Budget{0,0,0} :
        QsaCache::estimate(static_cast<int>(context),mode,wide,plan.kv_slots,plan.kv_async);
    const auto state = DecoderState::bytes(static_cast<int>(context),mode!=KvMode::legacy,wide);
    plan.ple_bytes = plan.ple==PleStorage::ram ? TextWeights::ple_bytes :
                     plan.ple==PleStorage::hybrid ? 64*MiB : 0;
    const auto ple = NgramReader::resident_bytes(ple_mode(plan.ple),TextWeights::ple_bytes,plan.ple_bytes);
    require(!plan.pinned_experts || (!hybrid && plan.residency==ExpertResidency::replicated),
            "Pinned expert storage requires replicated GPU experts");
    plan.workspace_pin = DecoderSession::staging_for(width);
    plan.other_pin = ExclusiveExperts::auxiliary_pinned(hybrid, plan.async_route)
                   + ExclusiveExperts::projection_bytes(plan.fusion);
    plan.kv_pin = pages.pinned;
    const size_t extra_pin = plan.workspace_pin + plan.other_pin + plan.kv_pin;
    // The load-only pinned upload is gone before session construction.
    const auto migration_pin = 2*Cache::kBatch*Nvfp4Record::stride;
    plan.expert_pin = plan.pinned_experts ? TextWeights::bank : migration_pin;
    plan.pinned_bytes = (std::max)(TextWeights::upload_bytes,extra_pin+plan.expert_pin);
    require(plan.pinned_budget>=plan.pinned_bytes, "Qwen4 pinned admission failed. Requested " +
            std::to_string(plan.pinned_bytes) + " bytes, budget " + std::to_string(plan.pinned_budget) +
            ". Increase --pinned-mib or select --expert-storage staged");

    plan.host_workspace = NgramReader::workspace_bytes + sizeof(ExclusiveExperts::Routes)
                        + DecoderSession::lookup_bytes(plan.batched_prefill ? width : plan.chunk)
                        + (hybrid ? plan.teams*cpu::Team::workspace_bytes() : 0)
                        + Generation::history_bytes(context) + Generation::vocab*(sizeof(float)+sizeof(uint32_t));
    if (Wave16::enabled()) {
        // Four private expert workspaces and worker metadata. Thread
        // stacks are covered by the process allowance and commit guard.
        plan.host_workspace += sizeof(Wave16)+256*1024;
        if (Forecast::option("BW16_ROUTE")=="C") plan.host_workspace += 40*256*2048*sizeof(uint16_t);
    }
    if (plan.fusion & 2048) plan.host_workspace += TextWeights::records*sizeof(uint64_t);
    plan.device_workspace = DecoderSession::workspace_for(width) + sizeof(float)*DecoderSession::extra_scores(width,context);
    if (plan.native_graphs & 4) plan.device_workspace += NativeExpertGraphs::device_bytes;
    if (plan.fusion & 512) plan.device_workspace += sizeof(BankGroup);
    if (plan.fusion & 1024) plan.device_workspace += 40*256*sizeof(int);
    // Preserve driver and metadata slack separately from known payloads.
    plan.host_allowance = 2048*MiB + 96*MiB;
    plan.device_allowance = 1024*MiB;
    const auto host = plan.host_allowance + plan.host_workspace + ple + extra_pin + pages.host
                    + TextWeights::records*6*sizeof(float);
    // plan_prefix includes the two mixer rows already inside decoder scratch.
    constexpr size_t mix = 2*4*2048*sizeof(float);
    const auto prefix=tune_prefix({1,2048,TextWeights::records,requested_slots,
        Nvfp4Record::packed,Nvfp4Record::scales+Nvfp4Record::scalars,TextWeights::dense_bytes(),
        state+pages.device,0,0,plan.device_allowance+plan.device_workspace-mix,host,
        plan.ram_budget,(std::min)(plan.vram_budget,9216*MiB)+1536*MiB,plan.pinned_experts},adaptive,!adaptive);
    plan.slots=prefix.slots;
    plan.ram_bytes=prefix.peak_host_bytes;
    plan.vram_bytes=prefix.device_bytes;
    plan.expert_device=plan.slots*Nvfp4Record::stride;
    plan.kv_device=pages.device;
    plan.kv_host=pages.host;
    plan.model_device=TextWeights::dense_bytes();
    plan.state_device=state;
    ResidencyBudget(plan.vram_budget,plan.vram_bytes,plan.ram_bytes,plan.ram_budget,
                    plan.pinned_bytes,plan.pinned_budget,Nvfp4Record::stride,plan.slots,
                    plan.kv_slots,10*((context+15)/16));
    target=plan;
}
#endif

ModelInfo inspect_model(const std::string& model_dir) {
    ModelConfig dense{};
    return inspect(model_dir,dense);
}

EffectiveConfig resolve_chat(const ChatOptions& o) {
    validate_text_request(o);
    EffectiveConfig cfg;
    ModelConfig dense{};
    cfg.model_dir=o.model_dir;
    cfg.model=inspect(o.model_dir,dense);
    require(!cfg.model.qwen4 || cfg.model.available, "Qwen4 local experimental support requires BLACKWELL_Q4_DRAFTS=ON");
    cfg.system_prompt=o.system_prompt;
    cfg.request=o.request;
    cfg.overrides=o.overrides;
    cfg.preference=o.preference;
    cfg.autotune=o.autotune;
    const auto limit=cfg.model.context_limit;
    cfg.max_context_length=o.request.max_context_length ? o.request.max_context_length :
        (cfg.model.qwen4 ? (std::min)(limit,size_t{4096}) :
         limit ? (std::min)(size_t{16384},limit) : size_t{16384});
    require(cfg.max_context_length<=size_t{INT32_MAX} && (!limit || cfg.max_context_length<=limit),
            "Requested context exceeds " + cfg.model.architecture + " limit of " +
            std::to_string(limit ? limit : INT32_MAX) + " total positions");
    require(!cfg.model.qwen4 || cfg.max_context_length>=4, "Qwen4 requires at least 4 total positions");
    cfg.request.max_context_length=cfg.max_context_length;
    cfg.max_new_tokens=o.max_new_tokens;
    require(cfg.max_new_tokens && cfg.max_new_tokens<cfg.max_context_length,
            "max_new_tokens must be positive and smaller than the total context");
    cfg.temperature=o.request.temperature;
    cfg.top_p=o.request.top_p;
    if (cfg.model.qwen4) {
#ifdef BLACKWELL_Q4_DRAFTS
        cfg.top_k=o.top_k.value_or(20);
        cfg.seed=o.seed.value_or(0);
        require(cfg.top_k && cfg.top_k<=qwen4::Generation::vocab,
                "Qwen4 top_k must be in [1,248320]");
        cfg.q4=resolve_q4(o,cfg.max_context_length);
#endif
    } else {
        require(!has_q4_options(o.q4) && !o.top_k && !o.seed && !o.ram_bytes &&
                !o.vram_bytes && !o.pinned_bytes && (!o.execution || *o.execution==Execution::gpu),
                "Expert scheduling, Q4 budgets, top_k, seed and PLE/KV representation require Qwen4");
        require(o.preference==Preference::balanced,
                "This chat preference is supported only on Qwen4");
        require(o.autotune, "Manual resource tuning requires Qwen4. Use dense split-K or GEMM overrides");
        if (!cfg.system_prompt)
            cfg.system_prompt="You are a helpful, smart, and concise AI assistant.";
        cfg.dense=build_and_validate_runtime(dense,cfg.model.capabilities,cfg.request,cfg.overrides);
        auto& layers=cfg.dense->num_gpu_layers;
        if (layers!=RuntimeConfig::kAllLayersResident)
            layers=(std::min)(layers,dense.num_layers); // Match the dense arena's effective split.
    }
    return cfg;
}

std::string describe(const EffectiveConfig& c) {
    std::ostringstream s;
    s << "model=" << c.model_dir << " architecture=" << c.model.architecture
      << " context_limit=" << c.model.context_limit
      << " full_layers=" << c.model.capabilities.num_full_attention_layers
      << " recurrent_layers=" << c.model.capabilities.num_linear_attention_layers
      << " single_session=1 streaming=1"
      << " context=" << c.max_context_length << " max_new_tokens=" << c.max_new_tokens
      << " temperature=" << c.temperature << " top_p=" << c.top_p
      << " tuning=" << (c.autotune ? "auto" : "manual")
      << " preference=" << (c.preference==Preference::quality ? "quality" :
                              c.preference==Preference::performance ? "performance" : "balanced");
    if (c.q4) {
        const auto& q=*c.q4;
        const auto kv=q.kv==KvStorage::gpu ? "gpu" : q.kv==KvStorage::ram ? "ram" :
                      q.kv==KvStorage::gpu_int8 ? "gpu_int8" : q.kv==KvStorage::ram_int8 ? "ram_int8" : "legacy";
        s << " available_kv=gpu,ram,gpu_int8,ram_int8,legacy"
          << " available_schedules="
#ifdef BLACKWELL_Q4_DRAFTS
          << (qwen4::cpu::resolve(qwen4::cpu::Isa::ordered)==qwen4::cpu::Isa::ordered ?
              "first,gpu,dynamic" : "gpu")
#else
          << "none"
#endif
          << " top_k=" << c.top_k << " seed=" << c.seed << " experimental=1"
          << " reasoning_effort=" << q.reasoning_effort
          << " arithmetic=" << (q.arithmetic==ArithmeticMode::bf16 ? "bf16" : "ordered")
          << " schedule=" << (q.schedule==Execution::gpu ? "gpu" : q.schedule==Execution::dynamic ? "dynamic" : "first")
          << " teams=" << q.teams << " threads=" << q.threads << " slots=" << q.slots
          << " batched_prefill=" << q.batched_prefill
          << " prefill_mode=" << (q.prefill_mode==PrefillMode::wide ? "wide" :
                                    q.prefill_mode==PrefillMode::small_batch ? "small" : "serial")
          << " prefill_width=" << q.prefill_width
          << " kv_slots=" << q.kv_slots << " kv_transfer=" << (q.kv_async ? "async" : "sync")
          << " residency=" << (q.dynamic_budget ? "dynamic" : "fixed") << " reserve_mib=" << q.reserve_mib
          << " model_device=" << q.model_device << " state_device=" << q.state_device
          << " expert_device=" << q.expert_device << " kv_device=" << q.kv_device << " kv_host=" << q.kv_host
          << " attention_backend=" << (q.tensor ? "tensor-core" :
                  q.attention_backend==AttentionBackend::simt ? "simt" : "reference")
          << " overflow_attention=" << (q.kv_slots ? "reference" : "none")
          << " attention=" << (q.tensor ? "experimental_tensor+reference" : q.prefill_mode==PrefillMode::wide ? "intra64+pointer+native" : "native")
          << " expert_residency=" << (q.residency==ExpertResidency::replicated ? "replicated" : "exclusive")
          << " expert_transfer=" << (q.transfer==ExpertTransfer::late ? "late" :
                                     q.transfer==ExpertTransfer::eager ? "eager" : "demand")
          << " early_demand=" << q.early_demand << " reclaim_banks=" << q.reclaim_banks << " reuse_status=" << q.precleared
          << " group_decode=" << q.group_decode << " query_demand=" << q.query_demand
          << " mapped_status=" << q.mapped_status
          << " early_shared=" << q.early_shared
          << " fusion=" << q.fusion
          << " native_graphs=" << q.native_graphs
          << " graph_decode=" << q.graph_decode
          << " split_decode=" << q.split_decode
          << " skip_merge_clear=" << q.skip_merge_clear
          << " async_route=" << q.async_route
          << " defer_status=" << q.defer_status
          << " expert_storage=" << (q.pinned_experts ? "pinned" : "staged")
          << " fallback=" << (q.fallback.empty() ? "none" : q.fallback)
          << " host_workspace=" << q.host_workspace << " device_workspace=" << q.device_workspace
          << " host_allowance=" << q.host_allowance << " device_allowance=" << q.device_allowance
          << " protection=" << q.protection << " chunk=" << q.chunk << " kv=" << kv
          << " ple=" << (q.ple==PleStorage::ram ? "ram" : q.ple==PleStorage::ssd ? "ssd" : "hybrid")
          << " ple_bytes=" << q.ple_bytes << " ram_bytes=" << q.ram_bytes << "/" << q.ram_budget
          << " commit_bytes=" << q.commit_estimate << "/" << q.commit_budget
          << " vram_bytes=" << q.vram_bytes << "/" << q.vram_budget
          << " pinned_bytes=" << q.pinned_bytes << "/" << q.pinned_budget;
    } else if (c.dense) {
        const auto& d=*c.dense;
        s << " kv=" << (d.kv_mode==BlackwellEngine::KVCacheMode::Paged ? "paged" : "continuous")
          << " gpu_layers=" << (d.num_gpu_layers==RuntimeConfig::kAllLayersResident ?
                                  "all" : std::to_string(d.num_gpu_layers)) << " compressed=" << d.compressed_kv
          << " gemm_threshold=" << d.batched_gemm_threshold << " split_k=" << d.attention_split_k_max;
    }
    return s.str();
}

} // namespace blackwell

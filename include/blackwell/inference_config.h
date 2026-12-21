#pragma once
#include "blackwell/runtime_config.h"

namespace blackwell {

// Additive source-level API. The public COM descriptors and dense defaults are unchanged.
enum class Execution { cpu_first, gpu, dynamic };
enum class Preference { balanced, quality, performance };
enum class ArithmeticMode { bf16, ordered };
enum class KvStorage { gpu, ram, gpu_int8, ram_int8, legacy };
enum class PleStorage { hybrid, ram, ssd };

// Reference and SIMT both retain the ordered BF16 reduction contract.
enum class AttentionBackend { automatic, reference, simt, tensor_core };
enum class PrefillMode { automatic, serial, small_batch, wide };
enum class ExpertResidency { automatic, exclusive, replicated };
enum class ExpertTransfer { automatic, demand, eager, late };

struct Q4Overrides {
    std::optional<Execution> schedule;
    std::optional<size_t> teams, threads, slots, chunk;
    std::optional<unsigned> protection;
    std::optional<PleStorage> ple;
    std::optional<KvStorage> kv;
    std::optional<ArithmeticMode> arithmetic;
    bool batched_prefill = false;
    std::optional<PrefillMode> prefill_mode;
    std::optional<size_t> prefill_width;
    std::optional<ExpertResidency> residency;
    std::optional<ExpertTransfer> transfer;
    bool diagnostics = false;
    bool fit_generation = false;
    bool kv_async = false, dynamic_budget = false, tensor = false;
    size_t kv_slots = 0, reserve_mib = 1536;
    std::string reasoning_effort = "off";
    // The Wave 5 tensor flag is retained for existing callers.
    std::optional<AttentionBackend> attention_backend;
    bool pinned_experts = false, early_demand = false, reclaim_banks = false, precleared = false;
    bool group_decode = false;
    bool query_demand = false;
    bool mapped_status = false;
    bool early_shared = false;
    unsigned fusion = 0; // Experimental single-token kernels, requires native_graphs == 31
    unsigned native_graphs = 0; // 1 HC/GDN, 2 shared/router, 4 split experts, 8 attention, 16 route mirror
    bool graph_decode = false;
    bool split_decode = false;
    bool skip_merge_clear = false;
    bool async_route = false;
    bool defer_status = false;
};

struct ChatOptions {
    std::string model_dir = "F:/AI/models/Qwen4-35B-A3B-NVFP4";
    std::optional<std::string> system_prompt;
    InferenceConfig request = [] {
        InferenceConfig r;
        r.max_context_length = 0; // Auto for chat only.
        r.temperature = 0.f;
        r.top_p = 1.f;
        return r;
    }();
    RuntimeOverrides overrides;
    size_t max_new_tokens = 64;
    std::optional<size_t> top_k;
    std::optional<uint32_t> seed;
    std::optional<Execution> execution;
    Preference preference = Preference::balanced;
    bool autotune = true;
    std::optional<size_t> ram_bytes, vram_bytes, pinned_bytes;
    Q4Overrides q4;
};

struct ModelInfo {
    std::string architecture;
    bool qwen4 = false;
    bool available = true;
    size_t context_limit = 0;
    ModelCapabilities capabilities;
};

struct Q4Plan {
    Execution schedule = Execution::cpu_first;
    size_t teams = 4, threads = 1, slots = 1024, chunk = 64;
    unsigned protection = 1;
    PleStorage ple = PleStorage::hybrid;
    size_t ple_bytes = 0;
    KvStorage kv = KvStorage::gpu;
    ArithmeticMode arithmetic = ArithmeticMode::bf16;
    size_t ram_bytes = 0, vram_bytes = 0, pinned_bytes = 0; // planned allocations
    size_t ram_budget = 0, vram_budget = 0, pinned_budget = 0;
    bool batched_prefill = false;
    size_t device_workspace = 0, host_workspace = 0;
    size_t host_allowance = 0, device_allowance = 0;
    PrefillMode prefill_mode = PrefillMode::serial;
    size_t prefill_width = 1;
    ExpertResidency residency = ExpertResidency::exclusive;
    ExpertTransfer transfer = ExpertTransfer::demand;
    bool diagnostics = false;
    bool fit_generation = false;
    bool kv_async = false, dynamic_budget = false, tensor = false;
    size_t kv_slots = 0, reserve_mib = 1536;
    std::string reasoning_effort = "off";
    size_t commit_estimate = 0, commit_budget = 0;
    size_t kv_device = 0, kv_host = 0, expert_device = 0, state_device = 0, model_device = 0;
    std::string fallback;
    AttentionBackend attention_backend = AttentionBackend::reference;
    bool pinned_experts = false, early_demand = false, reclaim_banks = false, precleared = false;
    bool group_decode = false;
    bool query_demand = false;
    bool mapped_status = false;
    bool early_shared = false;
    unsigned fusion = 0; // Experimental single-token kernels, requires native_graphs == 31
    unsigned native_graphs = 0; // 1 HC/GDN, 2 shared/router, 4 split experts, 8 attention, 16 route mirror
    bool graph_decode = false;
    bool split_decode = false;
    bool skip_merge_clear = false;
    bool async_route = false;
    bool defer_status = false;
    size_t expert_pin = 0, kv_pin = 0, workspace_pin = 0, other_pin = 0;
};

struct EffectiveConfig {
    std::string model_dir;
    ModelInfo model;
    std::optional<std::string> system_prompt;
    InferenceConfig request;
    RuntimeOverrides overrides;
    size_t max_context_length = 0, max_new_tokens = 0;
    float temperature = 0.f, top_p = 1.f;
    size_t top_k = 0;
    uint32_t seed = 0;
    bool autotune = false;
    Preference preference = Preference::balanced;
    std::optional<RuntimeConfig> dense;
    std::optional<Q4Plan> q4;
};

ModelInfo inspect_model(const std::string& model_dir);
EffectiveConfig resolve_chat(const ChatOptions& options);
std::string describe(const EffectiveConfig& config);

} // namespace blackwell

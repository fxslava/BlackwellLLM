#include "inference_backend.h"
#include "q4_chat.h"
#include "q4_generation.h"
#include "q4_weights.h"
#include "q4_tuning.h"
#include "q4_budget.h"
#include <cstdio>
#include <chrono>
#include <windows.h>
#include <psapi.h>

namespace blackwell::inference_detail {
namespace {
using namespace qwen4;
using Clock = std::chrono::steady_clock;
constexpr size_t MiB = 1u << 20;


std::vector<uint32_t> initial_prompt(const EffectiveConfig& config,const Chat& chat,std::string_view user) {
    TextTurns turns;
    if (config.system_prompt) turns.emplace_back("system",*config.system_prompt);
    turns.emplace_back("user",user);
    return chat.encode(turns);
}

const std::string& checked_model_path(const EffectiveConfig& config,const Chat& chat) {
    // User content is encoded separately. One ASCII byte costs the minimum
    // one token for a nonempty message. Check the actual system prompt too.
    const auto minimum = initial_prompt(config,chat,"x").size();
    if (minimum > config.max_context_length - (config.q4->fit_generation ? 1 : config.max_new_tokens))
        throw std::invalid_argument("Qwen4 chat template and shortest user message need " +
            std::to_string(minimum) + " prompt positions. Increase context or reduce system text or max new tokens");
    return config.model_dir;
}

class Q4Backend final : public Backend {
    const EffectiveConfig& config_;
    HybridMode mode_;
    Chat chat_;
    TextWeights weights_;
    NgramReader reader_;
    DecoderSession session_;
    std::unique_ptr<ExclusiveExperts> experts_;
    std::unique_ptr<Generation> generation_;
    bool closed_ = false;
    std::optional<ResidencyBudget> budget_;
    moe::CacheStats epoch_experts_{};
    kv::Traffic epoch_kv_{};

    void balance(size_t position, size_t upcoming) {
        auto& b=*budget_;
        if (position && position<b.last+64) return;
        auto k=session_.kv_stats();
        auto e=experts_->stats();
        auto growth=[&](size_t bytes){
            if (!bytes) return;
            size_t free=0,total=0;
            CUDA_CHECK_THROW(cudaMemGetInfo(&free,&total));
            if (free<bytes+config_.q4->reserve_mib*MiB)
                throw cuda_error(cudaErrorMemoryAllocation,"Q4 growth would consume the safety reserve");
        };
        try {
            b.adjust(position,upcoming,{k.faults-epoch_kv_.faults,k.fault_ns-epoch_kv_.fault_ns,
                e.misses-epoch_experts_.misses,e.demand_wait_ns-epoch_experts_.demand_wait_ns},
                [&](size_t n){
                    if (n>b.experts) growth((n-b.experts)*b.stride);
                    experts_->resize_replicas(n);
                },[&](size_t n){
                    if (n>b.pages) growth((n-b.pages)*b.page);
                    session_.resize_kv(n);
                });
        } catch (const cuda_error& error) {
            if (error.code()!=cudaErrorMemoryAllocation) throw;
            cudaGetLastError();
            std::fprintf(stderr,"[pressure] Growth failed, retaining smaller working set at %zu\n",position);
        }
        epoch_experts_=e;
        epoch_kv_=k;
        if (b.used()>b.limit || b.experts*b.stride!=experts_->device_bytes() ||
            session_.kv_budget().device!=config_.q4->kv_device+(b.pages-b.min_pages)*b.page)
            throw std::logic_error("Q4 residency accounting mismatch");
    }
public:
    explicit Q4Backend(const EffectiveConfig& config)
        : config_(config),
          mode_(config.q4->schedule == Execution::gpu ? HybridMode::gpu :
                config.q4->schedule == Execution::dynamic ? HybridMode::dynamic : HybridMode::first),
          chat_(config.model_dir,config.q4->reasoning_effort), weights_(checked_model_path(config,chat_)),
          session_(static_cast<int>(config.max_context_length),
                   config.q4->arithmetic == ArithmeticMode::bf16 ? Arithmetic::bf16 : Arithmetic::ordered,
                   cache_mode(config.q4->kv),
                   config.q4->batched_prefill ? config.q4->prefill_width : config.q4->chunk,
                   config.q4->batched_prefill,
                   config.q4->tensor ? QsaPath::tensor : config.q4->prefill_mode == PrefillMode::wide ? QsaPath::pointer : QsaPath::normal,
                   true,config.q4->chunk,config.q4->kv_slots,config.q4->kv_async) {
        const auto& p = *config.q4;
        if ((Forecast::enabled() || Wave16::enabled() || !Forecast::option("BW17_SCATTER").empty()) && (p.fusion!=7095 || p.native_graphs!=31 || !p.pinned_experts ||
                                    p.dynamic_budget || !p.reclaim_banks || p.schedule!=Execution::gpu))
            throw std::invalid_argument("Wave 15/16/17 requires the pinned fixed max14 native decode plan");
        reader_.configure(weights_.parts,ple_mode(p.ple),p.ple_bytes);
        MEMORYSTATUSEX host{};
        host.dwLength = sizeof(host);
        if (!GlobalMemoryStatusEx(&host) ||
            (std::min)(host.ullAvailPhys,host.ullAvailPageFile) < TextWeights::bank + (8192+96)*MiB)
            throw std::runtime_error("Insufficient available RAM or commit for Qwen4 expert bank");
        using Cache = moe::ExpertCache;
        Cache::Preload source{TextWeights::records,256,Nvfp4Record::raw,TextWeights::bank,
            [this](size_t i,std::span<uint8_t> dst) { weights_.preload(i,dst); }};
        Cache::MigrationConfig migration{p.protection,p.slots*Nvfp4Record::stride};
        migration.early_demand = p.early_demand;
        migration.reclaim_banks = p.reclaim_banks;
        migration.precleared = p.precleared;
        migration.group_decode = p.group_decode;
        migration.query_demand = p.query_demand;
        migration.mapped_status = p.mapped_status;
        migration.early_shared = p.early_shared;
        migration.graph_decode = p.graph_decode;
        migration.native_experts = (p.native_graphs & 4) != 0;
        migration.routing = p.fusion & 7680;
        migration.inline_scales = (p.fusion & 8) != 0;
        migration.split_decode = p.split_decode;
        migration.skip_merge_clear = p.skip_merge_clear;
        migration.async_route = p.async_route;
        migration.defer_status = p.defer_status;
        migration.direct_budget = p.pinned_experts ? p.expert_pin : 0;
        migration.elastic = p.dynamic_budget;
        budget_.emplace(p.vram_budget,p.vram_bytes,p.ram_bytes,p.ram_budget,p.pinned_bytes,p.pinned_budget,
                        Nvfp4Record::stride,p.slots,p.kv_slots,10*((config.max_context_length+15)/16));
        if (p.dynamic_budget) session_.on_boundary=[this](size_t pos,size_t rows){ balance(pos,rows); };
        migration.replicate = p.residency == ExpertResidency::replicated;
        migration.stream_layers = p.transfer == ExpertTransfer::eager || p.transfer == ExpertTransfer::late;
        migration.eager = p.transfer == ExpertTransfer::eager;
        HybridConfig hybrid{mode_,8,p.teams,p.threads};
        const auto expert_start = Clock::now();
        experts_ = std::make_unique<ExclusiveExperts>(source,p.slots,migration,hybrid);
        const auto load_ms = std::chrono::duration<double,std::milli>(Clock::now()-expert_start).count();
        weights_.release_preload();
        if (auto* wave=experts_->wave16(); wave && !wave->gate.empty()) {
            for (int l=0;l<40;++l) {
                const auto& w=weights_.dense.at("model.language_model.layers."+std::to_string(l)+".mlp.gate.weight");
                if (w.count()!=256*2048) throw std::invalid_argument("Invalid CPU router shape");
                CUDA_CHECK_THROW(cudaMemcpy(wave->gate.data()+l*256*2048,w.get(),256*2048*sizeof(uint16_t),
                                            cudaMemcpyDeviceToHost));
            }
        }
        generation_ = std::make_unique<Generation>(session_,reader_,weights_.hash,weights_.scale,*experts_,
            [this](const std::string& key) {
                const auto& w = weights_.dense.at(key);
                return MixView<const __nv_bfloat16>{w.get(),w.count()};
            },p.native_graphs,p.fusion);
        if (experts_->device_bytes() != p.slots*Nvfp4Record::stride ||
            session_.pinned_bytes()+experts_->pinned_bytes() != p.pinned_bytes)
            throw std::runtime_error("Qwen4 allocation differs from planned staging or expert residency");
        size_t free = 0, total = 0;
        CUDA_CHECK_THROW(cudaMemGetInfo(&free,&total));
        PROCESS_MEMORY_COUNTERS_EX pm{};
        if (!K32GetProcessMemoryInfo(GetCurrentProcess(),reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&pm),sizeof(pm)))
            throw std::runtime_error("Cannot verify Qwen4 process commit");
        if (pm.PrivateUsage>p.commit_budget)
            throw std::runtime_error("Qwen4 Windows commit exceeded. Lower --ctx or raise --ram-mib");
        if (p.diagnostics) {
                const auto current = session_.pinned_bytes()+experts_->pinned_bytes();
                std::printf("[pinned] requested=%zu budget=%zu committed=%zu current=%zu peak=%zu "
                            "expert=%zu kv=%zu workspace=%zu other=%zu load_only=%zu verified=%zu "
                            "available_before=%llu headroom=%zu peak_rss=%zu peak_commit=%zu expert_load_ms=%.3f\n",
                            p.pinned_bytes,p.pinned_budget,current,current,(std::max)(current,TextWeights::upload_bytes),
                            p.expert_pin,p.kv_pin,p.workspace_pin,p.other_pin,TextWeights::upload_bytes,
                            experts_->stats().verified_records,host.ullAvailPhys,8192*MiB,pm.PeakWorkingSetSize,
                            pm.PeakPagefileUsage,load_ms);
                std::printf("[memory] gpu_total=%zu gpu_free=%zu process_rss=%zu process_commit=%zu\n",
                            total,free,pm.WorkingSetSize,pm.PrivateUsage);
        }
        if (free < p.reserve_mib*MiB)
            throw std::runtime_error("Qwen4 VRAM reserve exhausted. Reduce expert slots or close other GPU workloads");
    }

    size_t position() const noexcept override { return generation_->position(); }
    void reset() override {
        generation_->reset();
        if (config_.q4->dynamic_budget) balance(0,0);
        closed_=false;
    }

    GenerationResult generate(std::string_view user,const TokenStream& stream,std::stop_token stop) override {
        const bool resume = user.empty();
        const auto ids = resume ? std::vector<uint32_t>{} :
                         position() ? chat_.continuation(std::string(user),closed_)
                                    : initial_prompt(config_,chat_,user);
        // API clients reserve the entire requested reply by default. In
        // fit mode only the reply ceiling may shrink, never the prompt.
        const auto remaining = config_.max_context_length - position();
        if (ids.size() >= remaining)
            throw std::out_of_range("Qwen4 needs " + std::to_string(ids.size()) +
                " prompt positions and room for a reply. Remaining positions: " +
                std::to_string(remaining) + ". Shorten the message or /reset");
        const auto allowance = config_.q4->fit_generation ?
            (std::min)(config_.max_new_tokens, remaining - ids.size()) : config_.max_new_tokens;
        GenerationResult turn;
        turn.prompt_tokens = ids.size();
        auto check = [&] { if (stop.stop_requested()) throw OperationCancelled("Cancelled Q4 turn"); };
        const auto& plan = *config_.q4;
        Generation::Timing timing{plan.diagnostics};
        const auto before = plan.diagnostics ? experts_->stats() : moe::CacheStats{};
        const auto initial_kv = session_.kv_stats();
        const auto start = Clock::now();
        try {
            check();
            const auto result = generation_->generate(ids,allowance,[&](uint32_t token) {
                check();
                const auto bytes = chat_.decode(token);
                turn.text += bytes;
                if (stream) stream(token,bytes);
                check();
            },stop,{},mode_,mode_,{},config_.temperature,config_.top_p,config_.top_k,config_.seed,&timing,resume);
            closed_ = result.eos && result.terminal == 248046;
            turn.eos = result.eos;
            turn.generated_tokens = result.tokens.size();
        } catch (const OperationCancelled&) {
            GenerationResult cancelled;
            cancelled.cancelled = true;
            return cancelled;
        }
        using Ms = std::chrono::duration<double,std::milli>;
        turn.prefill_ms = Ms(timing.ready-start).count();
        turn.decode_ms = Ms(Clock::now()-timing.ready).count();
        if (plan.diagnostics) {
            const auto& mid = timing.prefilled;
            const auto after = experts_->stats();
            const auto k=session_.kv_stats();
            turn.kv_requests=k.requests-initial_kv.requests;
            turn.kv_hits=k.hits-initial_kv.hits;
            turn.kv_faults=k.faults-initial_kv.faults;
            turn.kv_ns=k.fault_ns-initial_kv.fault_ns;
            turn.kv_h2d=k.h2d-initial_kv.h2d;
            turn.kv_d2h=k.d2h-initial_kv.d2h;
            turn.kv_payload=k.payload_h2d-initial_kv.payload_h2d;
            turn.predicted=k.prefetches-initial_kv.prefetches;
            turn.useful=k.useful-initial_kv.useful;
            turn.tiled=k.tiled_queries-initial_kv.tiled_queries;
            turn.kv_device=session_.kv_budget().device;
            turn.expert_device=experts_->device_bytes();
            turn.changes=budget_->changes;
            turn.failures=budget_->failures;
            turn.expert_wait_ns=after.demand_wait_ns-before.demand_wait_ns;
            turn.physical_width = (std::min)({ids.size(),plan.chunk,plan.prefill_width});
            turn.ttft_ms = Ms(timing.selected-start).count();
            turn.first_decode_ms = timing.first_decode_ms;
            turn.prefill_hits = mid.hits-before.hits;
            turn.prefill_misses = mid.misses-before.misses;
            turn.prefill_saved = mid.grouped_savings-before.grouped_savings;
            turn.prefill_upload = mid.upload_bytes-before.upload_bytes;
            turn.prefill_download = mid.download_bytes-before.download_bytes;
            turn.stream_bytes = mid.stream_bytes-before.stream_bytes;
            turn.stream_useful_bytes = mid.stream_useful_bytes-before.stream_useful_bytes;
            turn.stream_wait_ns = mid.stream_wait_ns-before.stream_wait_ns;
            turn.direct_bytes=after.direct_bytes-mid.direct_bytes;
            turn.staged_bytes=after.staged_bytes-mid.staged_bytes;
            turn.decode_hits = after.hits-mid.hits;
            turn.decode_misses = after.misses-mid.misses;
            turn.decode_upload = after.upload_bytes-mid.upload_bytes;
            turn.decode_download = after.download_bytes-mid.download_bytes;
        }
        return turn;
    }
};
} // namespace

std::unique_ptr<Backend> make_q4_backend(const EffectiveConfig& config) {
    return std::make_unique<Q4Backend>(config);
}
} // namespace blackwell::inference_detail

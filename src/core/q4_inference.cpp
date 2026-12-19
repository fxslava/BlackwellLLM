#include "inference_backend.h"
#include "q4_chat.h"
#include "q4_generation.h"
#include "q4_weights.h"
#include <chrono>
#include <windows.h>

namespace blackwell::inference_detail {
namespace {
using namespace qwen4;
using Clock = std::chrono::steady_clock;
constexpr size_t MiB = 1u << 20;
struct Cancelled {};

KvMode storage(KvStorage value) {
    switch (value) {
    case KvStorage::gpu: return KvMode::gpu;
    case KvStorage::ram: return KvMode::ram;
    case KvStorage::gpu_int8: return KvMode::gpu_int8;
    case KvStorage::ram_int8: return KvMode::ram_int8;
    case KvStorage::legacy: return KvMode::legacy;
    }
    throw std::invalid_argument("Invalid Qwen4 KV mode");
}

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
    if (minimum > config.max_context_length - config.max_new_tokens)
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
public:
    explicit Q4Backend(const EffectiveConfig& config)
        : config_(config),
          mode_(config.q4->schedule == Execution::gpu ? HybridMode::gpu :
                config.q4->schedule == Execution::dynamic ? HybridMode::dynamic : HybridMode::first),
          chat_(config.model_dir), weights_(checked_model_path(config,chat_)),
          session_(static_cast<int>(config.max_context_length),
                   config.q4->arithmetic == ArithmeticMode::bf16 ? Arithmetic::bf16 : Arithmetic::ordered,
                   storage(config.q4->kv),config.q4->chunk) {
        const auto& p = *config.q4;
        reader_.configure(weights_.parts,p.ple == PleStorage::ram ? NgramMode::Ram :
                          p.ple == PleStorage::ssd ? NgramMode::Ssd : NgramMode::Hybrid,p.ple_bytes);
        MEMORYSTATUSEX host{};
        host.dwLength = sizeof(host);
        if (!GlobalMemoryStatusEx(&host) ||
            (std::min)(host.ullAvailPhys,host.ullAvailPageFile) < TextWeights::bank + (8192+96)*MiB)
            throw std::runtime_error("Insufficient available RAM or commit for Qwen4 expert bank");
        using Cache = moe::ExpertCache;
        Cache::Preload source{TextWeights::records,256,Nvfp4Record::raw,TextWeights::bank,
            [this](size_t i,std::span<uint8_t> dst) { weights_.preload(i,dst); }};
        Cache::MigrationConfig migration{p.protection,p.slots*Nvfp4Record::stride};
        HybridConfig hybrid{mode_,8,p.teams,p.threads};
        experts_ = std::make_unique<ExclusiveExperts>(source,p.slots,migration,hybrid);
        generation_ = std::make_unique<Generation>(session_,reader_,weights_.hash,weights_.scale,*experts_,
            [this](const std::string& key) {
                const auto& w = weights_.dense.at(key);
                return MixView<const __nv_bfloat16>{w.get(),w.count()};
            });
        if (experts_->device_bytes() != p.slots*Nvfp4Record::stride ||
            session_.pinned_bytes()+experts_->pinned_bytes() != p.pinned_bytes)
            throw std::runtime_error("Qwen4 allocation differs from planned staging or expert residency");
        size_t free = 0, total = 0;
        CUDA_CHECK_THROW(cudaMemGetInfo(&free,&total));
        if (free < 1536*MiB)
            throw std::runtime_error("Qwen4 VRAM reserve exhausted. Reduce expert slots or close other GPU workloads");
    }

    size_t position() const noexcept override { return generation_->position(); }
    void reset() override { generation_->reset(); closed_ = false; }

    GenerationResult generate(std::string_view user,const TokenStream& stream,std::stop_token stop) override {
        const auto ids = position() ? chat_.continuation(std::string(user),closed_)
                                    : initial_prompt(config_,chat_,user);
        GenerationResult turn;
        turn.prompt_tokens = ids.size();
        auto check = [&] { if (stop.stop_requested()) throw Cancelled{}; };
        const auto start = Clock::now();
        auto ready = start;
        size_t rows = 0;
        // A typed exception triggers Generation's history replay. Never turn
        // a device error or a failed replay into a successful cancellation.
        auto trace = [&](int,const char* op,const void*,size_t) {
            check();
            if (std::string_view(op) == "logits" && ++rows == ids.size()) {
                CUDA_CHECK_THROW(cudaStreamSynchronize(nullptr));
                ready = Clock::now();
            }
        };
        try {
            check();
            const auto result = generation_->generate(ids,config_.max_new_tokens,[&](uint32_t token) {
                check();
                const auto bytes = chat_.decode(token);
                turn.text += bytes;
                if (stream) stream(token,bytes);
                check();
            },{},trace,mode_,mode_,{},config_.temperature,config_.top_p,config_.top_k,config_.seed);
            closed_ = result.eos && result.terminal == 248046;
            turn.eos = result.eos;
            turn.generated_tokens = result.tokens.size();
        } catch (const Cancelled&) {
            GenerationResult cancelled;
            cancelled.cancelled = true;
            return cancelled;
        }
        turn.prefill_ms = std::chrono::duration<double,std::milli>(ready-start).count();
        turn.decode_ms = std::chrono::duration<double,std::milli>(Clock::now()-ready).count();
        return turn;
    }
};
} // namespace

std::unique_ptr<Backend> make_q4_backend(const EffectiveConfig& config) {
    return std::make_unique<Q4Backend>(config);
}
} // namespace blackwell::inference_detail

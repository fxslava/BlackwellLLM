#include "inference_backend.h"
#include "blackwell/tokenizer.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace blackwell {
namespace {

using Clock = std::chrono::steady_clock;

void check_status(EngineStatus status, const char* op) {
    if (status != EngineStatus::Success)
        throw engine_error(status, std::string(op) + ": " + to_string(status));
}

std::unique_ptr<ITokenizer> chat_tokenizer(const std::string& root) {
    auto tokenizer = TokenizerFactory::create(root);
    if (!tokenizer->chat_template())
        throw std::invalid_argument("Interactive generation requires a supported chat template");
    return tokenizer;
}

GenerationResult cancelled() {
    GenerationResult result;
    result.cancelled = true;
    return result;
}

class DenseChat final : public inference_detail::Backend {
    const EffectiveConfig& config_;
    std::unique_ptr<ITokenizer> tokenizer_;
    BlackwellEngine engine_;
    std::vector<ChatMessage> history_;
    std::vector<int> committed_;
    bool valid_prefix_ = false;

public:
    explicit DenseChat(const EffectiveConfig& config)
        : config_(config), tokenizer_(chat_tokenizer(config.model_dir)),
          engine_(config.model_dir + "/model.safetensors.index.json", config.request, config.overrides) {}

    ModelCapabilities capabilities() const { return engine_.get_capabilities(); }

    size_t position() const noexcept override { return committed_.size(); }

    void reset() override {
        valid_prefix_ = false;
        engine_.reset_state();
        history_.clear();
        committed_.clear();
    }

    GenerationResult generate(std::string_view user, const TokenStream& stream,
                              std::stop_token stop) override {
        // Render history with the actual checkpoint template. In particular,
        // Qwen3.5 can omit the reasoning block of a completed assistant turn.
        auto messages = history_;
        if (messages.empty()) {
            const auto system = config_.system_prompt.value_or(
                "You are a helpful, smart, and concise AI assistant.");
            if (!system.empty()) messages.push_back({"system", system});
        }
        messages.push_back({"user", std::string(user)});
        auto ids = tokenizer_->apply_chat_template(messages, true);
        const auto capacity = config_.max_context_length;
        if (ids.empty() || ids.size() > capacity || config_.max_new_tokens > capacity - ids.size())
            throw std::out_of_range("Chat exceeds context capacity; reset or reduce max new tokens");
        ids.reserve(ids.size() + config_.max_new_tokens);
        const bool reuse = valid_prefix_ && committed_.size() < ids.size() &&
            std::equal(committed_.begin(), committed_.end(), ids.begin());
        size_t pos = reuse ? committed_.size() : 0;
        GenerationResult result;
        result.prompt_tokens = ids.size() - pos;

        // Only commit host history after a complete turn. Cancellation or an
        // exception leaves valid_prefix_ false, so the next attempt also
        // resets recurrent state and re-prefills from committed history.
        valid_prefix_ = false;
        if (!reuse) engine_.reset_state();
        const auto begin = Clock::now();
        int next = -1;
        while (pos < ids.size()) {
            if (stop.stop_requested()) return cancelled();
            const auto count = (std::min)(size_t{64}, ids.size() - pos);
            const bool final = pos + count == ids.size();
            check_status(engine_.prefill_status(ids.data() + pos, static_cast<int>(count),
                static_cast<int>(pos), final ? config_.temperature : 0.f,
                final ? config_.top_p : 1.f, 0, &next), "Dense prefill");
            pos += count;
        }
        const auto decode = Clock::now();
        result.prefill_ms = std::chrono::duration<double, std::milli>(decode - begin).count();
        std::string assistant;
        for (size_t step = 0; step < config_.max_new_tokens; ++step) {
            if (stop.stop_requested()) return cancelled();
            const int id = next;
            result.eos = tokenizer_->is_stop(id);
            if (!result.eos) {
                auto bytes = tokenizer_->decode(id);
                assistant += tokenizer_->is_special(id) ? tokenizer_->decode(id, true) : bytes;
                result.text += bytes;
                ++result.generated_tokens;
                if (stream) stream(static_cast<uint32_t>(id), bytes);
                if (stop.stop_requested()) return cancelled();
            }
            // Consume even the final token (including EOS) so continuation
            // and reported position agree with the committed sequence.
            const bool final = result.eos || step + 1 == config_.max_new_tokens;
            check_status(engine_.forward_status(id, static_cast<int>(pos),
                final ? 0.f : config_.temperature, final ? 1.f : config_.top_p,
                0, &next), "Dense decode");
            ids.push_back(id);
            ++pos;
            if (result.eos) break;
        }
        if (stop.stop_requested()) return cancelled();
        result.decode_ms = std::chrono::duration<double, std::milli>(Clock::now() - decode).count();
        messages.push_back({"assistant", std::move(assistant)});
        committed_.swap(ids);
        history_.swap(messages);
        valid_prefix_ = true;
        return result;
    }
};

} // namespace

struct InferenceSession::Impl {
    EffectiveConfig config;
    std::unique_ptr<inference_detail::Backend> backend;
    std::atomic_flag active{};

    explicit Impl(const ChatOptions& options) : config(resolve_chat(options)) {
        if (config.max_context_length > static_cast<size_t>((std::numeric_limits<int>::max)()))
            throw std::invalid_argument("Context capacity exceeds supported token index range");
        if (config.model.qwen4) {
#ifdef BLACKWELL_Q4_DRAFTS
            backend = inference_detail::make_q4_backend(config);
#else
            throw std::invalid_argument("Qwen4 requires a local BLACKWELL_Q4_DRAFTS=ON build");
#endif
        } else {
            auto dense = std::make_unique<DenseChat>(config);
            config.model.capabilities = dense->capabilities();
            backend = std::move(dense);
        }
    }

    struct Operation {
        Impl& owner;
        explicit Operation(Impl& session) : owner(session) {
            if (owner.active.test_and_set())
                throw std::logic_error("An inference session operation is already active");
        }
        ~Operation() { owner.active.clear(); }
    };
};

InferenceSession::InferenceSession(ChatOptions options)
    : impl_(std::make_unique<Impl>(options)) {}
InferenceSession::~InferenceSession() = default;
InferenceSession::InferenceSession(InferenceSession&&) noexcept = default;
InferenceSession& InferenceSession::operator=(InferenceSession&&) noexcept = default;

InferenceSession::Impl& InferenceSession::state() const {
    if (!impl_) throw std::logic_error("Moved-from inference session");
    return *impl_;
}

const EffectiveConfig& InferenceSession::effective() const { return state().config; }
size_t InferenceSession::position() const { return state().backend->position(); }

GenerationResult InferenceSession::generate(std::string_view user, const TokenStream& stream,
                                            std::stop_token stop) {
    auto& session = state();
    Impl::Operation operation(session);
    if (stop.stop_requested()) return cancelled();
    if (user.empty()) throw std::invalid_argument("Empty chat message");
    return session.backend->generate(user, stream, stop);
}

GenerationResult InferenceSession::continue_generation(const TokenStream& stream, std::stop_token stop) {
    auto& session = state();
    Impl::Operation operation(session);
    if (stop.stop_requested()) return cancelled();
    if (!session.config.model.qwen4) throw std::invalid_argument("Continuation requires Qwen4");
    // Empty user input is reserved internally for a continuation.
    return session.backend->generate({}, stream, stop);
}

void InferenceSession::reset() {
    auto& session = state();
    Impl::Operation operation(session);
    session.backend->reset();
}

} // namespace blackwell

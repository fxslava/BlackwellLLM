#include "q4_chat.h"
#ifdef BLACKWELL_Q4_DRAFTS
#include "tokenizer/unicode.h"
#include <fstream>
#include <icu.h>
#include <memory>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace blackwell::qwen4 {
namespace {

constexpr int base = 248044, vocab = 248320;
constexpr int start = 248045, end = 248046, think = 248068, close_think = 248069;
constexpr char pattern[] =
    R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";

TiktokenModelData load(const std::string& root) {
    std::ifstream config(root + "/tokenizer_config.json");
    const auto meta = nlohmann::json::parse(config);
    if (meta.at("tokenizer_class") != "Qwen4Tokenizer" || meta.at("pretokenize_regex") != pattern ||
        meta.at("add_bos_token") != false || !meta.at("bos_token").is_null() ||
        meta.at("pad_token") != "<|endoftext|>" || meta.at("eos_token") != "<|im_end|>")
        throw std::invalid_argument("Unsupported Q4 tokenizer");

    auto data = TiktokenTokenizer::load_rank_file(root + "/tiktoken.model");
    if (data.decoder.size() != base) throw std::invalid_argument("Q4 rank count");
    const auto& added = meta.at("added_tokens_decoder");
    size_t found = 0;
    for (int id = base; id < vocab; ++id) {
        const auto key = std::to_string(id);
        const auto it = added.find(key);
        if (it != added.end()) ++found;
        const auto text = it == added.end() ? "<|reserved_token_" + key + "|>"
                                            : it->at("content").get<std::string>();
        if (text.empty() || !data.specials.emplace(text,id).second)
            throw std::invalid_argument("Invalid Q4 special token");
    }
    if (found != added.size() || data.specials.at("<|endoftext|>") != base ||
        data.specials.at("<|im_start|>") != start || data.specials.at("<|im_end|>") != end ||
        data.specials.at("<think>") != think || data.specials.at("</think>") != close_think)
        throw std::invalid_argument("Q4 control ID mismatch");
    return data;
}

// Match Python strip() only on historical assistant content. Validate all
// data before ICU can replace malformed UTF-8 with a replacement character.
std::string checked_text(const std::string& text, bool trim) {
    std::string result;
    size_t begin = text.size(), last = 0;
    for (auto cp : unicode::decode_utf8(text)) {
        if (cp > 0x10ffff || (cp >= 0xd800 && cp <= 0xdfff))
            throw std::invalid_argument("Invalid Q4 Unicode scalar");
        const auto pos = result.size();
        unicode::append_utf8(result,cp);
        if (!unicode::is_whitespace(cp) && !(cp >= 0x1c && cp <= 0x1f)) {
            if (last == 0) begin = pos;
            last = result.size();
        }
    }
    if (result != text) throw std::invalid_argument("Invalid Q4 UTF-8");
    if (!trim) return result;
    return last ? result.substr(begin, last - begin) : std::string{};
}

} // namespace

Chat::Chat(const std::string& root, std::string effort)
    : ranks_(load(root), nullptr), effort_(std::move(effort)) {}

std::string Chat::decode(uint32_t id) const {
    if (id >= vocab) throw std::out_of_range("Q4 token");
    return ranks_.decode(static_cast<int>(id), true);
}

static std::vector<uint32_t> format_turns(const TiktokenTokenizer& ranks,
        const TextTurns& messages, bool initial, bool closed, std::string_view effort) {
    if (effort != "off" && effort != "low" && effort != "high" && effort != "xhigh")
        throw std::invalid_argument("Unsupported Q4 reasoning effort");
    if (messages.empty() || messages.back().first != "user")
        throw std::invalid_argument("Q4 chat requires a final user message");

    UErrorCode status = U_ZERO_ERROR;
    std::unique_ptr<URegularExpression, decltype(&uregex_close)> regex(
        uregex_openC(pattern, 0, nullptr, &status), uregex_close);
    if (U_FAILURE(status) || !regex) throw std::runtime_error("Q4 pretoken regex");
    std::vector<int> ids;
    auto literal = [&](const std::string& text) {
        if (text.empty()) return;
        // UText exposes the original byte offsets, including non-BMP text.
        std::unique_ptr<UText, decltype(&utext_close)> input(
            utext_openUTF8(nullptr, text.data(), static_cast<int64_t>(text.size()), &status), utext_close);
        if (U_FAILURE(status) || !input) throw std::runtime_error("Q4 text");
        uregex_setUText(regex.get(), input.get(), &status);
        int64_t pos = 0;
        while (uregex_findNext(regex.get(), &status)) {
            auto next = uregex_end64(regex.get(), 0, &status);
            if (uregex_start64(regex.get(), 0, &status) != pos || next <= pos || U_FAILURE(status))
                throw std::runtime_error("Q4 pretoken gap");
            ranks.bpe_encode_piece(std::string_view(text).substr(size_t(pos), size_t(next-pos)), ids);
            pos = next;
        }
        if (U_FAILURE(status) || size_t(pos) != text.size()) throw std::runtime_error("Q4 pretoken tail");
    };
    auto role = [&](const std::string& name) {
        ids.push_back(start);
        literal(name + "\n");
        if (name == "assistant") ids.push_back(think);
    };
    auto turn = [&](const std::string& name, const std::string& content) {
        role(name);
        if (name == "assistant") ids.push_back(close_think);
        literal(checked_text(content, name == "assistant"));
        ids.push_back(end);
        literal("\n");
    };
    if (initial) {
        turn("system", "Reasoning effort is set to " + std::string(effort) + ".");
    } else {
        if (!closed) ids.push_back(end);
        literal("\n");
    }
    for (const auto& [name, content] : messages) {
        if (name != "system" && name != "user" && name != "assistant")
            throw std::invalid_argument("Unsupported Q4 role");
        turn(name, content);
    }
    role("assistant");
    if (effort == "off") ids.push_back(close_think);
    return {ids.begin(), ids.end()};
}

std::vector<uint32_t> encode_chat(const TiktokenTokenizer& ranks, const TextTurns& messages,
                                  std::string_view effort) {
    return format_turns(ranks, messages, true, false, effort);
}

std::vector<uint32_t> Chat::continuation(const std::string& user, bool closed) const {
    return format_turns(ranks_, {{"user",user}}, false, closed, effort_);
}

} // namespace blackwell::qwen4
#endif

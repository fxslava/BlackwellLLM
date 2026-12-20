#pragma once
#ifdef BLACKWELL_Q4_DRAFTS
#include "tokenizer/tiktoken_tokenizer.h"
#include <utility>

namespace blackwell::qwen4 {

using TextTurns = std::vector<std::pair<std::string, std::string>>;

// Text only, reasoning effort off by default. Control IDs are emitted separately from
// ordinary content, so flattening to a string before BPE is not equivalent.
std::vector<uint32_t> encode_chat(const TiktokenTokenizer& ranks, const TextTurns& messages,
                                  std::string_view effort = "off");

class Chat {
    TiktokenTokenizer ranks_;
    std::string effort_;

public:
    explicit Chat(const std::string& root, std::string effort = "off");
    std::vector<uint32_t> encode(const TextTurns& messages) const {
        return encode_chat(ranks_, messages, effort_);
    }
    // Incremental template suffix after a committed assistant turn.
    std::vector<uint32_t> continuation(const std::string& user, bool closed) const;
    // Token bytes may end in a partial UTF-8 code point.
    std::string decode(uint32_t id) const;
};

} // namespace blackwell::qwen4
#endif

# Interactive Qwen history can diverge from a replay

**Open · P2 · proposed owner** CLI and native chat maintainers. Source finding at `88f1291`, pending runtime reproduction.

With a supported dense Qwen thinking model, run interactive `blackwell_llm`, obtain a response containing a completed thinking block, then send another user message. Capture the input IDs for the second turn and compare the cached history against a fresh rendering of the same visible conversation.

Expected behavior is the canonical assistant close and newline, with prior reasoning removed as in `src/core/tokenizer/chat_template.cpp:84–122`. In `src/apps/main.cpp:578–618` the CLI forwards sampled tokens into KV, forwards the stop, and appends the next encoded turn. It has no step to remove the previous thinking tokens or supply the missing separator. The tokenizer test at `tests/integration/test_tokenizer_golden.cpp:258–269` rebuilds history and cannot detect the retained cache difference.

Use a fresh session with canonical history until fixed. Verify a two-turn trace with and without a thinking block and with both stop IDs. Use reset and replay only through supported capabilities. Keep this separate from [template discovery](qwen-moe-chat-template.md) and from the public refusal to generate on partial MoE.

# Standalone Qwen chat template is missing from tokenizer output

Open · Owner `coder-chat` · Review `contract-guardian`

**Affected callers** include the CLI, playground and applications that use the
tokenizer's conversation formatter. Raw token IDs work for the decoder fixtures.

**Reproduce** with the local Qwen3.6-35B-A3B folder. Run
`blackwell_llm --model F:/AI/models/Qwen3.6-35B-A3B --ctx 128 --serve`.
The tokenizer prints `template=none` before the expected Wave 1 engine refusal.
The checkpoint supplies `chat_template.jinja` separately. The tokenizer factory
only looks for an embedded `tokenizer_config.json.chat_template`. Generic ChatML
also omits the model's thinking cue.

**Current workaround** uses fixed token IDs in white-box tests. Keep production
generation unavailable for this partial checkpoint. Never emulate a successful
response from a missing template or model.

**Acceptance** requires a checkpoint-specific native adapter for the standalone
template, while preserving embedded-template behavior. Compare Unicode and
multi-turn prompts with thinking enabled and disabled against the local reference.
Check both stop IDs (248046 and 248044), COM two-call UTF-8 sizing, and consistent
prompt construction across CLI, playground and overlay. Exercise these checks
independently of loading decoder weights.

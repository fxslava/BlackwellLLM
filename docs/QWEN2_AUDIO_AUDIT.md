# Qwen2-Audio — architectural gap analysis

**Status:** research / audit only. No code lands from this document.
**Scope:** what it would take for `blackwell_core` + `blackwell_audio` to run
`Qwen/Qwen2-Audio-7B-Instruct` alongside the current shipping target
`fixie-ai/ultravox-v0_5-llama-3_1-8b` (whisper-large-v3-turbo encoder + Ultravox SwiGLU
projector + Llama-3.1-8B-AWQ).

**Provenance.** Every geometry number below was read from the published checkpoint on
2026-07-31 (`config.json`, `model.safetensors.index.json`, `preprocessor_config.json`,
`tokenizer_config.json`, the HF `safetensors` param census) or from the reference
implementation in `transformers/models/qwen2_audio/`. Numbers *derived* rather than read
are marked **(derived)** and carry their arithmetic. Nothing here has been run against a
local checkpoint — see §7 for the verification list that must precede any implementation.

---

## 0. Verdict

| Area | Gap | Effort |
|---|---|---|
| Text decoder kernels | **None of substance.** Qwen2 is already a first-class family: `has_qkv_bias`, ChatML template, Qwen2 byte-level BPE all exist and are exercised by Qwen2.5 | ~0 |
| RoPE / `evict_head(Δ)` | **None.** Vanilla RoPE, `rope_theta = 10000`, no `rope_scaling`. The eviction identity holds *more* trivially than for Llama-3.1 | 0 |
| Audio tower | **None.** Qwen2-Audio's `audio_tower` is geometry-identical to the Whisper encoder we already run graph-captured | ~0 |
| Projector | New, but *smaller*: one biased `Linear` + an `AvgPool1d(2)`. Replaces a 6-stage graph with a 2-stage one | S |
| Config / weight loading | `ConfigLoader` **throws** on this `config.json`; three tensor-prefix assumptions are wrong | S |
| Prompt assembly | Placeholder is *repeated* N times, not spliced once. Injector contract changes | S |
| **VRAM budget** | **Blocking.** MHA (no GQA) × fp32 KV × 25 soft-tokens/s, on a checkpoint with no quantized release | **L — see §6** |

The engine is far closer to Qwen2-Audio than the "new model family" framing suggests. The
work is almost entirely in loading and memory, not in kernels.

---

## 1. LLM core differences

### 1.1 The published config is incomplete — and that is the first thing that breaks

`config.json` for `Qwen2-Audio-7B-Instruct` is, verbatim:

```json
{
  "architectures": ["Qwen2AudioForConditionalGeneration"],
  "audio_config": {
    "model_type": "qwen2_audio_encoder", "num_mel_bins": 128, "encoder_layers": 32,
    "encoder_attention_heads": 20, "encoder_ffn_dim": 5120, "d_model": 1280,
    "activation_function": "gelu", "scale_embedding": false, "max_source_positions": 1500
  },
  "audio_token_index": 151646,
  "model_type": "qwen2_audio",
  "text_config": {
    "bos_token_id": 151643, "eos_token_id": 151645, "intermediate_size": 11008,
    "max_position_embeddings": 8192, "model_type": "qwen2", "rope_theta": 10000,
    "rms_norm_eps": 1e-5, "sliding_window": 32768, "torch_dtype": "bfloat16",
    "use_mrope": false, "vocab_size": 156032
  },
  "vocab_size": 156032
}
```

Note what is **absent** from `text_config`: `hidden_size`, `num_hidden_layers`,
`num_attention_heads`, `num_key_value_heads`, `tie_word_embeddings`, `attention_bias`.
The HF loader silently fills them from `Qwen2Config`'s Python dataclass defaults. Our
loader does not have that fallback: `src/core/config.cpp:73` reads `t.at("hidden_size")`,
which **throws `nlohmann::json::out_of_range` before any capability check runs**. This is
the first failure anyone attempting the port will hit, and it is not a model-architecture
problem at all.

The resolved geometry is therefore the `Qwen2Config` defaults, **(derived)**:

| Field | Value | Source |
|---|---|---|
| `hidden_size` | 4096 | `Qwen2Config` default |
| `num_hidden_layers` | 32 | `Qwen2Config` default |
| `num_attention_heads` | 32 | `Qwen2Config` default |
| `num_key_value_heads` | **32** | `Qwen2Config` default |
| `head_dim` | 128 | 4096 / 32 |
| `intermediate_size` | 11008 | config.json |
| `vocab_size` | 156032 | config.json |
| `tie_word_embeddings` | false | `Qwen2Config` default |

**Corroboration.** These defaults are not a guess — they reproduce the published parameter
count exactly. HF reports 8,397,094,912 BF16 params:

```
embed_tokens   156032 × 4096                       =   639.1 M
lm_head        156032 × 4096  (untied)             =   639.1 M
per layer      4×4096² (qkvo) + 3×4096×11008 (mlp) =   202.4 M   ×32 = 6 476.9 M
audio_tower    whisper-large-v3 encoder            ≈   637.0 M
projector      1280 × 4096 + 4096                  =     5.2 M
                                                     ─────────
                                                     ≈ 8 397 M   ✓
```

Any other `hidden_size`/`num_hidden_layers` combination misses this by hundreds of
millions. **The text backbone is Qwen-7B geometry, not Qwen2-7B geometry** — Qwen2-7B is
hidden 3584 / 28 layers / 4 KV heads / intermediate 18944. Do not import Qwen2-7B numbers
by name association; the Qwen2-Audio paper builds on Qwen-7B and reuses the `qwen2`
*modeling class*, which is what `text_config.model_type` records.

### 1.2 Head-to-head with Llama-3.1-8B (our current backbone)

| | Llama-3.1-8B | Qwen2-Audio LLM | Consequence for us |
|---|---|---|---|
| hidden / layers | 4096 / 32 | 4096 / 32 | identical |
| attn heads : KV heads | 32 : 8 (GQA 4:1) | **32 : 32 (MHA, 1:1)** | **4× KV cache per token** — §6 |
| head_dim | 128 | 128 | identical; `head_dim/2 = 64 ≤ 1024` so every RoPE/evict launch contract still holds |
| intermediate | 14336 | 11008 | `11008 % 4 == 0`; SwiGLU/GEMV tiling unaffected |
| norm | RMSNorm, eps 1e-5 | RMSNorm, eps 1e-5 | identical; `norm_add_unit_offset` stays false (that is Qwen3.5-only) |
| MLP | SwiGLU (gate/up/down) | SwiGLU (gate/up/down) | identical |
| **qkv bias** | none | **q/k/v have bias; o_proj does not** | already handled |
| vocab | 128256 | 156032 | see below |
| RoPE θ | 500000 + `llama3` scaling | 10000, **no scaling** | strictly simpler — §2 |
| max positions | 131072 | 8192 | see §6 |

**Kernel adjustments required: essentially none.**

- **QKV bias** is already a supported axis. `ModelConfig::has_qkv_bias`
  (`include/blackwell/config.h:45`) is consumed at three sites in
  [`engine.cpp`](src/core/engine.cpp) (lines 365, 896, 1290), and
  [`bf16_linear_bias.cu`](src/kernels/bf16_linear_bias.cu) exists precisely for this. The
  detection heuristic at `src/core/config.cpp:134` — `attention_bias` absent ⇒ true when
  `model_type == "qwen2"` — already fires correctly here, because `text_config.model_type`
  *is* `"qwen2"` and `attention_bias` *is* omitted. This was written for Qwen2.5 and
  happens to be exactly right for Qwen2-Audio.
- **MHA is not a new code path.** `num_attention_heads % num_key_value_heads == 0` is the
  only structural constraint (`config.cpp:84`); a 1:1 ratio is the degenerate GQA case the
  attention kernels already handle. It is a *memory* problem, not a correctness problem.
- **Vocab 156032** is benign for tiling: `156032 = 128 × 1219`, so the AWQ/BF16 GEMV
  epilogue and `launch_argmax_kernel` / `sample_top_p` (`src/kernels/sampling.cuh`) take it
  as a plain `vocab_size` parameter. It costs 22 % more logit bandwidth per token than
  Llama-3's 128256 and 1.25 GB of untied embedding+lm_head weight in BF16.
- **`sliding_window: 32768` is present but inert** — `Qwen2Config.use_sliding_window`
  defaults to false and the key is absent, so `config.cpp:189`'s hard throw does not fire.
  Worth an explicit comment when the loader is touched: a future checkpoint that *sets*
  `use_sliding_window` would be rejected, correctly.

The real loader work is prefix resolution (§5), not kernels.

---

## 2. RoPE compatibility and `evict_head(Δ)`

**Answer: yes, unconditionally. Qwen2-Audio is the easiest possible case for T3.**

`text_config` declares `"rope_theta": 10000` and carries **no `rope_scaling` key at all**,
and `"use_mrope": false`. There is no dynamic NTK, no YaRN, no `llama3` band rescaling —
just vanilla `rotate_half` with a θ=10⁴ frequency ladder. Our `RopeScaling`
(`src/kernels/rope.cuh:16`) default-constructs to `enabled = 0`, which is the exact
identity path, so `launch_kv_evict_head(..., rope_theta = 10000.0f, RopeScaling{})` is the
correct call.

The eviction identity documented in [`kv_evict.cuh:27-38`](src/kernels/kv_evict.cuh)
requires one property and one property only:

> `freq` is a pure function of (channel, head_dim, rope_theta, scaling) — there is no
> position in it.

Qwen2-Audio satisfies this trivially, because there is no scaling function to reason about
at all. `angle = pos · freq_j` is exactly linear in `pos`, rotations about a fixed axis
compose by adding angles, and rotating a cached key by `−Δ·freq_j` yields precisely the key
that would have been written at `pos − Δ`. V carries no phase and is a pure copy. This is
*strictly simpler* than the Llama-3.1 case we already ship, where the identity survives
only because `apply_rope_scaling` rescales frequencies without introducing a position term.

**What would break it, for the record.** The linearity argument fails for *dynamic* NTK,
where `base` is recomputed from the current sequence length: every cached key was then
rotated on a different frequency ladder than the one in effect at eviction time, so no
single `−Δ·freq` correction exists and the cache would have to be re-rotated per-key
against its own historical base. **Static** YaRN is *not* in this category — it fixes the
ladder once from `factor` and `original_max_position_embeddings`, so `angle = pos · freq′`
stays linear and `evict_head` remains exact (the `mscale` attention-temperature term is a
softmax scalar and never touches the cache). If a long-context Qwen2 variant with a static
`rope_scaling: {"rope_type": "yarn"}` block ever becomes the target, the work is
implementing the YaRN frequency transform in `apply_rope_scaling` — the eviction kernel
itself needs nothing. Today `config.cpp:181` warns loudly and falls back to vanilla for any
non-`llama3` scaling, which is the right behaviour.

One caveat that is *not* about RoPE: the frozen-prefix argument in `kv_evict.cuh` assumes
rows `[0, keep_from)` are an attention sink anchored at true position 0. With Qwen2-Audio
the prefix will typically include a `<|audio_bos|> … <|audio_eos|>` block, which is fine —
but note that `max_position_embeddings` is **8192**, not 131072. The sliding window has far
less headroom before eviction becomes mandatory rather than optional (§6).

---

## 3. Audio tower and projector

### 3.1 Audio tower — it is the encoder we already run

`audio_config` is `num_mel_bins: 128`, `d_model: 1280`, `encoder_layers: 32`,
`encoder_attention_heads: 20`, `encoder_ffn_dim: 5120`, `max_source_positions: 1500`,
GELU. Compare `WhisperEncoderConfig` (`src/audio/whisper_encoder.h:48`):

```cpp
int num_mel_bins = 128; int d_model = 1280; int num_layers = 32;
int num_heads = 20;     int ffn_dim = 5120; int max_source_positions = 1500;
```

**Field-for-field identical.** Both are the whisper-large-v3 encoder. The feature extractor
matches too — `preprocessor_config.json` is a stock `WhisperFeatureExtractor`
(`feature_size: 128`, `n_fft: 400`, `hop_length: 160`, `sampling_rate: 16000`,
`chunk_length: 30`, `nb_max_frames: 3000`), which is what our log-mel DSP already
produces. Tensor names even share the Ultravox prefix: `audio_tower.conv1.weight`, etc.

The graph-captured, bucketed `WhisperEncoder` — including `enc_pos_offset` for streaming
slices — transfers as-is. **No new encoder work.**

*One parity caveat.* The reference builds an additive padding mask from
`feature_attention_mask` and passes it into the tower's bidirectional self-attention
(`attn_weights = attn_weights + attention_mask`). Our bucketed forward zero-pads to the
bucket width and attends **unmasked** over the padding, trusting a valid prefix
(`valid_output_frames()`). For Ultravox this was accepted; for a Qwen2-Audio parity test it
must be measured, because the reference dumps will have been produced *with* the mask. If
the divergence matters, the fix is a per-bucket additive mask baked into the captured graph
— cheap, but it is real work and it is easy to miss.

### 3.2 Projector — trivially simpler than Ultravox's

The reference is two ops:

```python
# Qwen2AudioEncoder.forward, after the 32 layers:
hidden_states = hidden_states.permute(0, 2, 1)
hidden_states = self.avg_pooler(hidden_states)      # nn.AvgPool1d(2, stride=2)
hidden_states = hidden_states.permute(0, 2, 1)
hidden_states = self.layer_norm(hidden_states)      # final LN comes AFTER the pool

# Qwen2AudioMultiModalProjector:
self.linear = nn.Linear(config.audio_config.d_model,        # 1280
                        config.text_config.hidden_size,     # 4096
                        bias=True)
```

Side by side with what we ship:

| | Ultravox (current) | Qwen2-Audio |
|---|---|---|
| downsample | `StackAudioFrames`, factor **8** (concat → 10240-wide) | `AvgPool1d(2)`, factor **2** (mean, width stays 1280) |
| body | RMSNorm → Linear(10240→4096) → SwiGLU → RMSNorm → Linear(2048→4096) | — |
| head | — | **one** `Linear(1280→4096, bias=True)` |
| norm placement | `ln_pre` before linear_1 | encoder's final `layer_norm` applied **after** the pool |
| stages | 6 | 2 |
| params | ~50 M | 5.2 M |

**Do we need a new CUDA graph for the projector? No — but the pooling belongs inside the
encoder's graph, not the projector's.** Two structural notes that decide the shape of the
implementation:

1. **The average pool sits *before* the encoder's final LayerNorm**, i.e. it is part of the
   tower, not the projector. Bolting it onto the front of a projector class would apply the
   final LN in the wrong order and silently break parity. It should be recorded into
   `WhisperEncoder::record()` as two extra ops (pool, then the existing LN), guarded by a
   config flag so the Ultravox path stays bit-identical. Because it lives inside a captured
   graph, it costs no extra launch overhead.
2. **The remaining projector is one biased GEMM.** `launch_stack_audio_frames` and
   `launch_swiglu` are not needed; `bf16_linear_bias`'s FP32 analogue plus a cuBLAS
   `gemm_linear` covers it. `ProjectorWorkspace` collapses from six buffers to one. The
   existing `UltravoxProjector` should not be generalised — a sibling
   `Qwen2AudioProjector` behind the same `forward(d_in, num_frames, stream)` shape keeps
   `AudioEmbeddingPipeline` unchanged and preserves the encode/project split that the
   speculative-decoding plan depends on (`src/audio/README.md`, rule 2).

### 3.3 Soft-token rate — the number that drives everything downstream

```python
input_lengths  = (mel_frames  - 1) // 2 + 1   # conv2 stride 2
output_lengths = (input_lengths - 2) // 2 + 1  # avg_pooler stride 2
```

30 s → 3000 mel frames → 1500 conv frames → **750 soft tokens**. Per second of audio:

| | soft tokens / s | ms per soft token |
|---|---|---|
| Ultravox (stack factor 8) | 6.25 | 160 |
| **Qwen2-Audio (pool factor 2)** | **25** | **40** |

**(derived)** — Ultravox: 1500 frames / 30 s ÷ 8 = 6.25; Qwen2-Audio: 1500 / 30 ÷ 2 = 25.

**4× the context consumption per second of audio.** Finer temporal granularity is arguably
better for SimulMT quality — 40 ms resolution means the commit pointer can advance on
much tighter boundaries than 160 ms — but it collides head-on with the KV arithmetic in §6.

Note also that `Qwen2AudioProcessor` forces `padding="max_length"`, so the reference always
feeds a padded 3000-frame mel and relies on the mask; the *token count* is nonetheless
derived from the true audio length. Our bucketed encoder is the better design here, subject
to the mask caveat in §3.1.

---

## 4. Prompt format and audio injection

ChatML, which `ChatMLTemplate` (`src/core/tokenizer/chat_template.cpp:38`) already renders,
selected by the `<|im_start|>` probe at line 163. The chat template carries the standard
`"You are a helpful assistant."` default system prompt, which `extract_chatml_default_system`
already lifts.

Special tokens, read from `tokenizer_config.json`:

| Token | Id | Role |
|---|---|---|
| `<|endoftext|>` | 151643 | BOS / pad |
| `<|im_start|>` | 151644 | ChatML role header |
| `<|im_end|>` | 151645 | **EOS** (`eos_token_id: 151645`) |
| `<|AUDIO|>` | **151646** | the soft-token placeholder (`audio_token_index`) |
| `<|audio_bos|>` | 151647 | opens the audio span |
| `<|audio_eos|>` | 151648 | closes the audio span |
| `<|sil|>` | 151649 | silence marker |

A rendered turn:

```
<|im_start|>system
You are a helpful assistant.<|im_end|>
<|im_start|>user
Audio 1: <|audio_bos|><|AUDIO|><|audio_eos|>
Translate the speech to Russian.<|im_end|>
<|im_start|>assistant
```

**The critical difference from our injector.** `Qwen2AudioProcessor` **expands the
placeholder before tokenization** — `<|AUDIO|>` is repeated `num_audio_tokens` times, one
per soft token, and `<|audio_bos|>`/`<|audio_eos|>` are added only if not already present:

```python
num_audio_tokens = (input_length - 2) // 2 + 1
expanded_audio_token = self.audio_token * num_audio_tokens
```

The model then merges features with `inputs_embeds.masked_scatter(special_audio_mask,
audio_features)` — an in-place, **length-preserving** overwrite of N rows.

Our `inject_audio_embeddings` (`src/audio/prompt_injector.cuh:15`) does the opposite: it
replaces **one** placeholder row with N audio rows and *grows* the sequence
(`out rows = seq_len - 1 + num_audio`). Both reach the same embedding tensor, but the
contracts differ:

- ours needs a single `audio_pos` and produces a different output length;
- Qwen2-Audio's needs N contiguous placeholder positions and preserves length.

Ours is the better fit for streaming (the token count is not known until the encoder has
run, and a one-token placeholder avoids re-tokenizing the prompt on every hop), so the
recommendation is **keep the splice semantics and do not port `masked_scatter`** — but the
placeholder id must become configurable rather than the hard-coded 128256 in the header
comment, and the `<|audio_bos|>`/`<|audio_eos|>` frame must be emitted by the prompt
builder so the span is delimited exactly as in training. Getting the delimiters wrong is a
silent quality regression, not a crash.

`ByteLevelBpeTokenizer` already handles the Qwen2 dialect explicitly — `max_digit_run = 1`,
empty `postproc_prefix_ids` (`bpe_tokenizer.h:33-39`) — and `added_tokens` matching runs
before BPE, so the six special tokens above resolve without any tokenizer change.

---

## 5. Engine-side work register

Ordered by where it fails, not by size.

| # | Gap | Where | Fix |
|---|---|---|---|
| 1 | `t.at("hidden_size")` throws — `text_config` omits the core geometry | `src/core/config.cpp:73-78` | Family-defaulting layer: when `model_type == "qwen2_audio"`, fill the six missing fields from the Qwen2 defaults **explicitly and with the param-count derivation in a comment**. Do *not* make `.at()` lenient globally — a missing `hidden_size` in a flat Llama config must still be a hard error |
| 2 | `weight_prefix` resolves to `model.language_model.` | `src/core/config.cpp:105` | Checkpoint uses `language_model.model.` (transformers 4.38 layout). The `j.contains("text_config") ? … : …` ternary is a two-valued guess where a three-valued fact is needed; key it on `model_type` |
| 3 | `lm_head` assumed top-level `lm_head.weight` | `include/blackwell/config.h:74-76` | Here it is `language_model.lm_head.weight`. Must become part of the same prefix resolution |
| 4 | AvgPool(2) missing from the tower; must land *before* the final LN | `src/audio/whisper_encoder.cu` `record()` | Two ops inside the captured graph, config-gated so Ultravox stays bit-identical |
| 5 | Projector is a different (smaller) graph | new `src/audio/qwen2_audio_projector.{cu,cuh}` | One biased FP32 GEMM + a 1-buffer workspace; same `forward(d_in, n, stream)` signature so `AudioEmbeddingPipeline` is untouched |
| 6 | Audio placeholder id hard-coded to 128256 | `src/audio/prompt_injector.cuh:5` | Plumb through config (151646 here). Keep splice semantics; add `<|audio_bos|>`/`<|audio_eos|>` framing in the prompt builder |
| 7 | Encoder padding mask not applied | `src/audio/whisper_encoder.cu` | Measure first (§7); bake a per-bucket additive mask into the graph only if parity demands it |
| 8 | `AudioStreamingPlan` assumes 160 ms/soft-token | `include/blackwell/runtime_config.h`, `sliding_audio_window.h` (`kMelFramesPerSoftToken`) | 40 ms here. Anything that derives a hop or overlap from that constant needs re-deriving, including the T3 eviction Δ and the commit-pointer cadence |
| 9 | No quantized checkpoint; fp32 KV | §6 | The actual blocker |

Items 1–3 are the "cannot load" tier and are perhaps a day. Items 4–8 are the "loads but is
wrong" tier and are perhaps a week with parity dumps. Item 9 is not an engineering-effort
estimate.

---

## 6. The biggest blocker: the VRAM budget

Three independent facts multiply.

**(a) MHA, not GQA.** 32 KV heads, not 8. With the engine's **fp32** KV cache
(`launch_kv_evict_head` takes `float*`; layout `float[kv_heads][max_seq_len][head_dim]`):

```
per token = 2 (K,V) × 32 layers × kv_heads × 128 × 4 B
Llama-3.1-8B :  2 × 32 ×  8 × 128 × 4 =   256 KiB / token
Qwen2-Audio  :  2 × 32 × 32 × 128 × 4 = 1 024 KiB / token   ← 4×
```
**(derived.)**

**(b) 4× the soft tokens per second** (§3.3): 25/s vs 6.25/s.

**(a) × (b) = 16× the KV cache growth rate per second of speech.**

```
per second of audio:  Ultravox     6.25 tok × 256 KiB =   1.6 MiB/s
                      Qwen2-Audio   25   tok × 1 MiB  =  25.0 MiB/s
one 30 s clip:        Ultravox      188 tok           =    47 MiB
                      Qwen2-Audio   750 tok           =   750 MiB
```

**(c) The weights do not fit either, and there is no quantized release.** 8.4 B params in
BF16 is **16.8 GB** — more than the 12 GB target card holds before a single KV byte is
allocated. Our loader consumes *pre-quantized* checkpoints only (`awq`/`gptq`/
`compressed-tensors`, `config.cpp:198-239`); we have no quantizer. Alibaba ships official
GPTQ-Int4 and AWQ builds for Qwen2-7B-Instruct and Qwen2-VL, but a search of the Hub turns
up **no int4 release of Qwen2-Audio-7B-Instruct**, official or community. So the path
starts with an offline AWQ run over `language_model.*` that emits our expected
`qweight`/`qzeros`/`scales` layout while leaving `audio_tower.*` and
`multi_modal_projector.*` in BF16 — a calibration job on speech-conditioned data, with its
own quality-validation burden, before line one of C++.

Even assuming that succeeds (~4.4 GB int4 weights + ~1.3 GB BF16 audio stack), the fp32 KV
still governs: `max_position_embeddings` is **8192**, and 8192 × 1 MiB = **8 GiB** for a
full context. Total ≈ 13.7 GB — still over budget. And 8192 tokens is only ~5.5 minutes of
pure audio at 25 tok/s **(derived)**, so a long session is *forced* into T3 eviction rather
than merely benefiting from it.

**Therefore the blocker is:** *Qwen2-Audio cannot be run on the target hardware without two
prerequisites the engine does not have — an int4 quantization of a checkpoint nobody has
published in that form, and a non-fp32 KV cache.* The kernels are ready; the memory system
is not.

**The unlock is the KV element type.** An FP16/BF16 KV cache halves (b)+(c) at a stroke:
512 KiB/token, 4 GiB at full context, ~12.5 MiB/s of speech. That is a change to
`VRAMArena`, the KV strategies, `launch_fused_rope_kv_kernel`, `launch_kv_evict_head` and
the attention kernels — a genuine cross-cutting refactor, but one that pays off for
*every* model including the ones we ship today, and it is the single highest-leverage
prerequisite for model-agnosticism. It should be scheduled on its own merits, not as
Qwen2-Audio work.

Runner-up blocker, worth stating because it is easy to underestimate: **the 40 ms
soft-token granularity invalidates tuning constants throughout the streaming stack.**
`kMelFramesPerSoftToken`, the sliding-window hop/overlap, the T3 eviction Δ and the
draft-and-commit cadence were all chosen against a 160 ms grain. They will not fail loudly
when the grain changes by 4× — they will just re-translate at the wrong rhythm.

---

## 7. Verify before implementing

Nothing below has been executed. In order:

1. **Geometry.** Load the checkpoint's `model.safetensors.index.json` and read the true
   shape of `language_model.model.layers.0.self_attn.{q,k,v}_proj.weight`. This settles
   §1.1's derived 4096/32/32/32 from the tensors themselves rather than from a param-count
   argument. If `k_proj` is `[4096, 4096]` (not `[512, 4096]`), MHA is confirmed and §6(a)
   stands.
2. **Bias.** Confirm `q_proj.bias`/`k_proj.bias`/`v_proj.bias` exist and `o_proj.bias` does
   not — the index sample shows `q_proj.bias`, which matches Qwen2.
3. **Encoder parity.** Dump `audio_tower` output for a short clip *with* and *without* the
   padding mask and diff them. This decides work item 7 and nothing else does.
4. **Projector parity.** Dump `multi_modal_projector.linear.{weight,bias}` and one
   post-pool/post-LN activation; confirm the pool-then-LN ordering empirically rather than
   from the source reading in §3.2.
5. **Token count.** Encode the reference prompt through our `ByteLevelBpeTokenizer` and
   check that `<|AUDIO|>` → 151646 and the six special ids round-trip.
6. **`evict_head` equivalence** at `rope_theta = 10000, RopeScaling{}`, reusing the T3
   logit-equivalence harness. Expected to pass unchanged; cheap insurance.

A `scripts/generate_qwen2_audio_dumps.py` modelled on
`scripts/generate_ultravox_audio_dumps.py` covers 1–4 and should be the first artefact
produced if this work is greenlit.

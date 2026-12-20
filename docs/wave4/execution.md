# Qwen4 prefill execution

This is the single-conversation path reached from [InferenceSession](api.md). It executes all 40 trained layers on each admitted prompt tile. It uses no multi-session batching, future router information or substitute model. Enabling draft support is required. See [current context limits and results](../qwen4/README.md).

## Modes and constraints

| C++ PrefillMode | CLI value | Maximum physical rows | Logical chunk | Execution |
|---|---|---:|---:|---|
| `serial` | `serial` | 1 | 1–64, default 64 | Stage several PLE rows and perform one complete decoder pass at a time. Supports CPU-first, dynamic or GPU expert scheduling. |
| `small_batch` | `small` | 2–8, default 8 | 1–1024, default width | Layer-wise decode with one membership mask per expert. Requires GPU scheduling, paged KV and BF16 arithmetic. |
| `wide` | `wide` | 9–1024, default 256 | 1–1024, default width | Layer-wise decode with stable grouping over the whole physical tile. Requires GPU scheduling, original GPU or managed RAM BF16 KV and BF16 arithmetic. |
| `automatic` | `auto` | Resolved during admission | As resolved | Choose a compatible mode and allocate once. The actual row count follows the remaining prompt and scheduler chunk. |

Decode is a separate phase. It consumes one sampled token per call, even on a session configured for wide prefill. The existing `batched_prefill` switch selects small batching with its chunk as the width, default eight. Explicit mode or width conflicts with this switch.

### Automatic selection

1. With neither mode nor width requested, keep the existing serial default unless the legacy batched switch is set. Merely enabling drafts does not opt a session into wide execution.
2. An explicit width without a mode implies automatic mode selection. One selects serial, two through eight select small batching, and nine through 1024 select wide. Incompatible explicit widths fail validation.
3. For automatic mode without an explicit width, GPU scheduling with native BF16 and GPU or RAM originals uses at most 1,024 rows, bounded by the logical chunk and usable prompt capacity. A 384-position example with 64 reserved gives a ceiling of 320. Apply the same 1, 2–8 and 9+ boundaries as in step 2. Incompatible scheduling or representation falls back to serial with `wide_requires_gpu_bf16`.
4. Demand transfer is the automatic choice. Automatic residency selects replicas for a wide plan and exclusive placement otherwise. For resident reference contexts up to 4,096, if an automatic wide demand plan with unpinned width fails resource admission, the resolver tries eight-row small batching and reports `wide_budget`. The smaller plan must still fit. Implicit placement then resolves to exclusive. An explicit replica request remains pinned. Explicit streaming cannot silently switch to demand.
5. The session checks the remaining context including generation reserve before each turn. The decoder takes the smaller of the remaining logical chunk and physical ceiling. Existing context changes causal bounds. The scheduler does not predict route hotness, resize an active pool or switch transfer policies between turns.

The [resolver](../../src/core/inference_config.cpp) exposes a plan through `session.effective().q4`. Enable `options.q4.diagnostics` to see the largest actual tile in `GenerationResult::physical_width`. A planned width does not imply padding.

## Independent execution granularities

A 330-token formatted suffix with logical chunks of 200 and physical width 128 fits a new session with a 32-token reserve. The 130-row second chunk includes a genuine two-row tail.

~~~text
suffix [0,330)
    logical [0,200)                      logical [200,330)
       physical [0,128)   [128,200)         [200,328)   [328,330)
       rows       128         72                128           2
       QSA        64+64       64+8              64+64         1+1
       MoE        grouped     grouped           grouped       mask
    then decode [330,331), [331,332), ... until EOS or the turn limit
~~~

Each physical tile holds its rows through the layer loop. Rows in this diagram belong to the same causal sequence. An eight-query slice inside a 72-row transaction uses pointer attention. A two-row transaction uses the established small path. A single residual row uses scalar execution under the **prefill** phase.

~~~text
stage PLE hashes and input in token order
        |
begin page transaction and pending recurrent state
        |
        +---- each of 40 layers --------------------------------+
        |  hyper-connection read                                |
        |  QSA or ordered Gated DeltaNet -> residual join       |
        |  hyper-connection read -> router + shared expert       |
        |  stable assignment grouping -> gather -> expert dots   |
        |  weighted scatter -> ordered accumulation -> join     |
        +-------------------------------------------------------+
        |
final mixer -> final vocabulary projection -> status fence
        |
commit pages, recurrence, n-grams and cursor -> sample -> decode
~~~

### Tiling and mathematical boundaries

* [Session and PLE](../../src/core/q4_session.h). Compute n-gram hashes in position order. A worker reads at most 64 rows per reader call. A transfer event gates use of the uploaded rows at layer one. Tiles below 64 rows advance the history planes per row. Larger tiles invoke the existing causal PLE kernel on slices of up to 64 rows, including a partial final slice. Each slice checks status before advancing the provisional nine-row history once. Commit normalizes the final plane. Failure discards the pending history.
* [QSA](../../src/core/q4_attention.inl). Ten layers, every fourth layer starting at zero-based index 3, project Q/K/V and indexer inputs. The [pooled-key scorer](../../src/kernels/q4_score.cuh) tiles eight queries and 16 key groups. Selection retains the ordered four-row groups and raw tail. Each slice appends original BF16 K/V before attention, and each query masks positions above its own causal bound. Borrowed page descriptors remain valid until the transaction fence. For the ordered reference, full 64-query slices normally use [intra-head SIMT reuse](../../src/kernels/q4_intra.cuh). Shorter slices in a wide transaction use [pointer attention](../../src/kernels/q4_compact.cuh). Small transactions can use native kernels through capacity 4,096. See [long positions and explicit tensor dispatch](../workspace/TENSOR_CORE_ATTENTION.md). GQA dispatch remains independent.
* [Gated DeltaNet](../../src/core/q4_forward.h). Thirty layers batch projections and convolution in ordered slices of at most 64 rows. The [ordered recurrence](../qwen4/gdn.md) carries a 128-element FP32 state column per lane across the slice. There is one update per row in token order. A single row retains the scalar launcher. Aligned BF16 projections share inputs across an 8 × 8 panel without changing the reduction tree. Hyper-connection mixing, layer normalization and output projection retain the trained boundaries.
* [Grouped MoE](../../src/core/q4_wide_moe.inl). In streamed wide execution the owner first drains the legacy stream to keep a blocking router readback from stalling the upload worker. Validate all eight ordered routes per token. A stable counting permutation stores `8 * token + rank` for every assignment. Each expert receives its actual useful row count M. The scheduler issues up to eight distinct expert records per migration batch. Gate and up apply 2048-to-512 projections, down applies 512-to-2048. Demand NVFP4 dots can share conversion over four useful rows when M exceeds eight. [Streamed bank groups](../qwen4/moe-tiles.md) use an ordered eight-row by two-column dot and distinct activation scales for gate and up. Each output uses its original route rank for BF16 weighting and accumulates in expert-ID order. The shared expert joins separately. Demand batches check status before scratch reuse. Streamed groups fully overwrite provisional rows, retain a sticky failure flag across the layer and check it before the residual join.
* [Logits](../../src/core/q4_forward.h). An untraced wide transaction projects its final row. Small controls and traced verification preserve intermediate outputs. Only the final prompt logits feed sampling. An intermediate projection count cannot be used as a prompt token count.

## State and recovery

The [decoder transaction](../../src/core/q4_state.h) keeps live and pending recurrence separate and publishes append-only KV pages at the committed cursor. On failure it cancels provisional pages, drains streams and restores visibility. [Generation](../../src/core/q4_generation.h) additionally repairs the whole turn by replaying the previously committed prefix if necessary. A continuation appends a new formatted suffix after the prior decode. Reset starts a fresh sequence and invalidates the slot contents while retaining storage allocations. Continuation without reset retains persistent residency.

## What the crossover evidence supports

These are **pre-integration connected screens** from Golden `36c9982`, in prefill tokens/s for the same 1024 code IDs and 1024 total slots on the RTX 5070. They use the internal context allowance. Each policy ran in a separate process, in descending width order. The first job was cold and later jobs retained the pool. Values are single observations.

| Width | Demand replica | Late streaming | Eager streaming |
|---:|---:|---:|---:|
| 128 | 83.29 | 75.96 | 75.87 |
| 256 | 121.03 | 134.15 | 135.14 |
| 512 | 176.44 | 214.06 | 213.38 |
| 1024 | 235.58 | 268.31 | 206.70 |

Streaming moved ahead of demand between 128 and 256 in this particular sweep. A cold 128-token prose screen favored demand at 79.45 versus 74.90 late and 76.38 eager. A separate earlier exclusive screen measured 15.01, 24.03 and 30.66 tokens/s for widths 8, 32 and 64 respectively on retained pools. These screens motivate grouping and explicit transfer overrides. They cannot establish a universal crossover or predict a given interactive chat latency. Automatic width follows available prompt capacity. Automatic transfer stays on demand. See the [decision record](decisions.md) for limitations.

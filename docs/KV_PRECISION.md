# KV precision contract

Every prompt query at absolute position `p` has the entire original causal prefix
`[0,p]` available, including earlier chunks and any intervening decoded tokens.
The model's own mask and indexer decide which tokens contribute. Residency,
chunk width, job completion and memory pressure cannot change that selection.
Running out of storage is an error. Dropping a prefix or reconstructing it from
lossy codes is never a fallback.

## Current execution

The engine produces FP32 post-RoPE K and FP32 V. Continuous slabs, paged pools,
gated full-attention slabs, pinned mirrors and spill records preserve these
values. Paged attention uses FP32 operands and one online softmax, including
for true-batch decode. BF16 rounding of the final context matches the model's
existing output convention. For BF16 weights, batched projections use FP32
GEMV across rows so the batch crossover cannot reduce activation precision to
TF32. Weight formats and the hybrid model's recurrent computation are unchanged.
Floating-point reassociation in other kernels can still change logits.

Paged storage now takes twice the bytes of the previous BF16 pool. Count
`2 × 4 × kv_heads × head_dim × 16` bytes per layer per page. Include all
branch slots, RAM mirrors, the two GPU staging slabs when offloading, and
any separate prefix cache tiers. Rebuild old BF16 `.bkv` files from tokens.
The loader requires FP32 dtype 1 and the engine hashes element size into
cache identity. No runtime codec is enabled. Engine construction rejects
`compress_kv=true`, including the environment override. Legacy codec kernels
and geometry tests remain available independently.

## Decoder and readers

The decoder thread owns one `kv::DecoderState` per engine sequence. A step
reserves a range and invalidates the divergent suffix. Completion advances
the exact prefix only after the layer sweep succeeds. Interior prefill tiles
cannot advance the decode publication boundary. `FinalPrefill` publishes
the complete prompt, including a one-token tail or a logits-free AOT sweep.
Decode appends originals and subsequent prefill returns to original-only
reads. Publication is ordered on the compute stream. No codec fence precedes
sampling. Rewind, branch, prefix adoption and release follow sequence lifetime.

`IKVCacheManager::reads` counts attention reads and optionally emits sequence,
layer, step, query range, causal end, precision and authoritative residency.
Uniform stores emit one record per layer and sequence per launch. Page readers
also report logical block and version. Prefill rejects compressed and
reconstructed representations even when their storage type is float.

`pin_original` takes a read lease on a completed full page. Its reference
forces copy-on-write if the sequence diverges. A partial tail stays private.
The lease owns the pool and addresses the actual backing data. Staging slots
cannot be leased. Only the decoder thread modifies allocator references.
Cross-stream consumers must observe the producer event before reading.

## Future asynchronous compression

`DeferredPages` implements the admission and retirement protocol only.
A future service receives immutable leases, checks producer readiness without
waiting, and uses its own stream, scratch and output allocation. Charge each
job's maximum output, scales, transfer buffers and scratch against the byte
limit before issuing work. Also reserve page-pool headroom for pinned sources
and possible copy-on-write. Defer on insufficient headroom or bandwidth.
Cancellation signals workers without waiting. Retire on the decoder thread
after the last worker read completes, including cancellation and shutdown.
The job retains its source and full reservation until then. Drain before
teardown. Admission failure cannot block the next prefill tile.

Validate codec, parameters, identity, version, shape, integrity and completion
before offering a separate verified output to retirement. Charge retained
alternatives to the decode cache budget. Stale or cancelled work cannot
publish. Never overwrite the source. A reader keeps its own lease through
the final consuming CUDA event.

`acquire_selected` preserves the indexer's given order. Decode may choose a
verified alternative per page, falling back immediately to originals. A future
precision window can request originals for specific blocks without altering
the selection. TurboQuant, E8 and other formats need distinct format IDs.
Apply the model's scale and mask in one common score space. For partials
with maxima mᵢ, denominators lᵢ and unnormalized value sums aᵢ, use
M = max mᵢ and return Σ exp(mᵢ−M) aᵢ / Σ exp(mᵢ−M) lᵢ.
Each selected position contributes once. Never average separately normalized
attention outputs. No mixed CUDA kernel or lossy conversion is implemented.

## Exact continuation

Current execution retains the entire original history. Future eviction must
invalidate exact availability before removing the last original. Before any
new prefill, establish the entire required prefix by one of these means.

- Retain originals in RAM or lossless backing storage. Verify identity,
  versions, geometry and payload integrity before restoring bytes.
- Replay the required token history from zero or an exact checkpoint. Restore
  positions, embeddings, masks, indexer and recurrent state, model revision
  and numerical execution settings. Verify equivalence, including effects
  of prior decode attention, before claiming exact restoration.
- Accept another restoration mechanism only with independent evidence of
  exactness. A float buffer populated by dequantization is insufficient.

Until a policy is chosen, missing originals or incompatible recurrent state
fail explicitly. No production eviction window is specified here.

## Verification matrix

| Requirement | Coverage |
|---|---|
| Unchunked vs chunked, causal visibility and exact bytes | `KvPrecision.EveryCausalRowAcrossChunksAndResidencies` checks all 67 rows at widths 67, 1, 7, 16, 31 and 64 in RAM and VRAM |
| Scattered GQA pages and negative routing control | Standalone `test_paged_attention` and `test_parity_paged_vs_fp32` |
| Page publication, incomplete tails, leases, cancellation, pressure and CoW | `KvPrecision.FullPagePinForcesCopyOnWriteDuringCancellation` and `PublicationRequiresCompletionAndExactContinuation` |
| Original prefix restore, rejection of old BF16 caches | `KvPrecision.SerializedPrefixesRequireOriginalDtype` |
| Sparse order, stale completion, mixed selection and lossy read traps | `KvPrecision.SelectedBlocksStayOrderedAndPrefillRejectsLossySources` uses synthetic indexer output and mock representations. This checkout has no model sparse indexer |
| Dense and hybrid prefill, one-token tail, decode, continuation and replay | `PagedEngineIntegration.PromptAfterDecodeReadsOriginalHistory` (continuous and paged), `PagedEngineIntegration.BatchedPrefillMatchesSingleTokenLoop`, `Qwen35Hybrid.BatchedPrefillMatchesSequential` and `Qwen35Hybrid.ExactPrefillDecodeAndContinuation` |
| Legacy compression gate | `Qwen35TurboQuant.RejectsReplacementOnlyCacheBeforeLoadingWeights` |

Future codecs must additionally pass real indexer parity where applicable,
concurrent reader and cancellation stress, budget accounting under pressure,
and a reference comparison of mixed attention across representation boundaries.

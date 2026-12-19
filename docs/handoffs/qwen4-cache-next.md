# Qwen4 cache handoff for the next architecture session

Scope of this handoff is one text sequence. The short-context candidate
uses 384 positions total. There is no public long-context support claim.

## What must survive

Read src/core/q4_state.h, q4_session.h and q4_forward.h together.
DecoderState owns three contiguous FP32 device allocations. In each of
layers 3, 7, …, 39 the append-only plane stores C rows of 512 K values,
C rows of 512 V values, then floor(C/4) completed 128-wide index keys.
K and V use the absolute cursor. The indexer forms complete groups of
four, keeps three raw vectors for an incomplete group and emits up to
512 groups plus three tail positions. Selection and causal visibility
depend on the same position. An aborted suffix must stay invisible.

Each of the live and pending allocations holds 30 linear attention states
(32 × 128 × 128 floats plus 3 × 8192 convolution values per layer),
ten 3 × 128 index tails and two 9 × 8192 PLE planes. Two token IDs for
the n-gram lookup live on the host. PLE embedding storage is separate.
At tile admission the decoder copies live to pending. It alternates PLE
planes, fixes the final phase for odd lengths, synchronizes, commits the
cursor and swaps allocations. On abort it discards pending updates.
Never restore a sequence by moving the cursor alone.

State bytes are 132937728 + 40960 C + 5120 floor(C/4). At 384 positions
this is 149157888 bytes. Allocation is up front. The constructor accepts
4 through 4096, which is an implementation bound, not a validated release
range. The diagnostic NumPy path stops at four. PLE batches at most 64
rows for asynchronous staging. Each row still runs the full decoder
through the output head. Each one-token decode copies the mutable state.
There is no batched attention prefill in this path.

## Questions to resolve in a separate session

- Can paged K/V and grouped key storage share a visibility boundary without
  splitting the four-row indexer contract? Test page exhaustion, exact
  eviction order, in-flight consumers, incomplete groups and recovery.
- What snapshot is sufficient for prefix caching and copy-on-write reuse?
  Include recurrent state, convolution and index tails, PLE history and phase,
  model revision, arithmetic mode, tokenization and absolute positions.
- How should chunked prefill preserve per-row causal routing and selection?
  Measure first-token latency, copy traffic, temporary headroom and rollback
  at chunk boundaries separately from decode.
- Evaluate sliding precision windows, KV quantization and compression
  against uncompressed controls. Treat TurboQuant and E8 as research
  options requiring fresh topology, numerical, quality and cost evidence.
- Budget alongside the existing exclusive expert bank, pinned activation
  transfers, migration fences and CPU teams. Keep a single owner and
  an explicit drain before publishing or recycling any state. Expert
  residency is not a sequence snapshot. Keep DSV2 contracts independent.

No cache format, compression or paging changes belong to this session.

# Qwen4 single-session inference

[Research history](research-history.md) · [Wave 16.1 results](wave161.md) · [Wave 16.1 Gantt](wave161-gantt.html?raw=true) · [Wave 18 Gantt](wave18-gantt.html?raw=true)

**Develop includes the ordered Wave 7 and 8 optimizations.** The [12K benchmark](wave8.md) reached **542.25 prefill tokens/s** on one RTX 5070 with late streaming and a 64 MiB asynchronous KV pool. See [verification](verification.md) for the independent develop rerun and limits. Build with `BLACKWELL_Q4_DRAFTS=ON` for the C++20 InferenceSession or interactive CLI. Drafts remain off by default. Keep ordered attention and exact selection for storage and scheduling comparisons. Native upstream parity and the inherited 5/7 answer gate still block public release.

| Question | Maintained reference |
|---|---|
| How does pinned expert delivery perform? | [Wave 10 freeze](wave10.md), [continuation and missing cells](wave10-handoff.md) |
| What limits single-session decode? | [Wave 9 measurements, replay and implementation priorities](wave9.md) |
| Which plan can I run? | [CLI](../wave4/cli.md), [API](../wave4/api.md), [build and verification](verification.md) |
| What executes on each stream? | [Decoder and grouping](../wave4/execution.md), [expert banks](../wave4/residency.md), [KV transactions](../workspace/WAVE6_EXECUTION.md) |
| What must match exactly? | [Attention dispatch](../workspace/TENSOR_CORE_ATTENTION.md), [frozen numerical gate](../workspace/NUMERICAL_ACCEPTANCE.md) |
| Which costs grow with context? | [Page accounting](../wave5/KV_PAGE_OFFLOAD.md), [scaling and decisions](scaling.md) |
| Which projection and recurrence kernels run? | [GDN](gdn.md), [expert projections](moe-tiles.md), [scheduling](scheduling.md), [joint replay](joint-replay.md) |
| Where did the transfer stalls go? | [Router readback](dma-submission.md), [expert layouts](bank-layouts.md), [staging](async-pipeline.md), [replay](pipeline-replay.md) |
| What does submission cost? | [Graph experiments](cuda-graphs.md), [allocation audit](allocations.md) |
| What limits this board? | [Current 12K path](wave8.md#primary-nsight-profile-and-max-plus-reconstruction), [Wave 6.1 baseline](critical-path.md), [offline replay](../../scripts/q4_replay.py) |

## From a prompt to one token

The [resolver](../../src/core/inference_config.cpp) defaults to 4,096 positions. History, template, reply and EOS consume the same budget. Contexts above 4,096 require wide GPU prefill and must pass memory admission. The logical ceiling is 1,048,576 positions. The longest audited connected history is **196,608**.

```mermaid
flowchart TD
  A[Format and admit turn] --> B[Stage prompt tile and PLE inputs]
  B --> C[Read hyper-connection state]
  C --> D{Layer mod 4}
  D -->|0, 1, 2| E[Ordered convolution and GDN recurrence]
  D -->|3| F[QKV and pooled index keys]
  F --> G[Score and stable Top-512 plus tail]
  G --> H[Append and resolve causal pages]
  H --> I[Selected attention and output projection]
  E --> J[Residual join and MLP input]
  I --> J
  J --> K[Router and stable expert grouping]
  K --> L[Shared and routed experts]
  L --> M[Join in expert order]
  M -->|next layer| C
  M -->|after layer 39| N[Status and seal fence, commit tile]
  N -->|more prompt| B
  N --> O[Final logits and selection]
  O -->|one position per decode step| B
```

One owner submits each transaction. It reuses the weight key and hash buffer and owns the stable routing permutation. See [memory admission](../wave4/memory.md) and the [allocation audit](allocations.md). The 30 recurrent layers carry state in causal order. The ten full layers are 3, 7, …, 39. The PLE reader prepares rows before use in layer one. For tiles of at least 64 rows, each causal slice produces the nine history rows for its successor. Cancellation invalidates provisional work and drains borrowed storage. Decode consumes selected IDs individually, including EOS. A completed page trace cannot reconstruct recurrent state.

| Prefill mode | Physical rows | Execution |
|---|---:|---|
| Serial, default | 1 | CPU-first, dynamic CPU/GPU or GPU expert schedule |
| Small | 2–8 | GPU mask grouping and paged BF16 arithmetic |
| Wide | 9–1,024 ceiling | GPU stable grouping over the tile, original BF16 K/V on GPU or RAM |
| Auto, explicit | Resolved once | Cap by usable prompt capacity, chunk and 1,024. Check actual physical width and fallback |

The [forward loop](../../src/core/q4_forward.h) processes each layer across a tile. QSA and GDN substeps span up to 64 rows. Wide MoE groups all eight routes per row across the tile. The routing rank selects the weight and expert ID determines accumulation order. A physical tile, attention slice, logical scheduler chunk and eight-record migration are different units.

## Exact support and the arithmetic boundary

[Preparation and scoring](../../src/kernels/q4_wide_index.cuh) keep three incomplete rows and one widened FP32 key per completed four-row group. Four 128-component heads share a causal score list. Rectify each dot before reducing across heads. For visible length n, emit the first min(512, floor(n/4)) completed groups in descending score order, breaking ties by earlier group. Expand each to four positions, append n mod 4 visible tail rows and pad to 2,051 with −1. All 16 query heads share this list.

For capacity up to 4,096 use the short selector. Larger plans use the long merge until the **slice start** reaches 4,096. Then the [exact radix cutoff](../../src/kernels/q4_radix_index.cuh) exploits nonnegative score bit order, retains the earliest cutoff ties and stably sorts 512 winners. This changes selection cost only. Compact attention orders the selected support for one global normalization. Full-width reference slices can reuse data across heads. Explicit tensor attention uses BF16 MMA with FP32 accumulators. Overflow retains ordered arithmetic.

Lossless page bytes and ordered rank lists require exact equality on identical inputs. The Wave 5 exact comparison found 42,173 changed gated values. Wave 5.5 separately evaluated explicit tensor attention on 45,280 genuine heads and three seeds. Minimum head cosine .999903889 passed .9999, and maximum query relative L2 .003302 passed .005. Both paths answered 2/4 tasks exactly. Expert membership changed in 4,519 of 11,320 routing rows. Passing the [complete contract](../workspace/NUMERICAL_ACCEPTANCE.md) admits explicit development use only. Auto still selects reference. In the 8K Wave 6 control, strict indexing on changed hidden states produced 55,073 different memberships despite identical visible output.

## Expert and KV ownership

```text
owner      layer i transport → router stream drain → validate routes → join bank i → MoE i
worker                              ↳ pack eight records → H2D bank i+1 → ready
compute    previous reader done → index → IDs D2H → exact union → wait → attention
KV stream          ↳ predict from earlier demand → ready    ↳ misses → uploaded
publish    status and dirty pages D2H → fence → copy to host → generation visible
```

Demand is the automatic expert policy. Exclusive placement returns an occupied victim. Replicas keep immutable host records. Late streaming starts the next bank at the current join. Eager allows earlier issue. Both require replicated wide GPU execution, chunk above eight and more than 512 slots. Two alternating 256-record banks leave 256 persistent slots in a 768-slot plan. A worker waits for last use and each pinned half before reuse. It cannot alter selected routes. Each 1,769,504-byte record includes the three projections and scales.

A RAM page holds 16 positions in one layer. Predictions borrow prior demand. Exact ID readback fences earlier readers and builds the sealed-page union. Hit leases precede miss assignment. Coalesced runs stop at slab boundaries. The next consumer waits on the transfer event. The 65-page append ring protects unsealed tails. Publication requires a clean consumer status. [Detailed ordering, overflow and failure rules](../workspace/WAVE6_EXECUTION.md) govern every backend.

The [dynamic residency controller](../../src/core/q4_budget.h) requires replicated **demand** experts with wide managed RAM. Keep fixed pools for late streaming. At drained boundaries at least 64 positions apart, it spends spare device credit first. Compare KV service per fault byte with expert wait per miss byte. Under capacity pressure a ratio above 1.25 can surrender up to 16 experts. The reverse ratio above 1.5 can recover a slab when both sides miss. KV grows in 128-page units. Shrink the donor before growing the receiver. Recheck failures and actual pool sizes. Async service can stop at wait submission, making the ratio a heuristic. Avoid interpreting it as exposed PCIe cost.

See [expert residency and synchronization](../wave4/residency.md) for the ordering that allows bank DMA to progress during router computation. The [scaling study](scaling.md) explains why there is no universal split or automatic streaming crossover.

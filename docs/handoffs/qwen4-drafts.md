# Session Q4 · private operator drafts

## BF16 session · scheduling and throughput recovered, public NO-GO

Implementation pair Engine **43ccf9bd35efc4e60d0f3615d239c0c799aa1a75**
and Golden **588c90889fad3fcfdfbe37e6aef08ebc26b1b910** on codex/qwen-moe.
Previous heads 335b0fed489228e029ea72445b6525f741416897 and
2e563646b18c6449f296f67f61bb6ebfce881535. Read-only model
00b1f612ea8c24739c2fc38d010d92ce54349e22.
See [arithmetic](../hybrid_architecture.md), [gates](../testing/qwen4-test-matrix.md)
and Golden BF16_RESULTS.md for reproduction and timing. Architecture and
test reviews cover private work only. Earlier records below are historical.

| Gate | Decision | Scope |
|---|---|---|
| Hybrid integration | GO | 24380 comparisons per BF16 hybrid policy, no changes vs GPU. |
| DSV2 compatibility | GO | Shared, weight-free regressions. No full-weight DSV2 claim. |
| Internal generation | GO | All private fixtures and 436/436 visible tokens per mode. |
| Tokenizer and chat | GO | Internal text with effort off only. |
| Short prefill | GO | Token-wise 16/64/128/256, single sequence. |
| Sustained decode | GO | 32/64/128 outputs and warm repeat. |
| Persistent state | GO | Retry, allocation exception, cancellation, reset, mixed continuation. |
| Generation quality | NO-GO | 5/7 each. Native top-1 20/21, ordered top-eight 0/21. |
| CPU-first stability | GO | Exact streams and teacher rows, 20.54 tok/s on 256 + 128. |
| Safe context | GO | Existing 384 total positions, original headroom, overflow by one. |
| CLI | NO-GO | Public tokenizer refused the real root. |
| COM and bridge | NO-GO | COM refused the real index, null engine. No bridge generation. |
| GUI | NO-GO | Generation blocked upstream. |
| Public short-context generation | NO-GO | No public registration, release or push. |
| Long context | DEFERRED | [Cache handoff](qwen4-cache-next.md) unchanged. |

BF16 is explicit and private. Ordered remains the default. The native
reference uses actual scaled_mm, while the paired Engine paths emulate
the NVFP4 projection with local-scale FP32 accumulation and BF16 output.
The upstream single-token and batched first projections already differ
on identical first inputs. Warp replay matches the Engine first router
exactly. All 21 complete teacher rows fail the native numerical gate.
Mean target NLL rose from 0.199115 to 0.232370. The separate NumPy
diagnostic also failed vs BF16. The original ordered and portable
captures reproduced their earlier hashes for all 1812 files each.

The greedy dialogue target conflicts with the cached BF16 reference
itself. The native first prediction is uppercase C (logit 21.0) over the
required lowercase token (18.5). The Engine also emits a Markdown fence
around valid JSON. Preserve both exact failures. No prompt, limit or
answer-key edits. A projection-order fix alone cannot make greedy output
start with the lower-ranked token while keeping exact native rankings.

On 256 + 128, CPU-first improved from 12.10 to 20.54 tok/s, dynamic
from 14.79 to 19.99, GPU from 13.07 to 13.96. Same slots and protection.
The new shared host SiLU lookup uses 128 KiB within existing headroom.
No storage or ownership changes. Release synthetic passes were default
29 CPU, 14 CUDA and 13 integration, draft 54 CPU, 41 CUDA and 13
integration, 160 repeated stress executions, 31 memcheck and 28
synccheck with zero errors. Logs under out/q4-bf-*.log.

## Precision session · private arithmetic GO, public NO-GO

Start at Engine `c95685ed316c960b91adc25db334a7a1d67a67f8` and Golden
`bbba50db5d62415767407ce833956a74b7d87a70` on codex/qwen-moe.
Model `00b1f612ea8c24739c2fc38d010d92ce54349e22` was verified read-only.
Previous heads f1386472f7615994b59c9da66d6964bffdb8698d and
53d52bafb8816a3e2fb20442dffde8430834ff1f are historical controls.
See Golden PRECISION_RESULTS.md and GENERATION.md. The architecture and
test reviewers approved private arithmetic and diagnostic changes only.

The shared FP32 routed activation and widened gate/up fix the reproduced
t2/L6/E143 and t3/L0/E111 crossings on the tested hardware. The rest of
the ordered path still differs from promoted NumPy and from cached BF16.
All 196 expert cases and 784 quantizer checks pass. Both four-token
controls pass 1812 checks. CPU-first and dynamic each match a new
GPU control on 24380 comparisons over 115 positions. All three produce
identical first-chat traces, 21 logit rows and 438 visible IDs.
Default and draft validation passed 29/14 and 54/40 CPU/CUDA checks
respectively and 13 serial integrations each. Repeated migration and
worker checks passed 160 executions. Compute Sanitizer memcheck 30 and
synccheck 27 reported zero errors. See Engine out/q4-precision-*.log.

| Gate | Decision | Evidence or limitation |
|---|---|---|
| Hybrid integration | GO | Private three-policy replay, same shared cache and ownership. |
| DSV2 compatibility | GO | Weight-free storage and configuration suite only. |
| Internal generation | GO | Greedy, seeded sampling, streaming IDs, EOS and limit. |
| Tokenizer and chat | GO | Private text subset with effort off. No public factory support. |
| Short prefill | GO | Token-wise 16/64/128/256 prompts. |
| Sustained decode | GO | 32/64/128, exact repeat, valid UTF-8. |
| Persistent state | GO | Mixed continuation equals GPU prefill. Cancellation, exception, reset and retry passed. |
| Quality and native parity | NO-GO | 5/7 per policy. NumPy and native failures remain visible. |
| CPU-first stability | GO | Exact cross-policy results. Performance regressed. |
| Safe context | GO | 384 total positions under previous headroom rules. Exact fill and overflow checked. |
| CLI | NO-GO | Real checkpoint refused by public tokenizer factory. |
| COM and bridge | NO-GO | Real COM creation returned null with 0x80004005. Bridge generation unverified. |
| GUI | NO-GO | No live generation while gated. |
| Public short-context generation | NO-GO | No registration or ABI changes. |
| Long context | DEFERRED | [Cache handoff](qwen4-cache-next.md) unchanged. |

All modes answer Cobalt instead of cobalt and produce prose instead of
the JSON object. The latter reaches the length limit without EOS. The
256 + 128 decode rates fell to 13.07 GPU, 12.10 first, 14.79 dynamic
tokens/s. Keep the candidate private. No automatic policy change.

Against promoted NumPy, the first observed output failure is t19/L1.
The ordered replay and NumPy each reproduced their own layer exactly.
All eight routes match there, but a small upstream MLP input difference
changes FP4 element 317 before gate/up. See Golden PRECISION_RESULTS.md.

The earliest inspected native difference is the first attention HC
RMSNorm. At t0/L0, native BF16 vs promoted NumPy router[145] differs by
0.027812, exceeding the combined 0.00004 allowance. Routes and ordered
top-eight also conflict. One trace cannot simultaneously qualify as both.
The native probe uses upstream Transformers 5.27.0, BF16 dense and
cached execution, selected FP8 PLE rows and SM120 scaled_mm with Golden
activation packing. It is an independent diagnostic with adapters.
Preserve separate precision contracts, the unchanged failure checks and
the real public guards. Do not infer native parity from the FP64 expert
or ordered replay. The remaining records below refer to earlier pairs.

## Short-context session · internal candidate, public NO-GO

Executable pair Engine fb8c54cd852d30e93ed9f07fa0f2ad9a5e66bcb5 and
Golden 2b09e53335cb5e968ed0df5e98a6e613fc4728f6 on codex/qwen-moe.
Model nvidia/Qwen4-35B-A3B-NVFP4 at
00b1f612ea8c24739c2fc38d010d92ce54349e22.
Golden's GENERATION.md covers reproduction. See [the acceptance matrix](../testing/qwen4-test-matrix.md),
[ownership](../hybrid_architecture.md) and [next cache session](qwen4-cache-next.md).
The following older records describe their original checkpoints only.

### Integration record

Primary 84564f0 / 6890ab6 fast-forwarded to the reviewed hybrid pair
8452d97e0ccbe01bb2fb0426a3103dc541628311 /
0a774278bfd02030a562604da0ac88d44e42e9fd. Default and draft builds use
separate disconnected caches. Engine contains no new weight tests. No
prefetch, compression research, cache redesign, public ABI or registration
changes. Golden's unrelated untracked DSV2 script stayed out of every commit.
All four shard SHA-256 values and the complete 124267-tensor inventory passed.
No model files written. The independent reviewers approved private integration
and the subsequent runtime, chat, reference and test changes.

Before the semantic fix, the connected replay gave 24380 exact comparisons
per mode on 115 positions. P50/P95 milliseconds and measured teacher-forced
tokens/s were GPU 96.285/123.292 and 10.245, first 58.541/61.132 and 17.045,
dynamic 57.698/61.432 and 17.237, fixed 61.332/75.115 and 16.062.
A paired historical GPU warm control varied from 134.210 to 104.617 ms
on the integrated executable. Reverse-order control on the old executable
was 106.843 ms. Do not rank policies on one noisy trial. Original independent
CPU replay passed 784 quantizer comparisons and all 196 expert cases.
These numbers apply only to the old SiLU gate.

### Why the old replay could agree and still fail generation

The first seven greedy answers were incoherent. The [upstream layer](https://github.com/huggingface/transformers/blob/v5.27.0/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L493-L495)
uses output_gate_type for GDN RMSNorm. The export selects sigmoid, while
the previous Engine and Golden both used hidden_act (SiLU). The mismatch
starts before expert routing. The layer-0 attention norm for token 9707
changed from approximately 70.11 to 19.79. Engine 5dc1ad4 and Golden
98a5392 correct the gate. Retain SiLU on the QKV convolution and legacy
paths. Earlier captures cannot qualify this candidate.

After correction the ordered and four-position portable comparisons each
passed 1812 checks against their respective reference, including exact
split, reset and abort/retry controls. The FP64 expert diagnostic now
fails four comparisons on t3/L0/E111. Product element 450 (block 28)
was 0.0446428507566452 vs 0.0446428619325161. Packed byte 0x91 vs 0x92
changed down projection relative L2 to 0.0129708. Weighted, CPU join
and GPU routed also failed. All 784 identical-input quantizer comparisons
still passed. See Golden out/rel-sig-crossing.log. The full promoted
NumPy decoder uses different reduction and cast boundaries. Neither
reference reproduces all casts of a native BF16 serving backend. The
private ordered path represents the engine arithmetic. The checkpoint
and upstream equations govern semantic decisions.

### Budget and ownership

Use one 384-position request including all prior committed tokens, prompt
controls and maximum new tokens. Default candidate uses 1024 exclusive
slots, protection one, hybrid PLE, first with four single-worker teams,
greedy, explicit effort off. Requires ordered AVX-512F/DQ and OS support
for the hybrid path. Fail before allocation if free CUDA <10304845824 B
or the lesser of available physical and commit headroom <29053223424 B.
The plan reserves 1536 MiB CUDA free and 8 GiB host free. CUDA runtime
and allocator have 1 GiB planning slack. This is a reserve, not a direct
overhead measurement.

| Component | Bytes or limit |
|---|---:|
| Dense BF16 including shared experts and head | 5650704640 |
| Full routed bank before migrations | 18119720960 |
| VRAM slots, subtract live payload from RAM | 1811972096 |
| PLE source, cached host, device tile | 20480458752 / 67108864 / 131072 |
| Append-only KV and index keys | 16220160 |
| Double-buffered recurrent, conv, index tails and PLE | 132937728 |
| Device scratch | 8388608 |
| CPU team array payload, excluding metadata and stacks | 4 × 40960 |
| Greedy host logits plus optional sampling ranks | 993280 each |
| Hybrid runtime pinned including activation transport | 28517088 |
| GPU-only pinned | 28443360 |
| Separate dense preload staging | 16777216 |

The planner includes 73728 activation staging bytes within host allowance.
Default builds still
require no weights. Final synthetic passes were 29 CPU, 14 CUDA and 13
serial integration without drafts, 54/39/13 with drafts, 160 repeated
stress checks and 29 memcheck plus 26 synccheck cases with zero reported
errors. Engine out/q4-rel-* and out/q4-sig-* hold logs. The draft tests
cover legacy SiLU, new sigmoid, ICU segmentation, admission, EOS and
recovery. No live device loss, Windows TSan or full DSV2 weight replay.

### Short-context acceptance

Golden 13c793d08b33145bcb26d1ff0f4befe5d667b4b1 adds the focused
same-policy vs cross-policy split and arithmetic witness. Golden report
53d52bafb8816a3e2fb20442dffde8430834ff1f contains GENERATION_RESULTS.md
with the complete timings, memory accounting and reproduction paths.

| Gate | Decision | Scope |
|---|---|---|
| Hybrid integration | GO | Private merge, matched original controls. Corrected model has cross-policy differences below. |
| DSV2 compatibility | GO | Shared synthetic storage regressions, draft-off and draft-on. No full-weight DSV2 claim. |
| Internal autoregressive generation | GO | Token IDs, greedy, seeded sampling, finite checks, EOS, limits and streaming callback exercised. |
| Tokenizer and chat template | GO | Only tested text roles and effort off, literal delimiters, Unicode and no BOS. Native default reasoning, tools, media and public discovery remain closed. |
| Short-context prefill | GO | Single unpadded sequence, causal token-wise, 16/64/128/256 prompts. |
| Sustained decode | GO | Completed 32, 64 and 128 continuations with correct positions, all modes. Numerical parity is separately blocked. |
| Persistent state lifecycle | NO-GO | Same-policy reset and retry exact. Strict mixed continuation vs full GPU prefill failed. |
| Generation quality | NO-GO | GPU 7/7 smoke, first and dynamic 6/7. Independent logits, rankings and FP64 gates failed. |
| CPU-first scheduling stability | NO-GO | Completed sustained runs with bounded resources, but failed cross-policy numerical stability. Private default only. |
| Safe release context limits | GO | Resource and admission checks only for 384 total positions with required headroom. No public context authorized. |
| CLI generation | NO-GO | Creation guarded, no live request. |
| COM and bridge generation | NO-GO | Existing refusals retained, no live request. |
| GUI runtime | NO-GO | Playground, overlay, agent paths, cancellation and reset unverified. |
| Short-context public generation | NO-GO | No public registration, release or push. |
| Long context | DEFERRED | Separate cache session. |

GPU-only, CPU-first and dynamic all reached 256 + 128 positions with
13.80, 16.99 and 20.08 measured decode tokens/s respectively. These
are single runs. Keep CPU-first as the initial internal selection only.
All seven short answers ended with 248046 and were valid UTF-8. Both
hybrids answered Cobalt for the exact target cobalt. CPU-first vs GPU
target-token agreement was 20/21, mean target NLL 0.063091 vs 0.046604.
Independent NumPy predicted BLUE and EOS on the first case, but the
first compared output violation was position 6 layer 6 and the first
route change was layer 8. Uppercase recall and the numerical failures
are distinct observations. No benchmark or native BF16 validation claim.

In the lifecycle control, committed history replay after cancellation and
failure matched a clean request under identical schedules, including the
complete logit row. Prefilling the same IDs wholly on GPU changed the
routed result at zero-based position 2, layer 6. Reproduce in Golden with
scripts/q4_hybrid_reference.py --gate-crossing. Expert 143 gate/up match,
but CPU SiLU product -0.24679133 and GPU-order -0.24679130 at element 76
round the block-4 scale to 3.75 vs 3.5. This changes 2046 down elements.
Do not declare numerical parity or enable public frontends. Future work
must resolve this arithmetic contract and check native serving precision
before extending the private text adapter to other interface combinations.

---


## Historical checkpoint · connected heterogeneous experts

Local implementation pair Engine 93a93ef / Golden 0a77427 on isolated
codex/hybrid-experts branches. Based on 84564f0 / 6890ab6 with selected
CPU backend and tests from 8fd24fc. No prefetch changes. Model revision
00b1f612ea8c24739c2fc38d010d92ce54349e22 remained read-only. Independent
architecture and test-owner reviews approved experimental integration.
See [execution](../hybrid_architecture.md), [scheduler](../hybrid_scheduling.md),
[validation](../hybrid_verification.md) and Golden HYBRID.md with
artifacts/q4-hybrid-results.txt. Golden owns all real-weight runs.

**Recommendation.** Keep hybrid internal, opt-in and drafts OFF. CPU-first
is the simplest and fastest tested choice on this Ryzen 5 7500F / RTX 5070
for short sequences starting with empty slots. The dynamic policy beats
GPU-only and fixed-four but does not earn preference over CPU-first. No
promotion by default, speculative prefetch, public generation or push.

The equivalent warm four-position control reproduced 104.107 ms. Separately,
three held-out prompts repeated three times yielded 135 measured decode
steps per mode. Full decoder through logits, synthetic generation excluded.

| Mode | P50 ms | P95 ms | Tokens/s |
|---|---:|---:|---:|
| Async GPU-only | 90.926 | 106.844 | 11.001 |
| CPU-first | 46.551 | 49.385 | 21.291 |
| Fixed RAM cap 4 | 58.418 | 72.670 | 17.022 |
| Dynamic four workers | 49.892 | 51.850 | 19.999 |
| Dynamic three workers | 52.716 | 56.768 | 18.884 |

Dynamic saved 45.1% median and 51.5% P95 latency against held-out GPU.
It spent 333.9 us per layer at median collecting CPU jobs after GPU
demand. At seven CPU jobs an upload correlated with 605.3 us CPU span
versus 522.6 us on a hit. CPU-first ran eight in 466.9 us. CPU completion
and host staging now constrain the join. The calibration understates mixed
load. Do not tune against these held-out sequences or infer gains on long
contexts. CPU and GPU late counters are observed pre-return stalls. GPU
peak is sampled and team occupancy measures wall time. No Windows TSan.

| Acceptance gate | Decision for this internal experiment | Evidence or limit |
|---|---|---|
| CPU/GPU integration | GO | 5,400 mixed dynamic layers, 37,104 CPU and 6,096 GPU routed experts |
| Activation transfer | GO | One input and contiguous return, 73,728 extra pinned bytes, traced ordering |
| Dynamic assignment correctness | GO | Deterministic bounded search, disjoint rows, complete accounting. NO-GO for preferring it to CPU-first |
| Lifetime and ownership | GO | Same-key exclusion, concurrent independent movement, one-slot rollback, atomic lease drop |
| Connected numerical parity | GO | No differences across 24,380 tensors per experimental replay, 115 positions, independent expert and ordered checks |
| Persistent state | GO | Split, reset, forced last position and abort/retry matched exact control |
| End-to-end improvement | GO vs GPU | Repeated held-out gains in all three prompt groups |
| Tail | GO vs GPU | P95 dropped to 51.850 ms, CPU-first reached 49.385 ms |
| Bounded memory and concurrency | GO within tested envelope | Four persistent teams, eight jobs, ASan and CUDA sanitizers clean, 160 stress cases |
| Maintainability and DSV2 | GO for private draft | Shared cache, legacy and GPU references retained, default weight-free regression suite passed |

Public generation, CLI, COM and bridge remain **NO-GO**. Stop after Wave 3.

## Previous checkpoint · generational expert migration

Started at Engine 62ed0f7 / Golden 5c473a4 on codex/qwen-moe. Reviewed
implementation pair 5d51a3ac5348fd19c19e4911343c80a170db6160 /
544c0b0336d788a54c363c024e4c65b6fa9f02a2. Read-only model
00b1f612ea8c24739c2fc38d010d92ce54349e22. Runs used the local changes
checkpointed in this pair. Reports from development include dirty parent
refs. Golden retains the pre-existing unrelated untracked DSV2 script.
See [contracts](../testing/qwen4-fusion.md), [matrix](../testing/qwen4-test-matrix.md)
and Golden README for replay. Evidence is local, under out/q4-gen-*.

### What caused 320 misses

Sixteen persistent LRU slots never survive the return to a layer. Each
step visits eight distinct physical records at each of 40 layers. Even
before the same layer starts again, 312 other-layer records intervene.
The real control made 21440 accesses and 21392 evictions with zero hits
across three independently cold sequences. No cache recreation between
steps, layer aliasing or incorrect keys. Synchronization affected latency.
A 320-slot pool fits one step but can still evict useful records in order.
There were 3411 common experts across 20480 continuing accesses and 9551
distinct keys summed across sequences. No evidence supports treating equal
IDs across layers as shared.

Golden out/q4-routes.csv SHA-256
e1172509ced35b2a8b0f53855ae741a84f94559583af7591dc1aaef858d378a7
and paired q4-routes.bin
c30ebd8254136044b496c6cb3a553870d67832b6fc82fbb398943fd3f663397c
were captured with synchronous dispatch before the scheduler changes.
Post-change synchronous replay matched the binary bytewise and reproduced
the CSV digest and both traffic totals (q4-gen-sync-routes.log).
The three forced sequences contain 21 text, 28 code and 18 multilingual
steps. Use q4-routes-summary.csv for migration counts, bytes, weighted
and continuing hit rates, and q4-routes-access.csv for reuse intervals.

| Slots | Persistent LRU | Depth 1 LRU | Depth 2 LRU | Depth 1 frequency | Depth 2 frequency | Offline optimum |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 0 | 0 | 0 | 0 | 0 | 936 |
| 320 | 2289 | 2289 | 2289 | 2211 | 2211 | 8119 |
| 640 | 5435 | 5435 | 5435 | 5939 | 5400 | 10360 |
| 1024 | 7094 | 7094 | 7094 | 7991 | 7927 | 11541 |

Counts are hits out of 21440 in deterministic replay. Recency already
orders the age buckets for pure LRU. Depth one plus historical frequency
gave the most hits among tested online policies at 640 and 1024, while
LRU won at 320. This small sample does not select a global default.
GPU replay confirmed every hit and displaced key for all three 1024-slot
policies (depth 0 LRU, depths 1 and 2 with frequency) and the one-slot
depth-one stress case with 21373 protected fallbacks. The 16-slot async
control also matched all hit decisions and output before victim telemetry.
At 1024 depth one, 13449 uploads and 10377 evictions moved 23798059296 B
H2D and 18362143008 B D2H excluding teardown. This saves 44.37% of the
16-slot control traffic (37938165760 + 37853229568 B) and 897 swaps or
3174490176 B over identical-capacity LRU.

### Numerical and lifecycle gates

- **GO for internal ordered residency, asynchronous dispatch and state
  replay.** One shared exclusive cache. No changes to routing or arithmetic.
  All 67 steps compared bytewise to the synchronous capture, including
  index selections, ranked IDs, scores, layer outputs, hidden and full
  logits. Sampled 16 aligned payloads including split-shard (33,48).
  Four-row uninterrupted and split 1+2+1, cancellation after layer 39,
  position rollback and retry matched the existing 1812 tensors.
  Golden q4-gen-integrity.log revalidated 4 shards, 124267 tensors and
  122880 expert fields. q4-gen-ordered.log independently reran the original
  ordered oracle with zero failures and zero logit error. The longer
  sequence comparison is against the frozen synchronous engine.
- **GO for PLE coexistence at C=64.** At 1024 slots with depth one,
  SSD, hybrid and RAM modes all reproduced the ordered four-row split,
  cancellation and retry. Peak process working set / peak commit bytes
  were 18380947456 / 26224234496, 18448408576 / 26324996096 and
  38862106624 / 46742974464 respectively. See q4-gen-ssd.log,
  q4-gen-1024-1-.log and q4-gen-ram.log. Keep admission checks.
- **Keep arithmetic policies separate.** In an independent CPU experiment
  over the first 12 text tokens, the unchanged NumPy reference used a
  twelve-row tile. First threshold failure at layer 7 token 6, first rank
  changes at layer 12 tokens 6 and 7. Exact ranked routes 219/480,
  common experts 3380/3840, index order 117/120, top-eight intersection
  24/96 and top-one agreement 2/12. See Golden out/q4-route-numerics.log
  and local diagnostic .py. Previously observed reduction differences
  cross FP4 rounding boundaries and perturb later routing. Original
  serving kernel order and calibration are unknown. Ordered GPU FP32 is
  the internal device reference contract. Keep portable NumPy diagnostic
  confined to the pinned four-token configuration. Synchronous four-row portable
  replay passed again in q4-gen-numpy.log. No thresholds changed.
- **GO for focused regressions.** Draft Release CPU 42/42, GPU 32/32.
  Default offline Release drafts OFF and empty Golden path CPU 29/29,
  GPU 14/14. Synthetic integration 13/13 in each. Compute Sanitizer
  memcheck 22/22 and synccheck 19/19, zero errors. Includes injected
  transfer-stage exceptions and allocation failure. No live device loss
  was induced. Independent reviews approved scheduler, policy, dispatch,
  tests, telemetry, CPM and cross-module maintainability.
- Public generation, CLI, COM and bridge remain **NO-GO**. No public
  entry point, default scheduler change, speculative prefetch, CUDA Graph
  conversion or fusion. No protected worktree changes or pushes.

### Timing and resource evidence

RTX 5070, driver 595.79, C=64, hybrid PLE. Each four-row repeat resets
decoder state while preserving expert residency. Times are milliseconds
from Q4Stage.Decoder, without profiler or trace dumps. First prefill sees
an empty device pool. First decode follows the three context rows. Warm
medians use three more repeats with complete logits checked after timing.

| Mode | First prefill | First decode | Warm prefill | Warm decode | Warm decode misses |
|---|---:|---:|---:|---:|---:|
| Sync 16 LRU | 415.334 | 291.472 | 288.584 | 285.562 | 320 |
| Async 16 LRU | 195.050 | 119.013 | 120.749 | 119.522 | 320 |
| Async 1024 LRU | 224.269 | 96.415 | 63.470 | 105.024 | 250 |
| Async 1024 depth 1 frequency | 131.631 | 97.394 | 65.896 | 104.066 | 250 |

The same-capacity gain isolates batching and stream scheduling. At 1024
both policies see 70 hits in this short decode. Their sub-millisecond
median difference cannot establish policy superiority. The 67-step trace
is the evidence for migration savings. The new warm median is 2.74x
faster than the fresh synchronous control, 2.76x versus 286.895 ms prior.

Golden q4-gen-base.log, q4-gen-base-*-*.log, q4-gen-profile.sqlite and
q4-gen-cpm.log. Profiled warm decode median wall 119.35 ms, idle 65.42 ms
(previously 244.34), kernel union 19.91 ms, copy union 33.93 ms, 5438
kernel launches including 960 expert GEMMs. Synchronizing calls counted
by the analyzer fell from 3323 to 203, including 40 terminal upload joins
and 42 stream joins. Expert bytes 442376000 each way. Compute/copy overlap
0.470 ms, upload/compute 0.035 ms, recovery/compute 0.436 ms, duplex
0.157 ms. Median critical-stream gap 97.10 ms includes 32.71 ms of DMA on
other streams in that sample. Only the per-sample critical path is additive.
Independent reconstruction verified all eight ranges and external event
dependencies. Remaining idle time and limited overlap justify studying
submission gaps and staging before any further optimization wave.

Hybrid initialization 14.6005 s, timed peak process working set
18446266368 B. Separate 679-sample NVML run rose from 2246082560 to
10048741376 B device-wide (9.36 GiB including desktop). CUDA free after
warmup 3938451456 B. Pinned runtime payload 28443360 B, plus one stride
during isolated payload checks. PhysicalDrive3 read delta only 16384 B
in the sampled run, consistent with warm filesystem cache. This is
whole-drive activity, not per-expert SSD traffic. No forced OS cache
flush. Logical model bytes, process commit and observed physical use
must remain distinct.

## Previous checkpoint · independent NumPy verification

Continuation from Engine fb76652 and Golden 701d1be on codex/qwen-moe.
Implementation pair b3c2ed8f0c76ccbce63e92a088b8120b756f4b58 /
620b63a621020f2c8e5322d359272799a0bb12f0, model
00b1f612ea8c24739c2fc38d010d92ce54349e22.
Use Golden README, [arithmetic design](../testing/qwen4-fusion.md)
and [verification matrix](../testing/qwen4-test-matrix.md).
The earlier portable NO-GO is superseded **only for the new private
NumPy arithmetic policy**. Hardware-order and portable captures are
different numerical trajectories. Their cross-comparison still fails.

### Evidence and scope

- NumPy policy GO for the four-row fixture [9707,11,1879,0] on this
  Windows x64 RTX 5070 host. Python 3.11.9, NumPy 2.4.4, OpenBLAS
  0.3.31.188.0 SkylakeX with OPENBLAS_NUM_THREADS=4. Explicitly select
  BLACKWELL_Q4_NUMPY=1 for Q4Stage.Decoder. Separate output out/q4-portable.
  The original Q4Stage.Decoder hardware policy defaults to out/q4-decoder.
  Reject portable row five before staging. No public generation or timing
  mode is enabled by the new selector.
- Golden out/q4-np-final.log and q4-np-compare.log. Fresh checkpoint
  rehash and uninterrupted default CPU reference from the original Python
  scripts. q4_decoder.py SHA-256
  f8418fe7bb46940c1e72db3913991fdb1f7d08f0d5392f97259b6aa695b8d437.
  All 1812 comparisons across 40 layers and final mixer/head have zero
  max absolute and relative L2 error, exact choices and top-eight order.
  Independent byte comparison against a separate CPU dump also passed.
  All four 248320-logit vectors match. First token top eight
  13,6,3296,17,14,321,16,15. Forced decode after three tokens gives
  38789,3336,5659,724,20147,89383,174545,85046. Split 1+2+1, reset,
  cancellation after layer 39, position rollback and retry passed.
- The previous failure at L7/t1 shared, FP4 transition at L11/t1 and
  L12/t0 routed all now match exactly. Synthetic probes established
  different dot reduction orders for narrow and wide CPU projections.
  Matching those orders, separate operations, host scalar softplus,
  FP32 elementary functions and FP64 expert accumulation prevents small
  pre-quantization errors from changing later discrete choices.
  No captured values enter the decoder. No thresholds, oracle code,
  input IDs or comparison sites changed.
- Hardware-order regression GO by byte-exact replay against the
  previously verified captures (BLACKWELL_Q4_REPLAY_ONLY=1, NumPy
  selector off). See Golden out/q4-np-ordered-replay.log. This is
  evidence for the existing --ordered result. The ordered oracle was not rerun.
- Engine out/q4-np-*.log. Default 29 CPU, 14 CUDA, draft 40 CPU,
  29 CUDA. Both integration suites 13/13. Synthetic memcheck 19 and
  synccheck 16 with zero errors. Default drafts OFF, Golden path empty.
  Review covered the new internal policy, preserved FP32 FMA, scratch,
  four-row checks, regression test and separate Golden capture paths.
  The independent reviewer also verified the unchanged Golden scripts
  tree, all 1812 comparisons, replay and suite logs and approved this scope.

No claim for different BLAS builds, longer contexts, native serving or
portable and hardware-order equality. Public generation remains NO-GO.
No performance or optimization work in this continuation. No push.
The unrelated untracked Golden DSV2 script remains untouched.

## Historical checkpoint · PLE residency and ordered full-model replay

Three waves complete. Start pair 01ffbca / eefb267 confirmed on
codex/qwen-moe. Both repositories are local. Protected worktrees, shared
ExpertCache, application, CLI, COM and bridge guards unchanged. No model
writes or network acquisition. Golden scripts/check_dsv2_mla.py remains
untracked and unrelated. Read [contracts](../testing/qwen4-fusion.md),
[matrix](../testing/qwen4-test-matrix.md) and Golden README full decoder section.
Resolve the final documentation commits with git log -1 in each repository.

| Artifact | Revision |
|---|---|
| Engine implementation, all runs | 9d975fa59514a05e637fd455b6ff237df5a8cac8 |
| Golden capture and portable reference | d3fa076abc5d9230d119c004a9b23478c641f727 |
| Golden independent hardware-order check | 9bcbaee482b5e672222e93cebcb5253dcd90e6ed |
| Golden timing, replay and CPM | 495890ba8319a6e18e0e9f9361c176f1b25b2cde |
| NVIDIA export | 00b1f612ea8c24739c2fc38d010d92ce54349e22 |

Reviewed Wave 2 working tree captures and initial tests predate the first
two implementation commits. Their logs can report dirty starting HEADs.
Identical source was checkpointed after cross-review. All 18 manifest file
sizes and SHA-256 digests rechecked. Complete reference independently
rehashed the four shards and verified 124267 tensors, 122880 expert fields.

### Decisions and scope

- PLE residency GO for SSD ranges, bounded hybrid and pageable RAM.
  Persistent state GO for one-owner C=64, split and cancellation cases.
- Complete decoder layer, first-token prefill and forced decode GO for
  independent ordered FP32 verification on the tested RTX 5070 SM120.
  Portable NumPy parity remains **NO-GO**. No native BF16 serving claim.
- Full-model optimization NO-GO pending disposition of portable divergence.
  Public generation NO-GO. No release, fusion, graph capture or tuning.
- The PLE and decoder owners cross-reviewed the two paths. The memory
  auditor reviewed transaction, rollback and capture code. Review caught
  producer reentry through the trace callback, fixed before running.
  The PLE owner reviewed the Golden reference, independent arithmetic
  helpers, timing and CPM. The decoder owner checked final run evidence
  and signed off the scoped decisions. Lead owned registration and tests.
  Four concurrent slots required combining roles.

### Gate A · real residency

Golden out/q4-s4-ngram.log, seed 417, 11 multilingual/EOS tokens. Exact
176 hash addresses, 22528 decoded values and byte-identical split 9+2
projection/history. Worst relative L2 2.99708e-7, max absolute 7.62939e-6.
Times in microseconds are p50/p95. First is an empty private cache.
The oracle had already accessed the file. No OS purge or physical-cold claim.

| Mode | First | Warm | 11-token tile | Hits | Source bytes | Process read bytes | Peak working set B |
|---|---|---|---|---:|---:|---:|---:|
| SSD | 32/48.6 | 31.2/36.2 | 263.1/275.5 | 0% | 450560 | 1805824 | 5029888 |
| Hybrid | 40.1/65.3 | 2.3/2.5 | 5.8/9.8 | 95% | 22528 | 90112 | 72167424 |
| RAM | 3.2/10.4 | 0.3/0.4 | 3/9.4 | 100% | 20480458752 | 20480458752 | 20485558272 |

Ten passes by row and ten by tile. Hybrid used 67108792 B. A one-row
cache forced 175 evictions. RAM setup 14.21 s. Cancellation, budget,
duplicate, reinit and concurrent access covered across real and synthetic
cases. The explicit event ordered a 2048-byte upload per single-token run.
Observed compute/copy overlap was zero in all eight profiled ranges.

### Gates B–D · numerical evidence

Unpadded [9707,11,1879,0]. All 40 layers include four-way HC, 30 linear
and 10 full-attention layers, PLE at layer 1, top eight in ID accumulation
order plus shared FFN, final normalized HC mixer and separate LM head.
Golden out/q4-decoder contains 1812 tensors. Uninterrupted reference reads
checkpoint weights independently. No engine library, route input, selected
hidden states or CUDA operator is linked into either calculation. Only
localization reuses captured inputs. The ordered check adds independent
arithmetic primitives after the portable failure, retaining every threshold.

- out/q4-s4-ordered.log has zero absolute and relative L2 error for all
  1812 comparisons. Four full 248320-logit vectors and top-eight orders
  match. t0 IDs 13,3296,6,14,17,321,15,16. t3 IDs 510,20612,59,8,695,12,360,4.
- out/q4-s4-compare.log has 1217 portable failures. First L7/t1 shared
  relative L2 1.3319615e-5. At L11/t1 component 831 crosses a quantizer
  boundary (0.23925836 vs 0.23924369), changing packed byte 415 from
  0x6d to 0x5d for all eight experts. Routed relative L2 0.045118, reduced
  to 1.165e-7 in a diagnostic using captured MLP input and scores.
  First t0 failure L12 routed remains on a captured layer input. Portable
  t0 hidden/logits relative L2 0.209098/0.155695, max absolute 2.92741/1.69612.
  t3 values 1.32067/1.85128 and 11.3336/10.6786. Top one 13/38789 vs
  engine 13/510. 86 route rows differ. No index ID differences.
- out/q4-s4-model.log verifies unbroken vs reset 1+2+1 byte for byte,
  abort after layer 39 on the fourth token, unchanged position 3 and
  successful retry. The fourth token completes one group. SSD one-slot
  and RAM 16-slot runs used BLACKWELL_Q4_REPLAY_ONLY=1 against the same
  hybrid captures. See q4-s4-ssd.log and q4-s4-ram.log. Working set peaks
  18354466816 and 38835601408 B, commit 24411693056 and 44943900672 B.
  Large contiguous state allocations use DeviceBuffer unwind. No injected
  real CUDA OOM or device-loss recovery claim. The four-token gate exercises
  persistent histories through their outputs, without dumping every state
  element. Separate long indexer and PLE history probes remain necessary.

### Hardware-order baseline

Golden out/q4-s4-base.log, q4-s4-profile.{nsys-rep,sqlite}, q4-s4-cpm.log
and q4-s4-memory.log. Hybrid, 16 slots, no capture I/O inside timed ranges,
each row rechecked bytewise. Init 14.523 s. Application-first prefill
402.265 ms and first conditioned decode 289.380 ms. Median of three
subsequent repeats 287.728 and 286.895 ms. Process peak working set
18419302400 B. Separate 1120-sample NVML run rose from 2117087232 to
8121569280 B device-wide, including desktop. Sampling may miss peaks.
Minimum observed CUDA free 5723127808 B. Pinned payload 16 MiB peak on
load then 3670080 B. PhysicalDrive3 read delta 10610712576 B across
the separate run including other processes and initialization. Logical
dense and expert reads 5650704640 and 18119639040 B. No physical
per-lookup SSD attribution. The OS may satisfy ranges from file cache.

| Profiled warm median in ms | Prefill | Decode |
|---|---:|---:|
| Wall / GPU idle | 303.89 / 242.93 | 305.40 / 244.34 |
| Kernel union / transfer union | 18.82 / 41.56 | 18.96 / 41.51 |
| BF16 GEMV / expert GEMM | 9.93 / 4.39 | 9.96 / 4.39 |
| Host launch / synchronization intervals | 24.04 / 211.15 | 23.88 / 211.10 |
| PLE kernel sum / PLE BF16 projections | 0.106 / 0.073 | 0.104 / 0.072 |
| CPM device delay / host | 169.60 / 57.38 | 169.38 / 57.58 |

CPM propagates max(host submission, stream predecessor) with observed delay
and inferred host joins. Medians and overlapping categories are not additive.
See the log for each per-range critical path and all 40 per-layer submissions.
Decode layer 0/1/3/33/39 median host spans 8.20/7.93/7.49/7.58/7.64 ms.
5408/5438 launches, 3323 warm synchronization calls, zero hits, 320 misses
and 320 warm evictions, 566241280 B each direction per token. First prefill
had 304 evictions. Repeats hit all 16 PLE rows. Dominant opportunities
are reducing synchronous expert status and ownership joins, then safe
prefetch, static CUDA Graph islands and only then measured fusion. Preserve
rounding points and explicit last-use events. PLE pipeline changes rank
low on this workload. No new optimization wave started.

### Regression evidence

Engine out/q4-s4-*.log. Default disconnected Release drafts OFF and Golden
empty, CPU 29/29 GPU 14/14. Draft CPU 40/40 GPU 28/28. Default and draft
synthetic integration 13/13 each. Draft memcheck 18/18 and synccheck 15/15,
zero errors. Golden synthetic 3, nine pinned projections and negative
controls, Layer0, Ple, Both, CrossShard, Activation, Hyper, Ngram, Indexer
and Layer0 chain all passed. Portable full-model failure above remains open.

## Historical checkpoint · Stage 3 complete, public generation blocked

This update supersedes the older acquisition holds below. Stop after three
waves. Resume from the [decoder contracts and fusion matrix](../testing/qwen4-fusion.md),
[test matrix](../testing/qwen4-test-matrix.md) and Golden README Stage 3.
Both branches are codex/qwen-moe. No push. Starting pair 4148371 / 7d6d85b.
Verified implementation pair and model:

- Engine 224715d48df52a391bf601ee8292e11b99289a2b
- Golden 4d18574ecfe833bab160de7ca97479c40f31d39f
- NVIDIA Qwen4-35B-A3B-NVFP4 00b1f612ea8c24739c2fc38d010d92ce54349e22

Documentation-only updates are Golden eefb267d189ece6a8e7210d4476533bc5ab53613,
engine skills 1e87535fdb62b4353562c5734efc311f1e68dcc5 and this handoff.
Resolve the handoff commit with `git log -1 -- docs/handoffs/qwen4-drafts.md`.
No change to the shared ExpertCache, application, CLI, COM, bridge,
public API or protected worktrees. Golden's existing untracked
scripts/check_dsv2_mla.py remains outside these commits.

### Work and review

1. The model fetcher resumed only the two pending shards. The architect and
   persistent test owner agreed on contiguous, caller-owned views and independent
   precision gates. Golden prepared source-based references. Three worker slots
   required rotating assignments while the hidden fetch continued.
2. Activation, HC, PLE and indexer developers implemented the private operators.
   The test owner extended four existing test files, the CUDA fixture and private
   kernel registration. Golden owns all real inputs, plans and reference code.
3. Independent review, parity, trace analysis and a targeted optimization of
   the Golden schedule. The test owner reviewed acquisition and full-checkpoint
   logic. Lead reviewed the split consumer and split PLE history. An independent
   reviewer signed off production, synthetic cases, Golden oracles, ranking
   check, phase correction, connected schedule and CPM. No tolerance changes.

| Engine | Golden | Scope |
|---|---|---|
| 755af44 | 8e5db5e, 496cdb3, 3ea5025 | Contracts, allowlisted acquisition, integrity, actual split and manifest |
| 3e70bc8, 4af6e79, 704ca40 | 4d18574 | HC including shared stream primitives, NVFP4 activations, PLE and indexer |
| 6762984, 224715d | 4d18574 | Rotary precision, synthetic cases, real replay and connected branch comparison |

### Gate decisions

1. **Acquisition passed.** Rehashed 1 and 2 before the download. Free bytes
   204,150,034,432 before and 187,758,678,016 after. Added 10,007,327,728
   and 6,384,025,288 bytes. Four final files total 46,877,949,588 bytes.
   Independent streaming SHA-256, pinned headers, sizes, metadata, gap-free
   coverage of 124,267 entries and 122,880 expert fields passed. Manifest
   stage3_complete, empty remaining list and null progress. Keep all model
   files at F:/AI/models/Qwen4-35B-A3B-NVFP4 strictly read-only.
2. **Operator parity passed for the cases below.** Private text-only FP32
   verification mode with BF16 parameters. Upstream serving precision,
   training calibration and all-layer operator coverage remain unverified.
3. **Decoder layer pending.** Connected routed expert branches and separate HC,
   PLE and indexed attention checks do not form a complete decoder layer.
4. **Replay partial.** Real indexer updates and split PLE history passed.
   Full KV append, recurrent state rollback and whole-prefix replay remain open.
5. **Optimization partial.** Conversion reuse and status aggregation passed in
   Golden. No new fused device kernel, achieved occupancy, measured DRAM
   counters or CUDA Graph acceptance. Host reads and transfer drains prevent
   capture of the whole current replay.
6. **Internal full model blocked.** No all-layer bank, prefix or fit verification.
7. **Public NO-GO.** No creation or generation test. Retain all refusals.

### Release evidence on RTX 5070

Engine out/q4-final3-*.log. Offline core-Release has drafts, legacy parity
and Silero off, Golden empty. Draft tree q4-verify opts into Golden.

| Check | Result |
|---|---|
| Default CPU / GPU selections | 29/29 and 14/14 |
| Draft CPU / GPU selections | 39/39 and 27/27 |
| Existing default synthetic integration | 13/13 |
| Draft memcheck / synccheck | 17/17 and 14/14, zero errors |

Golden out/q4-final3-*.log and q4-final3-route.{nsys-rep,sqlite}.
All requested cases above and below completed with no skips. Seeds 411
(staged routes) and 417 (semantic probes). FP64 independent weight dots,
FP32 semantic intermediates. Relative L2 <1e-5 and maximum absolute error
<2e-5 times reference peak + 1e-6 for new continuous probes. Keep existing
stricter stage-specific tests. Maxima may come from different intermediates.

| Probe | Result | Worst relative L2 | Worst absolute |
|---|---|---:|---:|
| Synthetic and pinned dequant | 3 synthetic, 9 exact projections, negative controls passed | 0 | 0 |
| Layer0, Ple, Both | 1 + 1 + 2 cases, unchanged router IDs, exact explicit rows | see logs | see logs |
| CrossShard | 18 projections × 3 rows, layers 0/1/3/20/33/39, actual 33:48 gate shard 3 and up/down shard 4 | 1.66989e-7 | 5.04051e-7 |
| Activation | 3 projections, exact local scales, packed codes and FP32 recovery | 0 | 0 |
| Hyper | Layer 0 attention and MLP, actual final collapse, 16 intermediate checks | 4.65653e-7 | 5.34058e-5 |
| Ngram | 11 multilingual/EOS tokens, 176 addresses, 22,528 exact decoded values, byte-identical 9+2 vs full outputs and history | 2.99708e-7 | 7.62939e-6 |
| Indexer | Layer 3 projected inputs, 12 updates to 2055, exact raw tails and selection sets, 4609/4609 group ranks, pre-gate attention | 1.949e-7 | 1.90735e-6 |

The initial key check failed (relative L2 1.56366e-5 and max 0.000752449).
Keeping the rounded FP32 angle and replacing fast sincosf with double sincos
then casting to FP32 reduced key errors to 6.65846e-8 and 7.15256e-7.
See Golden out/q4-w3-Indexer.log and q4-final3-Indexer.log. CPU supplies
projected QK and prepared main-attention Q/K/V. Device capacity 4..4096,
one unpadded sequence. No compressed main KV claim.

### Measurements and next actions

Unprofiled median of seven warmed repetitions. Isolated M=3 projections
remain separate. Prior hot/cold 0.384/3.201 ms, latest 0.3575/3.2307 ms.
Explicit PLE rows (12 reads) 5.30 → 5.00 µs. Worst projection relative L2
1.6353e-7 unchanged across 156 comparisons. Cold was 0.9% slower in this
run. No throughput or statistical regression claim.

Connected M=1 fixed layer-0 top eight on one input, per-expert activation,
gate/up, FP32 SwiGLU, requantization and down. Excludes preload, router,
FP8 weight scale expansion, weighted accumulation, shared FFN and residual.
Both schedules match the independent reference and each other byte for byte.
Reuse requires identical calibrated gate/up input scales for the same row.
Together with paired status reads this cuts 80 kernel launches to 65, resets
48 to 33 and host reads 41 to 18. Extra scratch 512 floats. Avoids 15 reads
of 2048 floats and 15 writes of 2048 floats plus 1152 encoded bytes each
(263,040 logical bytes). Observed registers/thread for quantize, GEMM,
scale check and SwiGLU were 26, 36, 16 and 16. Kernels unchanged by reuse.

| Schedule | Wall ms | Profiled CPM µs | Mask swaps | Mask dots | Mask issue | Mask gaps | Status waits µs |
|---|---:|---:|---:|---:|---:|---:|---:|
| Resident | 2.3988 | 2678.34 | 2678.34 | 2583.68 | 2678.34 | 726.66 | 2164.79 |
| Resident reuse | 1.2120 | 1380.73 | 1380.73 | 1289.18 | 1380.73 | 384.44 | 1092.65 |
| One slot | 5.5035 | 6409.57 | 4210.43 | 6317.06 | 6408.25 | 3436.27 | 2571.31 |
| One slot reuse | 4.2942 | 4710.91 | 2500.25 | 4603.16 | 4709.66 | 3058.64 | 1199.31 |

No observed overlapping GPU work in these serialized ranges. Cold reuse
spent 998.03 µs in DMA and 1570.76 µs inside swap waits, which overlap.
Never add mask deltas. Profiled resident reuse dot time was 91.62 µs
vs 253.95 µs of host issue, largely hidden. Optimize exposed joins first.
Memory-only repeat (Golden q4-final3-memory.log, 152 samples) observed
627,449,856 bytes peak summed Python and child RSS and device-wide NVML
usage rising from 2,477,105,152 to 2,653,601,792 bytes, including desktop
usage. Sampling can miss peaks. Exact pinned staging 3,539,008 bytes.
CUDA free after eight slots 11,546,918,912 bytes on the timing run.

Next, verify layer 0 GDN and connect HC, shared FFN and ordered routed
accumulation. Validate layer 1 PLE and layer 3 with actual device projection,
KV append, attention gate and output projection. Compare complete layer
states and a 0..3 internal prefix with split prefill, decode, reset,
cancellation and one-slot replay. Measure full state peaks. Before any
fusion, define a device-side fail-closed status contract, retain an unfused
path and compare against Golden. Capture only stable islands with explicit
stream dependencies. Existing cache leases still require legacy-stream
consumers. No authorization to release public inference.

## Historical draft checkpoints

Verified source pair `(a8be937, 658b5e5)`, synthetic suite `(a8be937, q4-synthetic-v1)`. The engine and Golden branches are both `codex/qwen-moe`. Public generation remains blocked. [Session A](orchestrator-handoff-qwen4.md) is the historical starting state. Its dirty inventory was checkpointed locally before draft writes.

## Checkpoints

| Engine | Golden | Boundary |
|---|---|---|
| 88f1291 → c5858c5 | 02428aa | Original 17 engine paths and five Wave A source/documentation files. Golden's unrelated untracked DSV2 script remains outside Git. |
| 89a1fcd | q4-synthetic-v1 | Joint ranges, constructor rollback, norm aliasing and Q4 schema rejection checks |
| 30ea684 | q4-synthetic-v1 | Audit corrections for block table capacity, page ownership and router aliasing |
| a8be937 | 658b5e5 | All five private drafts, validation extensions, external synthetic reference cases |

No pushes, downloads, model reads, public headers, application or UI changes. The existing disconnected build uses local dependency source overrides read-only. Work and generated build output stayed in the MoE and Golden trees.

## Freeze and dispatch

Architect, test-auditor and frontend review approved private synthetic work only. The runtime allowed three concurrent workers. The first three rows launched together, followed by lookup and decoder as capacity became available. All operators are internal. `BLACKWELL_Q4_DRAFTS` defaults off. No engine integration case or unit file was added.

| Owner and source | Frozen contract | Existing engine validation harness |
|---|---|---|
| draft-nvfp4-gemm · kernels/q4_gemm | Contiguous byte views. FP32 X[M,K] times transposed E2M1 W[N,K/2], low nibble first. Positive FP32 input, global and [N,K/16] multipliers. FP32 sums and Y. Caller stream. Read invalid-scale status after completion and before consuming Y. | test_moe_ffn |
| draft-moe-router-offload · core/q4_offload | Existing FP32 router, 1 ≤ k ≤ E ≤ 1024. Lower ID wins ties. Reject the entire invalid row. One complete aligned gate/up/down record including scales per (layer, expert). Exclusive pageable RAM or GPU ownership between transfers. One transient pinned record. Idle LRU, default-stream consumer drain, cancellation and retry. | test_moe_router, test_moe_storage |
| draft-norms-rope-mix · kernels/q4_mix | Element counts. FP32 rows, BF16 weights, explicit norm offset, existing double sum of squares. Exact in-place or disjoint. Even partial half-split RoPE leaves suffix intact. FP32 [4,4] × [T,4,H] into disjoint output on the default stream. No implicit residual join. | test_rmsnorm, test_rope |
| draft-ngram-lookup · core/q4_ngram | Explicit part and row, same-handle extent validation, unaligned binary range read up to 1 MiB. Two previous IDs per sequence, rewind from retained prefix. | test_embedding |
| draft-decoder-glue · core/q4_decoder | Plan only. Contiguous layer completion commits a chunk. Cancel discards pending progress. Reset returns to zero. No logits or model dispatch. | test_moe_config |
| Lead · core/moe_storage, moe_slice, paging/paged_kv_cache | Per-physical-file half-open ranges across resident tensors and expert layers. Pool setup rolls back after each of five device operations and two pinned allocations. Reject over-capacity prefixes, append and upload. Preserve references on exhaustion. | test_moe_config, test_offload_pool |

The planner accepts caller-estimated byte bounds. Include KV, indexer, PLE, scratch with state and allocator slack, resident weights and two four-stream FP32 buffers. Reserve at most 16 slots and 96 MiB of expert VRAM, with at most 96 MiB pinned. Cap planned device use at the smaller of 9 GiB and free minus 1,536 MiB, saturating at zero. Count the cold host bank, staging, metadata and other host costs within the caller's RAM budget and 64 GiB. Validate actual free memory before and after future model initialization. The standalone cache does not enforce the whole-engine budget.

## Verification on RTX 5070

Release, SM 120, VS 2022 toolset 14.43.34808. Exact commands and maintenance rules are in [q4-test-maintenance](../../.claude/skills/q4-test-maintenance/SKILL.md) and [golden-dumps](../../.claude/skills/golden-dumps/SKILL.md#q4-orchestration-only). All logged rows below use `(a8be937, 658b5e5)`. Paths are local ignored artifacts in MoE.

| Scope | Passed | Evidence |
|---|---:|---|
| Draft CPU selection including 9 Q4 cases | 37/37 | out/q4-final-cpu.log |
| Draft GPU selection including 8 Q4 cases | 21/21 | out/q4-final-gpu.log |
| Existing synthetic integration label | 13/13 | out/q4-integration.log |
| External CPU dequantized dots vs GPU, layer seeds 0/1/3 and distinct expert slices | 3/3 | out/q4-golden.log |
| Restored default CPU and GPU selections | 29/29 and 14/14 | out/q4-default-cpu.log, out/q4-default-gpu.log |

Build records are in `out/q4-audit.log` and `out/q4-default.log`. Earlier initial logs predate the final decoder and RMSNorm selections. The restored core-Release cache has drafts, legacy parity and Silero off, Golden empty and FetchContent fully disconnected. Zero Golden cases discovered in the restored configuration. Shared paged-KV safety tests remain active. No full validation sweep, sanitizer, timing, PTX tuning or model parity run.

## Follow-up

[The bounded range gate](../testing/qwen4-metadata.md#nvfp4-range-gate) at `(132c249, c03c154)` supersedes the original header and sampled weight blockers below. Keep the remaining model and public gates closed.

## Stop gates at the draft checkpoint

- The shallow audit found no new shared-memory bank conflict pattern. The draft GEMM and mix use no shared tile. The norm reuses the existing warp reduction. This was source inspection. Status and view lifetimes still require the caller to honor the declared stream. No multi-stream offload support or device-fault recovery claim.
- [Metadata](../testing/qwen4-metadata.md) identifies an export only. Independent arithmetic checks cover the chosen synthetic encoding. Actual headers, shapes, padding, nibble order, scale direction, activation quantization and group axis remain unverified. Golden alone owns real layouts, reference outputs, dumps, weights and heavy comparisons.
- Require an independently validated slice spanning PLE and the first full-attention indexer. Establish layer numbering, n-gram hashing and FP8 scales, index selection/cache replay, HC injection, stream order and collapse, MTP omission, split-prefill, rewind, reset and one-slot equivalence. No actual model fit or throughput claim.
- Keep the config whitelist and runtime MoE refusal, internal prefix without logits, COM failure with null output and CLI refusal before READY. No template registration. Verify both stops 248046 and 248044, Unicode, newline, both thinking cues, prior reasoning removal, cached vs replayed history and COM UTF-8 sizing in Golden or the appropriate frontend harness. [CLI history](../issues/qwen-cli-history.md) and [playground, overlay, bridge and agent verification](../issues/qwen-gui-runtime.md) remain open including low memory, cancellation/retry, stub and dry run. Public entry points received static review only.

## Stage 1 update | Session B reuse

Requested baseline `(132c249, 658b5e5, 00b1f612ea8c24739c2fc38d010d92ce54349e22)`. Acquisition started at `(ff82405, f73397d)` after the range gate. Actual verification sources `(23491a2, 71c4d25)` at that same model revision. Golden's README contains the offline ladder. Golden owns all checkpoint tests, artifacts and temporary inputs. The normal core-Release cache stayed drafts off, Golden empty. Only the isolated q4-verify test build enables the private launchers.

The dedicated fetcher is the only checkpoint writer. Treat the staged directory as read-only. Shard 2 alone covers all 3,094 layer-0 entries. Shard 1 contains 128 PLE tensors and one FP32 scale. The full index remains intact. Never open a partial file or use missing shard names as substitutes.

| Contract | Evidence and remaining work |
|---|---|
| NVFP4 | Group 16 along K, packed U8, E4M3FN blocks, two rank-zero F32 values. For FP32 inputs leave the activation multiplier at 1. No runtime FP4 activation quantizer tested. |
| Exclusive cache | The standalone Q4 residency loop was removed. Ported the Session B state machine from `79af7b8:src/core/moe_storage.cpp` into ExpertCache. Session B was inspected read-only at that revision. The checked-out branch had advanced to e43574a with unchanged storage files. Keep the existing lazy BF16 disk path. |
| Record mapping | Per-projection byte offsets, including origins at 8 mod 16. Down/gate/up packed planes, corresponding scale planes, then three input/global pairs. 1,769,496 source bytes, eight zero tail bytes, 1,769,504 stride. Two transient pinned ranges total 3,539,008 bytes. Layer 33 expert 48 maps gate to shard 3 and up/down to shard 4. Tested the split with a second stream holding layer-0 bytes only. |
| Router and norms | BF16 router [256,2048], shared intermediate 512. Layer 0 uses linear attention. Real HC RMSNorm passed in place with explicit zero offset. Injection [4,8192], norm [8192] and low-rank weights [256,8192] and [8192,256] require independent equations. The 4-by-4 primitive alone cannot implement them. No layer-0 RoPE claim. Layer 3 index_qk_proj [640,2048] and q_layernorm/k_layernorm [128] were checked for shape and finite values. |
| Lookup and decoder | Layer 1 PLE stores 128 E4M3 parts [1250028,128] with separate F32 [1]. Explicit row reads do not verify hash derivation, convolution or trained scale direction. The planner accounts for the padded bank, two pinned ranges and four-stream scratch. No public model path. |

One-slot cold mode is a correctness stress case. Session B measured host staging and DMA dominating misses. Do not extrapolate its timings to Q4. Promotion frees the incoming host block or reuses it for the retired victim. A last-use event precedes victim download. Publish owners only after transfer completion. Clear drains both streams and returns all owners to RAM. If CUDA cannot drain, reconstruct the cache. The test did not inject a CUDA failure.

Layer 0 passed before shard 1 completed. A deterministic probe selected [253,151,159,110,252,74,200,199]. The three projections of expert 253 had worst row relative L2 8.49094e-7 and max absolute error 5.0373e-6. All 256 records were loaded once (452,990,976 source bytes), then the file was closed. Eight evictions, nine writebacks, cancellation and replay yielded 255 RAM owners and one GPU owner. The first PLE attempt correctly rejected the partial shard.

Engine evidence under `out/q4-stage-*.log` records 37 CPU and 22 GPU checks, seven focused memcheck passes with zero errors, and default-off 29 CPU, 14 GPU and 13 integration passes. Golden's staged layer and PLE test logs live under its own `out/`. The Q4 checks are operator tests. Neither end-to-end equivalence nor complete model fit follows.

After Stage 2, both selected files matched their pinned SHA-256. The combined offline rerun passed Layer0 and Ple. All 12 mmap probes agreed exactly on bytes and E4M3FN values under the shared 0.005126953125 multiplier, including last rows and out-of-range rejection. See Golden's `artifacts/qwen4-nvfp4-manifest.json` and `out/q4-stage-Both.log`. No tuner or public application ran.

**Hold Stage 3.** The current two shards already cover an early prefix including PLE and the first full-attention indexer. Establish a trusted reference for activation quantization, HC injection/mixing and collapse, n-gram hashing and index selection before expanding coverage. Keep the remaining 16,391,353,016 bytes on hold. The split-shard test is a simulation until actual shards 3 and 4 are available. Public generation remains blocked.

## Hot-expert checkpoint | Stage 3 remains NO-GO

Verified implementation pair `(056247b, 7d6d85b, 00b1f612ea8c24739c2fc38d010d92ce54349e22)`. Baseline engine `6f44196` ran with local timing instrumentation on Golden `a0c788a`. Golden's README documents reproduction. The baseline numerical check covered expert 253. The final opt-in probe compares all eight routed experts in both modes. Model storage stayed read-only. Only staged shards 2 and 1 were opened, with both SHA-256 digests verified again.

### What the clocks measure

On the RTX 5070, replay the fixed real layer-0 top eight on a deterministic FP32 input. Each expert runs independent M=3 down, gate and up dots. Use a single 96-byte status download after all 24 projections. Time one row of validated dispatch, after preload and FP8 scale expansion. Exclude CPU oracles, router selection and output download. Warm up once, then take seven samples per mode. One slot forces eight misses and eight evictions per replay. Eight slots give eight hits and zero transfers of expert records. This is a fixed working set. There is no trained activation quantizer, nonlinear FFN join or end-to-end tokens/s result.

| Median wall time without profiler | Before | After | Speedup |
|---|---:|---:|---:|
| Eight slots | 9.373 ms | 0.384 ms | 24.4× |
| One slot | 12.634 ms | 3.201 ms | 3.95× |
| PLE explicit 128-byte row, 12 probes including open | 17.75 µs | 5.30 µs | 3.35× |

Final hot samples ranged from 0.344 to 0.834 ms. The PLE measurements are separate file-cache-sensitive probes against Python mmap references. The after trace also recorded single GPU calls of 2.27 µs router projection, 1.92 µs top-k and 12.51 µs HC RMSNorm outside the replay.

### Max-Plus results

Nsight Systems CUDA/NVTX trace medians in µs. Golden `scripts/q4_cpm.py` replays correlated host and GPU timestamps. Each mask removes a single cost and recomputes the makespan. Wait durations include concurrent GPU work. Do not sum medians or mask deltas.

| Profiled route | Full | Mask swaps | Mask dots | Mask host issue | Mask GPU gaps | Mask scale kernels and resets |
|---|---:|---:|---:|---:|---:|---:|
| Before hot | 10114.6 | 10114.6 | 399.3 | 10114.6 | 9646.5 | 10087.1 |
| Before cold | 13165.9 | 10869.3 | 3550.3 | 13165.9 | 11543.1 | 13144.1 |
| After hot | 432.1 | 432.1 | 266.4 | 432.1 | 233.0 | 410.0 |
| After cold | 3535.3 | 1336.8 | 3357.3 | 3530.6 | 2534.4 | 3514.0 |

Before tuning, gate/up consumed 8540 µs and down 1025 µs on the hot GPU path. They now consume 117 and 61 µs respectively. Warp reduction and lane-zero store are fused into the dot. No separately timed epilogue exists. The residual GPU gaps now matter about as much as compute. They include driver scheduling and first-launch latency. The 178 µs of host issue work largely overlaps execution. The final status wait is 186 µs for 0.51 µs of actual copy. Cold still spends 990 µs on record DMA and 1883 µs inside transfer synchronizations. Masking swaps preserves cold submission gaps, so it overestimates the measured resident path. No speculative multi-stream change.

### Working set

One aligned record is 1,769,504 bytes. Eight slots require 13.50 MiB, plus 6 MiB of decoded FP32 scales and 0.281 MiB of output in Golden. The two transient pinned ranges total 3.375 MiB. The layer-0 host preload peaks at 432.01 MiB of records. CUDA reported 11,561,598,976 bytes free just before the hot cache and 11,546,918,912 afterward, well above the 1536 MiB reserve. The planner still caps usage at 9 GiB and 16 slots (27.00 MiB here).

A hypothetical 40-layer bank of 10,240 padded experts needs 16.88 GiB before other weights. The PLE table alone is 19.07 GiB. Neither fits the 12 GB card. The bank fits the host in isolation (about 63.6 GiB visible, 44.0 GiB free at preflight). Even a fixed eight experts per layer would need 320 slots, exceeding the cache policy. Do not extrapolate layer-local hits to full decode. KV, indexer, other weights, allocator slack and actual route reuse remain unverified.

### Review and verification

All three dedicated reviewers signed off before the local checkpoints.

- **opt-nvfp4-gemm / rev-nvfp4-gemm** used one warp per output, CUDA FP4 pair conversion, FP32 FMAs and a full-warp reduction. Invalid scales still leave Y untouched. Changed summation order passed the FP64 oracle with worst row relative L2 1.6353e-7 and max absolute error 4.99267e-7 across 156 comparisons, including replay.
- **opt-moe-router-cache / rev-moe-router-cache** moved exclusive last-use recording to eviction. Hot dispatch drops eight event records. An eviction can wait for newer unrelated legacy default-stream work. BF16 disk fencing stays per release. The extended LRU test consumes a hit asynchronously before eviction. One-slot cancellation and retry retain 255 host owners and one device owner after replay. No CUDA fault injection.
- **opt-ngram-hc-norm / rev-ngram-hc-norm** reused one stable read-only file handle with per-read extent checks, file switching and retry. All 12 PLE rows matched exactly. Four-stream mix, norm and partial RoPE already enqueue on the default stream without a host barrier. Retained their existing math and alias contracts.

Separated record layout and validated offsets from dispatch. Shared checked alignment with the planner and cache. Removed a test-only nested bank adapter and redundant one-shot reader. Centralized test flag propagation. No new engine test files or integration cases. Static review found the config/runtime refusals intact, COM nulling the output before construction and the CLI checking creation before entering serve mode. No live frontend or bridge run.

Engine `out/q4-cpm-*.log` records draft CPU 37/37, GPU 22/22, default CPU 29/29, GPU 14/14, integration 13/13, memcheck 12/12 and synccheck 5/5 with zero sanitizer errors. The default cache remains disconnected, drafts and legacy parity off, Golden empty. The two default Q4-named checks cover shared paged-KV safety. Golden `out/q4-cpm-*.log` records synthetic projections 3/3, Layer0, Ple, Both and Both with rehash. Golden `out/q4-{before,after}*` contains clocks, profiles, SQLite and CPM summaries.

Keep shards 3–4 excluded. Require trusted activation quantization, HC injection/mixing/collapse, PLE hashing and trained scale semantics, and first full-attention index selection with cache replay before Stage 3. Public generation stays blocked.

# Qwen4 development integration review

Audit scope is local development. Public Qwen4 creation and generation
remain blocked. The source reviewed was Engine 9a567a6 and Golden 776df6e.
The integration candidate only changes provenance and CPU verification
in Golden (9ce21bb), plus documentation. No production code was ported
from the divergent branches.

## Ref inventory and recovery

Neither repository had a local develop ref. Engine had no origin/develop
tracking ref or matching live head. The live remote advertised research/e8-lattice-qjl-engine
at 0727ed8 as HEAD and codex/qwen-moe at 01ffbca. Both are ancestors.
Golden has no configured remote. There was no prior develop commit to
restore. Both repositories record the primary Qwen4 starting commit at
refs/recovery/q4/pre-develop. The source branches and the candidate branch
codex/develop-checkpoint were preserved. No force updates, deletes or pushes.

~~~text
Engine, arrows follow ancestry, some intermediate commits omitted
645147d master -> 0727ed8 -> fb60213 -> ... -> 01ffbca -> ... -> 62ed0f7
  fb60213 -> 2177daa wip/e8-uncommitted (excluded, 66 dirty entries)
  88f1291 -> ... -> e43574a DSV2 (excluded, seven unique commits)
  62ed0f7 -> e86598f -> 8fd24fc CPU (divergent reference)
  62ed0f7 -> 5d51a3a migration -> 84564f0
    84564f0 -> 7812d7d speculative prefetch (excluded)
    84564f0 -> 93a93ef CPU + hybrid -> 8452d97
      -> 5dc1ad4 -> f5ae54a -> fb8c54c -> ... -> c95685e -> ... -> 43ccf9b BF16
      -> 7af909c primary -> 2918e36 -> b1da99e measured -> 9a567a6 final

Golden
5c473a4 -> fb5dc7a -> 62dc296 CPU (divergent reference)
5c473a4 -> 544c0b0 migration -> 6890ab6
  6890ab6 -> d480552 speculative prefetch (excluded)
  6890ab6 -> 0a77427 hybrid -> ... -> 588c908 BF16 -> fa72da4 primary
    -> 126fc44 -> 776df6e final -> 9ce21bb integration tests
~~~

Both hybrid tips were eleven commits behind the respective QSA tips.
The CPU tips had two exclusive commits each. Engine 93a93ef already
introduced the adapted SIMD and team sources. All nine CPU-added test
names and the common fixture are retained. The separate CPU timing harness
and artifacts remain on their source branch. Golden CrossShard gained
only missing opt-in per-ISA verification and XML evidence. A CPU request
for an unsupported stage fails explicitly. No speculative scheduler was
admitted. The untracked Golden primary scripts/check_dsv2_mla.py was left
in place and excluded. No DSV2 checkout or dirty E8 file was used as source.

Two independent fast-forwards preserved the entire Qwen4 ancestry. Merging
the CPU branch again would collide in CPU kernels, leases, team ownership
and test registration. Merging the other experiment tips would import
unrelated code. Only an absent-to-new local ref creation is appropriate
after verification. Recheck absence immediately before admission.

## Source findings

Paths and line numbers refer to the reviewed Engine revision unless marked
Golden. No blocking correctness defect was identified in the private
single-owner path. A multi-owner service would need a new review.

| Severity | Evidence | Disposition |
|---|---|---|
| Guard | src/core/config.cpp 84–88 checks qwen3_5_moe_text. src/core/runtime_config.cpp 103 rejects model.moe.enabled() before shards | Keep parser and runtime guards, draft flag OFF and Generation limit 384 at src/core/q4_generation.h 19 |
| Guard | src/kernels/CMakeLists.txt 34–38 and src/core/CMakeLists.txt 47–53 gate the Q4 sources | The model and Golden stay external to default validation |
| Checked | src/core/moe_storage.cpp 334–353 uses cudaStreamWaitEvent(transfer,move.downloaded.value,0). Lines 602–664 enqueue move.key, m.sequence, m.generation and fence retirement. Line 708 checks owners + bool(c.host[c.index(layer, expert)]) != 1 | Demand-only migration, generation validation, exclusive rollback and ordered publication |
| Checked | src/core/q4_hybrid.h 91–157 uses cache.lease_host, submit_batch and cache.migrate. src/core/q4_team.cpp 130–155 waits before job.reset(). src/core/q4_gemv.cpp 179–189 checks CPU features | Keep CPU snapshots, leases and GPU joins through completion |
| Checked | src/kernels/q4_indexer.cu 68–107 checks g >= (op.start + row + 1)/4 and writes ids[2048+j] | FP32 scores, stable completed groups and separate incomplete tail |
| Checked | src/kernels/q4_paged_attention.cu 63–140 uses (h / 8) * 256, atomicOr(mask+id/32,...) and one denominator = sum | Each selected ID contributes once, probability cast preserved before V, no allocation in attention |
| Checked | src/core/q4_cache.h 79–89 restricts compressed reads to phase_ == kv::Phase::decode. src/kernels/kv_int8.cu 27–38 uses __fdiv_rn and __float2int_rn | Independent scales, original BF16 continuation and explicit mixed reader |
| Checked | src/core/kv_pages.h 232–268 locks leases and COW. Lines 344–363 check all tickets before publication. src/core/q4_state.h 95–116 orders seal, stream fence, commit and state swap | Cancellation preserves the committed prefix. Replay uses recorded phases at src/core/q4_generation.h 161–166 |
| Medium | src/core/kv_pages.h 17–18,197–200 defaults to unlimited budget. src/core/q4_cache.h 44–54 constructs store_(geometry_) before total accounting | Aggregate admission remains open, especially for pinned memory |
| Medium | src/core/kv_pages.h 230–235 returns stats_ and position without the lease lock | Owner-thread reads only. Do not expose concurrent polling without synchronization |
| Medium, corrected | Golden scripts/q4_semantics.py, q4_routes.py and q4_decoder.py reported fixed sibling worktrees. A legacy CPU flag could silently bypass CPU checks | Explicit Q4_ENGINE_ROOT and checked XML cpu_probe marker in 9ce21bb |
| Performance | src/core/kv_pages.h 297–303 repeats cudaMemcpyAsync on the consumer stream. src/core/q4_state.h 99 loops over rows | Retain measured limitations and separate tuning from consolidation |

## Dependencies and architecture decision

~~~text
Generation -> DecoderSession -> transactional DecoderState -> Step
  -> recurrent/conv/PLE state
  -> expert policy -> ExclusiveExperts -> ExpertCache + CPU leases + GPU streams
  -> dedicated QSA indexer -> selected QSA dispatch -> borrowed PageView
  -> QsaCache -> PageStore and transfer tickets -> payload codec
Existing GQA callers -> their native block layouts and dedicated kernels
~~~

SOLID, DRY and KISS pass within this scope. The session owns policy and
transaction boundaries. PageStore owns versioned bytes, residency and
leases. Readers do not own allocation. The codec cannot select positions.
GQA uses a different head-major layout and manager. Sharing page views
without a layout and performance proof would be unsafe. Keep one QSA
owner and no universal kernel, speculative execution or duplicate factory.
The [private decisions](../QSA_CONTRACT.md) remain in force.

## Prioritized engineering backlog

### P0 correctness and stability

1. Recover native fidelity. Trace the first BF16 projection and router
   divergence at src/core/q4_forward.h 83 and 281 using the paired
   Golden BF16_RESULTS.md 83–105. The upstream one-row and batched first-down
   projections differed at 31 of 256 entries. Isolate the layer-zero routing
   change (expert 202 versus 86) before tuning later layers. Preserve exact
   route and ordered top-eight requirements and all row_error thresholds.
2. Keep the two failing tasks in Golden scripts/q4_generation.py 18–27.
   Require lowercase cobalt, compact bare JSON, EOS and seven of seven
   tasks. Keep the independent 21-row numerical gate even if answers improve.
3. Compute a checked, per-mode preflight across src/core/q4_state.h 40–48,
   q4_cache.h 44–54, kv_pages.h 140–163 and Golden
   tests/integration/q4_decoder_stage.h 204–212. Include device payloads,
   temporary and retained versions, RAM, pinned staging, descriptors and
   metadata. Inject denials and require retry without ownership changes.
4. Keep position and telemetry on the writer thread. If concurrent polling
   is needed, add an immutable snapshot with explicit synchronization.
   Stress partial reservations, codec failures, cancellation, stream errors
   and leases spanning reset in kv_pages.h 232–268 and 344–380. Require
   generation checks and drain before reuse. No reproduced live race under
   the current contract.

### P1 prefill and migration

* Replace the serial row loop in src/core/q4_state.h 97–107 and
  q4_session.h 85–86,140 with causal batched projection where legal.
  Preserve ordered recurrence, absolute positions and tile rollback.
* Group routed rows by expert for GEMM in src/core/q4_forward.h 259–378.
  Amortize demanded weight moves without reintroducing prediction. Keep
  sequence and generation validation at moe_storage.cpp 570–602.
* Evaluate bounded activation double buffering at q4_transport.h 28–71
  and q4_hybrid.h 91–136. Protect the current host leases and GPU events
  and compare measured overlap, host dispatch and end-to-end throughput.

### P1 attention

* Profile src/kernels/q4_paged_attention.cu 20–38,64–140,175. Avoid checking
  an unchanged table independently for every head. Evaluate sparse gathers
  and work partitioning across selected positions with one denominator,
  unchanged BF16 probability rounding and deterministic physical order.
  Compare achieved occupancy and latency beyond 2051.
* Reduce repeated descriptor uploads at src/core/q4_cache.h 75–95.
  At kv_pages.h 283–305 stage only required history where proven safe,
  reuse resident pages and overlap bounded transfers with compute using
  explicit producer and completion events. Verify no premature reuse.

### P2 compression and architectural consolidation

* At src/core/kv_pages.h 154–160,315–333 and q4_cache.h 79–103 measure
  INT8 packing, reader latency and additive storage. Define an explicit
  lifetime policy that keeps original history available for continuation.
  Preserve 1040-byte records, independent scales and separate indexer state.
* Keep format capabilities behind narrow reader and publication contracts.
  Future TurboQuant and E8 proposals require independent evidence and
  ownership review. Neither was added to the Q4 path.
* Compare src/core/paging/paged_kv_cache.h 18–47 with kv_pages.h 132–160.
  Only adopt common page services after proving layout, lifetime, rollback
  and performance equivalence for each backend. Retire a manager only after
  its final caller migrates. Share allocation policy without combining
  attention mathematics.

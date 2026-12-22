# Wave 16 research handoff

**Keep max14 for ordinary decode.** On the RTX 5070 the same Wave 15 executable delivered 45.00 tok/s without forecasting, 53.22 with exact future IDs and 43.92 with real prefetch at 128 context. Future knowledge can hide real transfer cost. The deployable predictor made the workload slower. The open target is 50+ tok/s for one greedy session without an oracle. Investigate the complete time to the last required expert result, including host and GPU dependencies.

## 1. Start a clean session

Use PowerShell 7 at `D:\Projects\Blackwell`. Engine and Golden there are coordination checkouts on develop. Their linked Git repositories originate at `D:\Projects\BlackwellLLM` and `D:\Projects\BlackwellLLM-Golden`. Edit only assigned paired slot trees. Both copies of this file are at the root of their respective Wave 15 branches.

| Paired base | Engine | Golden |
|---|---|---|
| `experimental/wave14-async-routing` | `18dd60e359a182fa50bc5fe610512792abb5b764` | `dd6764a402524f06358a6454a1059267cf421fbb` |
| `experimental/wave15-expert-prefetch` research, before this documentation commit | `88824da5677970ab27a6bab3b0a93aed9aff3832` | `6d980e7584f47b14c43cfc2951a79c6a0c67ce60` |

The exact documentation commits are pinned by the paired session branch `experiment/wave15-handoff-s01-3a508b7f`. Read both hashes with the commands below. The stable copy and final commit manifest live in `Evidence/S01/3a508b7f92fe423f9bd3d625727b2bfc` as `WAVE16_HANDOFF.md` and `FINAL_PAIR.json`. The historical checkpoints under `Archives/Checkpoints` are `S02/08c66d4604b441c5b98297edd071e6a3/pair.json` for Wave 14 and `S01/5b739c6efbd8479aaaadaa3a52e69865/pair.json` for the Wave 15 research pair. Bundles are incremental and require their base objects. Preserve all branches, checkpoint refs and artifacts. No merges or pushes.

~~~powershell
Set-Location D:\Projects\Blackwell
$workspace = (Get-Location).Path
$base = 'experimental/wave15-expert-prefetch'
$final = 'experiment/wave15-handoff-s01-3a508b7f'
$manifest = Get-Content Evidence/S01/3a508b7f92fe423f9bd3d625727b2bfc/FINAL_PAIR.json -Raw | ConvertFrom-Json
foreach ($repo in 'Engine','Golden') {
    $sha = git -C $repo rev-parse $final
    "$repo $sha"
    if ($sha -ne $manifest.$repo -or (git -C $repo rev-parse $base) -ne $sha) { throw "Check pair drift in $repo" }
}
Get-Content Engine/AGENTS.md,Golden/AGENTS.md,Engine/CLAUDE.md
Get-Content Engine/docs/workspace/CODEX_SESSION_SLOTS.md,Engine/docs/workspace/GPU_LEASE_PROTOCOL.md
./Tools/bw.ps1 doctor
./Tools/bw.ps1 slots list
$owner = 'wave16-' + [guid]::NewGuid().ToString('N').Substring(0,8)
$t = ./Tools/bw.ps1 slots acquire -Task wave16-hybrid -Type experiment -Base $base -Owner $owner | ConvertFrom-Json
$id = $t.Id
if (!$id -or $t.Engine.Head -ne $manifest.Engine -or $t.Golden.Head -ne $manifest.Golden) { throw 'Inspect ticket before editing' }
$engine = "$workspace/Slots/$id/Engine"
$golden = "$workspace/Slots/$id/Golden"
$evidence = "$workspace/$($t.Evidence)"
$t | ConvertTo-Json -Depth 6
~~~

Keep the returned owner, slot, session and branch names. Leave paused S08 and other owners alone. Do not edit develop or `Tools/pair.json`. Use the generated branches unless directed otherwise. Follow workspace rules for any child worktrees. Only the parent schedules GPU work, one process at a time through the independent `Local\BWQ4PrecisionGPU` lease held through child exit. Honor pause markers. The provided launchers acquire the mutex internally. Avoid double acquisition. Keep raw inputs, credentials, binaries, model-derived weights and prompts outside Git. Keep one engine owner, with worker results marshaled back to it. Maintain explicit capability, memory and error checks. Research features are opt-in.

When done, review both diffs and statuses, commit only named paths in each repository, and save both HEADs with results in the assigned evidence directory. Run from the workspace root after leaving both trees. If interrupted, use `slots pause $id -Owner $owner -Handoff <absolute-path>` instead of releasing unfinished work.

~~~powershell
Set-Location $workspace
git -C $engine status --short --ignored
git -C $golden status --short --ignored
./Tools/bw.ps1 slots checkpoint $id -Owner $owner
./Tools/bw.ps1 slots release $id -Owner $owner -DryRun
# After reviewing the checkpoint, bundle verification and preview
./Tools/bw.ps1 slots release $id -Owner $owner
./Tools/bw.ps1 slots list
~~~

## 2. What executes on a decode step

**Model.** Qwen4-35B-A3B-NVFP4, BF16 path, hidden width 2,048, four hyper-connection streams (8,192 total), 248,320 logits. There are 40 decoder layers. Zero-based layers 3, 7, …, 39 use full attention with QSA. The other 30 use gated delta recurrence (GDN). Each MoE layer selects eight of 256 routed experts, each with a 512-wide intermediate, alongside the shared expert. This gives 320 selected records per forward. The short decode problem is dominated in part by moving weights. At long contexts track KV traffic separately.

1. Greedy selection feeds embedding and the hyper-connection read. The PLE history update occurs before layer 1. Attention or GDN produces a block. Residual join and the MLP hyper-connection read produce `mixed`, the 2,048-value input on the producer stream. This is the first point to timestamp for current-layer CPU routing. See `Engine/src/core/q4_forward.h`, `after_attention`, `Step::router` and the per-layer graph loop.
2. The real GPU gate projects 2,048 inputs to 256 logits. `src/kernels/moe_router.cu` ranks logits before exponentiation, breaks ties by lower ID, computes the stable softmax and renormalizes selected scores. Preserve finite checks, warp summation order, rank and BF16 score casts. Top-8 writes device outputs and the mapped host route. With lookup enabled, the device resolves the projected inverse map, hit mask, sorted slots and compact misses. The host may first read these results after the producer event completes.
3. Before waiting for visibility the owner has queued independent score cast, shared projection and provisional resident work. After the wait it validates the packet, finishes pending status, sorts by expert ID while preserving original rank for scores, protects hits and reserves slots for misses. Actual demand copies can overlap resident work. Host scheduling, GPU routing and CPU gate prediction are distinct operations.
4. The transfer FIFO waits for the destination's prior readers, then copies a whole record from the permanent bank. The missing phase waits for the producer inputs and the final incoming generation. Kernels bind scales, perform gate/up, SwiGLU, quantization and down projection into per-rank rows. Handle all-hit and all-miss masks. One ordered scatter accumulates by ascending expert ID with original score association. The producer waits for the expert compute stream. `portable::finish` combines routed and scaled shared output, then the hyper-connection residual joins, often inside the next graph. The final mixer and vocabulary head produce the next logits. Commit state only on success.
5. Wide prefill is a separate streamed, grouped path. It can transfer full layer banks and then reclaim them. Do not count prefill overfetch as waste in single-token demand traffic. Retain the wide-to-decode transition, KV and recurrent state, PLE history, cancellation, prefix replay and reset checks.

### Storage, residency and transfers

Read `src/core/q4_record.h`, `moe_storage.{h,cpp}`, `q4_offload.h`, `q4_prefetch.h` and `src/kernels/q4_bank.inl`. `Nvfp4Record` stores down/gate/up, 3 × 524,288 packed bytes, 3 × 65,536 scale bytes and six float scalars. Keep activation and weight globals distinct. Raw extent is 1,769,496 bytes, aligned stride 1,769,504. Handle the split-shard record at layer 33, ID 48.

The pinned source holds 10,240 immutable records (18,119,720,960 bytes). The fixed replica pool holds 1,213 slots (2,146,408,352 bytes), the last count under 2 GiB. Evicting a replica needs no victim download. Use the physical (layer, ID) key. The CPU owns the inverse directory, generation, replacement and publication. Project it before launching each layer. Reserve all current hits before victim choice. Touch in ascending ID order. A hit earns 1,280 touches of recency credit, equivalent to four forwards. Misses get none. Use raw recency for ties and clear on reset. Never overwrite an active reader or a reserved future generation.

With 16,544 positions Wave 14 reserved 9,295,861,396 device bytes including slack and 18,152,055,052 pinned host bytes. Keep live admission and 1,536 MiB reserve, 17,408 MiB pin budget and 2,048 RAM KV slots. The 1,024-slot default remains separate. A new input staging buffer, CPU team or graph workspace needs explicit accounting.

### Graph and synchronization contract

`q4_graphs.h` mask 31 combines HC regions (1), router/shared (2), expert graphs (4), attention (8) and mapped route output (16). Fusion 7095 = 183 + 256 + 512 + 2048 + 4096. The 183 base enables HC, GDN, shared, QSA projection, greedy and the short resident KV path. The four additions move shared work ahead of the host wait, enable GPU lookup, grant hit credit and join the last incoming event once. Bit 1024's device-maintained directory is off.

Use stable captured addresses, preallocated slots, mapped status and descriptors. Do not patch graph nodes per token. `ExclusiveExperts::read_route` records visibility on the producer, queues independent work, then synchronizes before host consumption or reuse. A record call is a submission. It cannot certify physical completion at the call's timestamp. The last-event proof assumes a single incoming FIFO. A second stream or CPU-return path needs its own readiness dependency. Keep the producer → compute, last-use → overwrite and terminal compute → producer edges, deferred sticky-error propagation and generation matching. Drain readers and transfers before rollback. See `q4_inference.cpp` and `q4_generation.h`.

## 3. Measured results and decisions

### Ordinary throughput, tokens per second

| Measurement | 128 | 4K | 8K | 16K |
|---|---:|---:|---:|---:|
| Wave 14 repeat14, 183 / 1,024 | 40.91 | 34.44 | 25.95 | 24.50 |
| Wave 14 hot14, 2999 / 1,213 | 44.85 | 37.06 | 27.17 | 25.66 |
| Wave 14 max14, 7095 / 1,213 | 45.10 | 36.96 | 27.34 | 25.63 |
| max14 expert hit rate | 71.96% | 68.26% | 65.98% | 68.65% |
| Wave 15 max14 control | 45.00 | 37.33 | 27.71 | 25.79 |
| Oracle +2, shared, budget 8 | 53.22 | 43.21 | 30.55 | 27.73 |
| GPU gate +2, cutoff, dry | 45.04 | 37.16 | 27.71 | 25.91 |
| GPU gate +2, cutoff, one transfer | 43.92 | 36.78 | 27.24 | 25.55 |
| Oracle saved ms/token vs Wave 15 control | 3.430 | 3.643 | 3.349 | 2.730 |
| Real saved ms/token | −0.541 | −0.400 | −0.623 | −0.356 |
| Real share of oracle rate gain | −13.09% | −9.30% | −16.43% | −12.16% |

Use within-binary comparisons. Wave 15 used 12 ordinary processes, four fixed contexts per process, 128 generated IDs each, three interleaved repetitions and checked exact outputs. Oracle won 12/12 pairs. Its 53.22 is the best matched oracle mean here, conditional on that schedule and workload. It is not a hardware upper bound. Real recovery uses (real − baseline)/(oracle − baseline) with unrounded mean rates. Three rounds and one corpus with shared prefixes cannot resolve small differences reliably.

### Instrumented selection-to-selection steps

Mean milliseconds per step from 12 interior steps per capture. DMA and overlap below refer to physical expert copies. The last column zeroes expert transfer service while retaining ordering and fitted delays.

| Arm | Wall | GPU idle | DMA | DMA ∩ kernels | Saved vs own control | Further zero-DMA sensitivity |
|---|---:|---:|---:|---:|---:|---:|
| Wave 14 max14 | 23.867 | 3.740 | 7.009 | 0.877 | — | 6.071 |
| Wave 15 baseline | 23.996 | 3.902 | 6.823 | 0.687 | 0 | 6.059 |
| Oracle +2 | 19.850 | 2.149 | 6.940 | 2.965 | 4.146 | 0.666 |
| Predictor alone | 23.672 | 3.549 | 6.873 | 0.760 | 0.324 | 6.070 |
| Real +2 | 23.486 | 3.023 | 7.392 | 0.836 | 0.510 | 5.351 |

Wave 14 reduced control idle from 5.930 to 3.740 ms. Still 1.482 ms of idle preceded missing scales after API return. Max14 winning DMA was 6.835 ms and physical DMA without a simultaneous kernel was 6.132 ms. These quantities describe different intervals. In Wave 15 winning DMA fell from 6.681 to 1.498 ms with the oracle. The 5.183 ms service change yielded 4.146 ms wall savings as other work became critical. Removing all baseline transfer duration leaves 17.937 ms (55.75 steps/s) in the fitted model only.

The real projection, CPU ranking, dispatch and readiness queries took 0.143, 0.044, 0.260 and 0.018 ms per profiled step. These can overlap. It achieved 10.13% timely coverage, 14.58% zero-demand layers vs 11.04% baseline, 10.67 early and 8.42 wasted transfers per step. Only 4.65% of speculative service overlapped kernels. Total H2D rose from 186.39 to 201.43 MB. Aggregate free H2D (16.081 ms) includes time before forecasts and gaps too short to use. The 0.510 ms trace improvement, just 0.187 ms over dry using unrounded times, did not translate to ordinary throughput. Judge success on plain timings.

### Oracle and real predictors

`src/core/q4_prefetch.h` implements `Forecast`. The recorder takes ranked IDs, a pre-demand bitmap and optionally the layer input. Live routing always executes. Oracle validates every current rank and layer, reads `cursor+h` only when `layer+h < 40` and presents the target IDs to normal admission. No wrapping to the next token. A mismatch fails replay. Reset sets a new conversation origin. Rollback rewinds to that origin before rebuilding the committed prefix. Recreate traces after changing prompts, reset boundaries, selection semantics or route arithmetic.

`ExpertCache::prefetch` runs after current demand submission and last-use events. Skip resident/in-flight keys, deduplicate targets, protect live readers and leased predictions, and respect the overwrite fence. Demand is first in the current burst. A later demand cannot preempt earlier issued speculation. Query readiness once at projection. A selected late upload can still feed the missing group through its event without a duplicate copy. Release unused leases with overwrite dependencies intact. Dry mode ranks and proposes without filling slots. The 32-slot partition comes out of the same pool.

Connected short screens below used logging and one run each. Counts span 128 tokens. Timely means a baseline miss ready at the projection check. Late reuse also eliminates new demand. The final column is from separate profiles.

| Oracle lead | tok/s | New demand | Timely | Layers with zero demand | Path saved ms |
|---|---:|---:|---:|---:|---:|
| 1 | 52.26 | 494 | 2.76% | 97.75% | 2.766 |
| 2 | 53.91 | 837 | 89.31% | 95.06% | 4.146 |
| 3 | 47.57 | 1,151 | 90.25% | 92.64% | 4.013 |
| 6 | 52.85 | 2,074 | 82.44% | 85.49% | 3.919 |

One-layer oracle had 10,684 late of 11,001 speculative copies. Two layers produced 10,268 early, 409 late, none wasted, 28 lost hits and one retained miss. Longer leads miss more prefix layers and permit intervening evictions. At +2 the calibrated real screen had 47.80% precision, 8.97% timely recall, 1,030 early, zero late, 1,125 wasted, 10,465 demand, eight lost hits, no retained misses and 22.33 GB expert traffic vs 20.33 GB control. Check copies = baseline misses + lost hits − retained misses + wasted. Screen and profile denominators differ.

Training used 18 documents (1,152 tokens), evaluation five (384). LongBench lcc, qasper, multifieldqa_en and trec rows 0–3 per task went to training with two extra prompts. Row 4 per task and the frozen code example were held out. These are short continuations with no LongBench quality score. At +2, budget one, offline precision/recall percentages were frequency 7.18/2.82, recency 4.42/1.74, transition 17.63/6.92, ridge 25.37/9.96, 32-unit ReLU MLP 24.00/9.43, linear plus frequency 21.23/8.34, future gate 34.48/13.54, calibrated gate 51.70/8.95. Ridge and MLP use the first 128 coordinates. Cutoff uses training utility 3 × useful − wasted with a minimum 16 samples. Model family choice used exploratory held-out scores. Offline masks assume instantaneous arrivals and no pollution. See `scores.csv` and `tables.md` for budgets 1–8 and horizons 1/2/3/6.

### Avoid repeating these experiments unchanged

| Earlier approach | Evidence and consequence |
|---|---|
| Wave 13 inline routed scales alone | 37.52 vs 37.99 tok/s short, 32.16 vs 32.52 at 4K. Leave bit 8 off. |
| Wave 14 device-maintained directory | Top-8 to physical DMA rose from 60.09 to 67.01 µs and profiled wall rose 0.626 ms at 1,024 slots. Keep host projection. |
| Sleeping dispatch helper | Across 431 burst widths first issue took 5.95 vs 0.02 µs inline. Completion took 244.16 vs 221.16 µs and 247.83 vs 223.85 at highest priority. This isolated test favors owner submission. |
| Replacement or wait alone | Offline at 1,213 slots LFU had 14,576 misses vs LRU 11,741 and hit bonus 11,487. Belady 7,211 assumes future reuse. At 1,152 slots bonus14 beat joint14 44.83 to 44.56 tok/s short. Retain the multiple-wait control. |
| Static speculative partition | No promotion. Oracle sent 69.44 vs 20.37 GB, 38,912 speculative copies and fell to 39.14 tok/s. Real partition lost 659 hits vs eight shared. Dynamic reservation or promotion remains open. |
| Ungated GPU future gate +2 | Budgets 1→8 increased timely coverage 13.41→41.66% but precision fell 31.66→13.88% and throughput 42.59→33.30. At eight, 33,510 wasted copies, 120 lost hits and 79.83 GB. Avoid optimizing recall alone. |

## 4. CPU execution and routing for the next investigation

**Existing CPU expert path.** Start in `Engine/src/core`. `q4_gemv.{h,cpp}` handles packed NVFP4 scalar, AVX2, AVX-512, ordered and native paths. Respect OS state, AVX-512F/DQ runtime admission, RN-even and disabled FTZ/DAZ. `q4_cpu.{h,cpp}` and `q4_cpu_detail.h` supply quantization, synchronous `expert`, diagnostic `combine` and persistent `cpu::Team`. Native restores local scales, applies the input/weight global product and returns BF16 in float. Keep down, gate and up offsets and rounding points. A team admits one outstanding batch of 1–8 leases. Borrowed input, outputs and timing must outlive the future. On error discard the batch and drain all lanes.

`q4_schedule.h` chooses GPU, first, fixed or dynamic. CPU masks index sorted IDs. `q4_hybrid.h` takes hot GPU owners first, leases eligible host records, downloads one 2,048-float input via `q4_transport.h`, submits disjoint down rows to teams and issues remaining GPU migrations. It waits for futures, uploads the CPU rows as a batch, checks status and maps offsets back to the ordered scatter. CPU workers execute arithmetic only. Keep CUDA ownership on the engine thread. The existing transport uses default-stream ordering for the return. Preserve input and output lifetimes through completion. The existing diagnostic late flags are sampled waits.

**Integration boundary.** `inference_config.cpp` and `q4_inference.cpp` restrict replicated wide, pinned, early-demand and grouped native execution. Existing hybrid uses exclusive placement and serial prefill. Setting a nonempty `BW15_MODE` requires fixed pinned max14 GPU scheduling, reclaimed banks and masks 31/7095. Clearing it restores normal configuration. Combining hybrid with the pinned replica bank needs an explicit supported transition and host read leases, admission, status, return-stream and graph ownership rules. Flipping the scheduling flag on max14 is invalid. The forecast mode named `hybrid` denotes a statistical predictor only.

**CPU routing capability.** `q4_prefetch.h` modes `router` and `router_gate` accumulate BF16 gate weights over the full earlier hidden vector on CPU. `scripts/q4_wave15_collect.py` extracts the 40 × 256 × 2048 weights. `q4_wave15_learn.py` provides offline comparisons. The live `gpu_gate` projects future weights on the producer into a permanent 1,024-byte mapped tail under the same visibility event. The host ranks candidates and may abstain. Same-layer offline CPU agreement was only 97.69% of Top-8 entries. The authoritative route remains GPU. `tests/validation/test_moe_router.cpp` has a separate FP32 stable-sort and normalization oracle. It is a useful semantic check, insufficient proof of exact native BF16 routing. Compare logits, ordered IDs, ties, finite failures and score bits on identical inputs before letting host results drive selection.

**Prior cost and parity.** Wave 9 four one-thread teams achieved 18.76 GB/s in worker windows. CPU service was about 324 µs per expert, old GPU service 23.55 µs. Serial CPU-first reached 18.87 tok/s on one short code control. In a separate diagnostic replicated GPU led CPU-first by 145 µs on all hits and only 6.7 µs at one miss. Two misses favored CPU-first by 126 µs. Those schedules predate grouped graphs, direct permanent uploads and the new hit rates. Re-estimate with modern timing and contention.

Read Engine `docs/hybrid_architecture.md`, `hybrid_scheduling.md`, `hybrid_verification.md`, `docs/qwen4/wave9.md` and `wave10.md`. See `tests/validation/test_moe_{ffn,storage,router}.cpp` and `test_q4_{bank,pinned,wide}.cpp`. Golden `HYBRID.md`, `HYBRID_BASELINE.md`, `HYBRID_REFERENCE.md`, `BF16_RESULTS.md` and `scripts/q4_hybrid_reference.{cpp,py}` document independent checks. Substitute the current slot core path for old checkout paths. Ordered replay passed 196 projections per stage and 784 byte-exact quantizer checks. Historical BF16 GPU vs hybrid passed 24,380/24,380 comparisons on 115 positions, 436/436 visible IDs and 21 identical teacher logit rows. External native comparison still had 0/21 ordered Top-8 and KL 0.0850481. Keep internal equivalence and external quality gates separate. Revalidate any new arithmetic.

## 5. Reproduce from saved data first

All commands here run from the paired Golden checkout after section 1. Use Python 3.11 with assertions enabled, NumPy 2.4.4 for exact refit, psutil, tiktoken, and Node 22+. These checks are CPU-only. Keep `wave10/routes.bin.gz` and `wave14/runs.json` as siblings for frozen comparisons.

~~~powershell
Set-Location $golden
$env:PYTHONUTF8='1'
$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$true
$out = 'evidence/wave15'
python -B scripts/q4_wave14_verify.py evidence/wave14
python -B scripts/test_q4_wave14_view.py
node scripts/test_q4_wave14_view.cjs evidence/wave14/timeline.html
node scripts/test_q4_wave14_view.cjs evidence/wave14/policy/timeline.html
python -B scripts/test_q4_wave15_learn.py --evidence $out
python -B scripts/q4_wave15_verify.py $out
python -B scripts/test_q4_wave15_view.py $out
node scripts/test_q4_wave14_view.cjs "$out/timeline.html"
node scripts/test_q4_wave13_gantt.cjs evidence/wave13/gantt.html
~~~

### Routing trace and CPU refit

`traces/trajectory.gz` contains 4 × 128 × 40 rows of 40 unsigned bytes, in context order 128, 4096, 8192, 16384, then forward and physical layer. The first eight bytes preserve route rank. The next 32 are the pre-demand resident bitmap, low bit first. `master.bin` appends 2,048 FP32 inputs to each row (8,232 bytes per row). `trace` mode omits inputs. `prepare` extracts `oracle.bin` (163,840 bytes) and `eval-code.bin`. Per-arm compressed screen files hold 5,120 triples of projected-hit, early and late masks in sorted-ID order followed by 5,120 × 8 signed little-endian 16-bit source proposals with −1 padding. Keep sorted masks distinct from ranked route IDs.

Rebuild the exact oracle IDs from committed data alone. The following writes only a new file in the assigned evidence directory. Replaying a different context in isolation requires slicing the matching 5,120 rows first. Never reuse the first prompt's prefix for a different prompt.

~~~powershell
python -B -c "import gzip,pathlib,sys,numpy as np; a=np.frombuffer(gzip.decompress(pathlib.Path(sys.argv[1]).read_bytes()),'u1').reshape(4,5120,40); a[:,:,:8].tofile(sys.argv[2])" "$out/traces/trajectory.gz" "$evidence/oracle.bin"
if ((Get-FileHash "$evidence/oracle.bin").Hash -ne '765974a39366a2f68cf6f3a99d86b2b2388851832f03e50bf0f0b8c56062a589') { throw 'Oracle mismatch' }
$archive = "$workspace/Evidence/S01/8b04a7e56a4c49dc93a0e718e2cefcea/data"
$train = (Get-ChildItem "$archive/data/train-*.bin").FullName
$eval = (Get-ChildItem "$archive/data/eval-*.bin").FullName
python -B scripts/q4_wave15_learn.py "$evidence/refit" --router "$archive/data/router.bin" --train @train --eval @eval "$archive/eval-code.bin"
foreach ($file in Get-ChildItem "$evidence/refit" -File) {
    if ((Get-FileHash $file.FullName).Hash -ne (Get-FileHash "$archive/trained/$($file.Name)").Hash) { throw $file.Name }
}
~~~

### Rebuild profiles and tables offline

Use a fresh destination. Profile extraction opens SQLite read-only. If only portable traces are available, copy `evidence/wave15/path-*.jsonl.gz` into the destination and run the view generator and Node check. The export portion additionally requires the full private run tree.

~~~powershell
$z = "$evidence/audit/wave15"
$arms = 'baseline','oracle2','real2','dry','oracle1','real1','oracle3','oracle6'
foreach ($arm in $arms) {
    $h = if ($arm -match '(\d)$') { $Matches[1] } else { 2 }
    python -B scripts/q4_wave15_profile.py "$archive/ns-$arm/turn.sqlite" $z $arm --horizon $h --log "$archive/$arm.csv"
}
python -B scripts/q4_wave15_view.py $z @arms
node scripts/test_q4_wave14_view.cjs "$z/timeline.html"
New-Item -ItemType Directory -Force "$evidence/audit/wave14","$evidence/audit/wave10" | Out-Null
Copy-Item evidence/wave14/runs.json "$evidence/audit/wave14"
Copy-Item evidence/wave10/routes.bin.gz "$evidence/audit/wave10"
Copy-Item "$archive/data/documents.json","$archive/trained/scores.csv","$archive/trained/study.json" $z
python -B scripts/q4_wave15_verify.py $z --export $archive
python -B scripts/q4_wave15_report.py $z
~~~

**Closeout verification.** The offline checks verified 72 Wave 14 runs, 24 Wave 15 screens, 12 processes / 48 plain turns, eight profiles / 96 steps, 287 Wave 15 viewer comparisons, 287 and 246 Wave 14 views, and 984 Wave 13 views. Re-extraction rebuilt 3,840 per-layer observations. All 44 regenerated Wave 15 files matched Golden by decoded gzip content, parsed JSON or line-normalized text. All 19 refit files matched saved SHA-256 values. The recorded 20,480 master rows matched the committed ID/bitmap rows and private oracle bytes. Historical validation recorded 142 tests with zero failures, cancellation at position 144, retry, continuation and reset, zero steady graph updates, and 12,288-token wide prefill at width 1,024 returning 3793, 13 and EOS. No GPU tests or benchmarks were rerun during handoff.

## 6. Build and connected reproduction for a future authorized session

The commands below are a recipe for a later hardware run. Do not write to archived runs or reuse historical build directories. Check free space on D and E first. Large historical folders are junctions. Keep builds under the assigned `Builds/Snn` and logs and private inputs under the session evidence path. Build from the new assigned pair for a fresh comparison. Header or CUDA changes require a fresh directory. Record both HEADs, compiler/toolkit versions and executable hashes before launching. Use x64 Visual Studio 2022, CUDA 13.2, SM 120 and Release. Only the research build enables profiling.

~~~powershell
Set-Location $golden
$rev = git -C $engine rev-parse --short=12 HEAD
$build = "$workspace/Builds/$id/$rev-$($t.Session.Substring(0,8))"
foreach ($researchFlag in 'OFF','ON') {
    $dir = "$build/$researchFlag"
    cmake -S $engine -B $dir -G 'Visual Studio 17 2022' -A x64 `
        -DCMAKE_CUDA_ARCHITECTURES=120-real "-DBLACKWELL_GOLDEN_DIR=$golden" `
        -DBLACKWELL_Q4_DRAFTS=ON "-DBLACKWELL_QSA_RESEARCH=$researchFlag" `
        -DUSE_SILERO_VAD=OFF -DUSE_WHISPER_CPP=OFF -DBUILD_CLOUD_CLIENT=OFF `
        -DBUILD_AGENT_PLAYGROUND=OFF -DBUILD_POC_OVERLAY=OFF
    cmake --build $dir --config Release --target blackwell_llm
}
cmake --build "$build/OFF" --config Release --target validation_tests
$plain = "$build/OFF/src/apps/Release/blackwell_llm.exe"
$tests = "$build/OFF/tests/Release/validation_tests.exe"
$research = "$build/ON/src/apps/Release/blackwell_llm.exe"
$recovery = $research
$model = 'F:/AI/models/Qwen4-35B-A3B-NVFP4'
$nsys = 'C:/Program Files/NVIDIA Corporation/Nsight Systems 2026.2.1/target-windows-x64/nsys.exe'
Get-FileHash $plain,$research,$tests
$root = "$evidence/private"
$out = "$evidence/portable/wave15"
New-Item -ItemType Directory $root,$out,"$evidence/portable/wave10","$evidence/portable/wave14" | Out-Null
Copy-Item evidence/wave10/routes.bin.gz "$evidence/portable/wave10"
Copy-Item evidence/wave14/runs.json "$evidence/portable/wave14"
~~~

**Historical executable identity.** Under `Builds/S01/w15-8b04` the following SHA-256 values distinguish the measured executables. The research executable under ON was rebuilt for recovery. Use the preserved profiling copy when checking historical profile provenance.

| Binary relative to that directory | Source / purpose | SHA-256 |
|---|---|---|
| `OFF/src/apps/Release/blackwell_llm.exe` | `4e35c26e9684dd416a80af375347f2ea71c9bd22` plain | `6e8235962b85f1cd79035e8090a0b13c389aa932253f1887daf4a15c1f65d9fb` |
| `profile-4e35c26/blackwell_llm.exe` | same revision, eight node captures | `a252c4899c4437ffc525201a5f29cd4d17ebaf3d2ffc33224e3aeaa202c9847b` |
| `ON/src/apps/Release/blackwell_llm.exe` | `38df942c6ec69e780a0bb776f7fb45bf8ac8fa5e` rollback and guard | `a7c0593cda135c1070ab7b35e0d54644dd9871450590fac13221117bb78dc312` |
| `recorder/blackwell_llm.exe` | initial recorder before dispatch integration | `c7a79990fa6b8e6a0d71d66f0ec78cf8d459968f9f26b067817cb99a85f31a24` |

The early oracle/partition screens used `94bb535047c9423819fce0a719f067eaffcd3145`. The tested research baseline predates the final recovery guard. Rebuilding the final source reproduces the protocol with the fix, without promising identical binary hashes or rates. Do not mix builds within a timing comparison.

### Exact execution plan and hardware sequence

For ordinary decode the launcher supplies these CLI arguments and private redirected stdin. Use `q4_wave10.py` and `q4_wave15.py` for lease handling, exact prompts, telemetry and ordered comparisons. Continue in the same clean PowerShell session with no inherited `BW15_*` variables.

~~~text
--model F:\AI\models\Qwen4-35B-A3B-NVFP4 --execution gpu --ctx 16544 --max-new-tokens 128 --prefill-width 1024 --prefill-mode wide --slots 1213 --trace-tokens --attention-backend reference --expert-transfer late --residency fixed --kv ram --kv-slots 2048 --kv-transfer async --expert-storage pinned --pinned-mib 17408 --early-demand --reclaim-banks --group-decode --protection 0 --query-demand --mapped-status --async-route --defer-status --skip-merge-clear --split-decode --native-graphs 31 --fusion 7095
~~~

First record the prompts, then prepare the replay IDs. Arm syntax is `mode-horizon-budget-dry-reservedSlots`. `configure` sets `BW15_MODE/H/B/DRY/PART/IDS/WEIGHTS/ROUTER` and diagnostic `BW15_LOG` as appropriate. Unset the variables for the plain control. `q4_wave15.py` reuses the recorded command and stdin, checks exact IDs, EOS, length and position, and rotates the plain arm order. The screen only uses the short first prompt. `q4_wave15_profiles.py` invokes `q4_wave9.py --delivery max14 --tokens 14 --scoped --nsys` with node tracing and analyzes the 12 interior steps. Keep validation, telemetry and profiling separate from ordinary timing.

~~~powershell
if (Get-ChildItem Env:BW15_*) { throw 'Start with a clean environment' }
$env:BW15_MODE='record'
$env:BW15_OUT="$root/master.bin"
try {
    python -B scripts/q4_wave10.py $engine $plain $model "$root/record" --test plain --arms max14 --rounds 1
} finally {
    Remove-Item Env:BW15_MODE,Env:BW15_OUT
}
python -B scripts/q4_wave15.py $plain $root prepare
python -B scripts/q4_wave15.py $plain $root screen oracle-1-8-0-0 oracle-2-8-0-0 oracle-3-8-0-0 oracle-6-8-0-0 oracle-2-8-0-32
~~~

For exact reuse on this machine, use the captured training inputs below. For independent recollection instead, set `$longbench` to the directory containing `lcc.jsonl`, `qasper.jsonl`, `multifieldqa_en.jsonl` and `trec.jsonl` and substitute `python -B scripts/q4_wave15_collect.py $engine $plain $model $longbench "$root/data"` for the first two lines of the next block. The historical raw JSONL directory was not confirmed at closeout. The private document manifest, hidden traces and router bank suffice to refit without those files. Check document digests before comparison.

~~~powershell
New-Item -ItemType Directory "$root/data" | Out-Null
Copy-Item "$archive/data/train-*.bin","$archive/data/eval-*.bin","$archive/data/router.bin","$archive/data/documents.json" "$root/data"
$train = (Get-ChildItem "$root/data/train-*.bin").FullName
$eval = (Get-ChildItem "$root/data/eval-*.bin").FullName
python -B scripts/q4_wave15_learn.py "$root/trained" --router "$root/data/router.bin" --train @train --eval @eval "$root/eval-code.bin"
python -B scripts/q4_wave15_profiles.py $engine $research $model $root $nsys $out
python -B scripts/q4_wave15.py $plain $root plain baseline oracle-2-8-0-0 gpu_gate-2-1-1-0 gpu_gate-2-1-0-0 --rounds 1 2 3
python -B scripts/q4_wave15_gates.py $engine $plain $tests $model $root
python -B scripts/q4_wave15_rollback.py $recovery $root
python -B scripts/q4_wave15_wide.py $plain $root
$budgets = 1..8 | ForEach-Object { "gpu_router-2-$_-0-0" }
python -B scripts/q4_wave15.py $plain $root screen gpu_gate-2-1-0-0 gpu_gate-1-1-0-0 gpu_gate-2-1-0-32 gpu_gate-2-1-1-0 baseline linear-2-1-0-0 mlp-2-1-0-0 transition-2-1-0-0 frequency-2-1-0-0 recency-2-1-0-0 hybrid-2-1-0-0 @budgets
Copy-Item "$root/data/documents.json","$root/trained/scores.csv","$root/trained/study.json" $out
python -B scripts/q4_wave15_verify.py $out --export $root
python -B scripts/q4_wave15_report.py $out
~~~

The historical verifier expects a fixed arm set, fixed hashes for outputs and reference summaries. Keep it intact. For a new hybrid comparison use a separate harness extension that checks its actual plans and workload. The historical gate launcher runs `validation_tests --gtest_filter=Q4*:*Moe*:*MoE*`, lifecycle and wide checks. The retry and wide launchers first generate dedicated ID sequences (`clean.ids` and `wide.ids`). Reusing the four-context oracle for these would misalign the route cursor.

## 7. Evidence map and visualization standard

All paths below are relative to `D:\Projects\Blackwell` unless fully qualified. For versioned paths, open the paired slot or use `git -C Golden show experimental/wave15-expert-prefetch:evidence/wave15/README.md` and the equivalent Engine command. Develop can lack these files.

| Location | Contents |
|---|---|
| Engine `docs/qwen4/wave9.md` through `wave15.md` | Profiling history, negative results, kernel and graph mask changes, operating decisions |
| Golden `evidence/wave10/routes.bin.gz`, `evidence/wave13/gantt.html` and `GANTT.md` | Frozen short route identity, visual reference and navigation |
| Golden `evidence/wave14` | `README.md`, `summary.json`, `rank.json`, `runs.json`, `cache/README.md`, policy and layer CSVs, `timeline.html` and `policy/timeline.html` |
| Golden `evidence/wave15` | `README.md` protocol, `tables.md` all budgets, `summary.json` and `runs.json` plain/validation, `documents.json`, `study.json`, `scores.csv`, `screen.json`, `connected.csv`, `traces/*.gz`, eight `path-*.jsonl.gz`, `delivery.json`, `delivery.csv`, `timeline.html` |
| `Evidence/S02/9525021384ae404797ac2985fc9cb020` | Wave 14 report, handoff and `wave14` copy. Private `runs` junction with `p0`, `base`, `trace-*` and `release`. Binaries in `Builds/S02/w14-95250213/{candidate,policy}/{rOFF,rON}` |
| `Evidence/S01/8b04a7e56a4c49dc93a0e718e2cefcea` | Wave 15 report, handoff and `wave15` copy. Private `data` junction holds `record`, `master.bin`, `oracle.bin`, `data` inputs, `trained`, `ns-*/turn.{nsys-rep,sqlite}`, per-arm CSVs, `plain-*`, `screen-*`, `validation.json`, lifecycle, rollback and wide logs |
| `E:/Blackwell/Archives/Wave15/8b04` and `E:/Blackwell/Archives/Wave14/95250213` | Preserved isolated worker worktrees. Use the paired integrated branches for reproduction |
| `Evidence/S01/3a508b7f92fe423f9bd3d625727b2bfc` | Final handoff, final pair manifest, offline check logs, local refit and audited rebuild. Private refit assets stay local |

Golden `scripts` contains the harnesses. `q4_wave6.py` uses the frozen Engine archive at `592c80b20ae31ea5a17fcc52e164ef78511851de` for prompt generation, so retain full Engine history. `q4_wave9.py` handles profiling, `q4_wave10.py` launches matched plans, `q4_wave14_cache.py` and `q4_wave14_verify.py` check policies and ranks. For reconstruction read `q4_cpm.py`, `q4_wave3_timeline.py`, `q4_wave9_path.py`, `q4_wave11_idle.py` and `q4_wave15_profile.py` together. `q4_wave15_screen.py` audits per-route transfers. `q4_wave15_{verify,report,view}.py` and `q4_wave15_view.html` rebuild the historical reports. Preserve `q4_wave13_gantt.{py,html}`, `test_q4_wave13_gantt.cjs` and both historical paired viewers.

**Future charts must use `$blackwell-gantt`** at `C:\Users\Vladislav\.codex\skills\blackwell-gantt\SKILL.md` and the [Wave 13 gold page](D:/Projects/Blackwell/Evidence/S01/3a7a9ae51213446697e437e6a4ba6e64/wave13/gantt.html). Read the skill's `references/trace.md`. Restore the exact reference with the following command.

~~~powershell
$skill = "$HOME/.codex/skills/blackwell-gantt"
python -B -X utf8 "$skill/scripts/render.py" --out "$evidence/wave13-reference.html" --check
~~~

Wave 14 and Wave 15 timelines remain historical evidence. For new results start from the original Wave 13 template. Retain the layout, palette, step and layer navigation, median selection, hover, pan, zoom, range selection, inspector, pin/jump, dependency links, graph markers, isolated critical path, cards and comparison tables. Extend a working copy of the collector, schema, renderer and tests together. The paired Wave 15 path files cannot be fed directly to the stock renderer. Replace the equal-demand assumption with verified route identity and per-arm traffic when placement changes. Add CPU input readiness, team queues and work, partial-row return, demand/speculative copies, predictions, residency, useful/late/wasted outcomes and real joins. Keep a single offline HTML, validate full and per-layer views and inspect the changed drawing in a desktop browser.

## 8. Profiling limits and Wave 16 questions

The Max-Plus recurrence is finish = max(parent finishes) + service. Replay host ordering, stream FIFO, physical node ownership, event generations, transfer serialization and joins. Fit residual release delay to reproduce measured starts. Backtrack one winning path that sums to wall time. Reverse-propagate total float to the sink. Tied paths may have zero slack. Recompute the DAG after edits. Savings from overlapping counterfactuals cannot be added.

Use CUPTI kernel/copy intersections for physical overlap and the complement of the union of kernels, transfers and clears for device inactivity. Avoid counting semantic lanes twice. A fitted gap can overlap a busy stream. A CPU synchronization includes wake-up and queue effects. Charge only the post-join tail on the winning chain. Idle before an operation does not establish cause. Gaps in observed process H2D omit other clients and mapped stores. One Nsight capture per arm perturbs timing. Avoid comparing captures as plain benchmark replicates. The desktop GPU, small sample and shared-prefix corpus limit generalization.

Suggested investigation order for a fresh authorized session follows.

1. Reconstruct the baseline from archived data. Stratify exposed delay by layer, miss count, queue depth, position and KV pressure. Estimate the latest time a CPU down row could arrive without delaying ordered scatter. Use the original oracle as a reference for transfer hiding. It provides no free CPU result.
2. On captured inputs compare a same-layer CPU gate with native logits, exact ranked IDs and normalized score bits. Measure input visibility, D2H, CPU calculation, decision publication and lost graph overlap separately. If parity fails, keep host results advisory and measure verification cost.
3. Investigate selectively executing cold experts from pinned host storage while the GPU handles hot and shared work. Model the slower of the CPU-return and GPU-ready branches plus the actual join. Include host memory contention with DMA, team wake-up, quantization, transfer of partial rows and any new launch or graph costs. Compare against identical memory limits and existing GPU-only and legacy hybrid controls. Do not reuse the Wave 9 crossover as a policy threshold.
4. Instrument activation availability, CUDA submission and completion, host queue entry/start/end, worker lease release, result upload, readiness and ordered merge on a common timebase. Preserve graph immutability and recovery. Verify all-hit, all-miss, mixed, ties, stale generation, injected error, cancellation, retry, continuation, reset and wide prefill.
5. Freeze one ordinary binary and compare exact greedy ID hashes, EOS, positions, state and numerical gates before throughput. Interleave at least three repeats at 128/4K/8K/16K, retain slow runs, distinguish predictor/dispatch controls from execution and widen the evaluation corpus before claiming generality. Report speed, CPU cost, physical traffic, readiness, idle, path savings and uncertainty together.

# Wave 14 handoff · single-session Qwen4 decode

Start from `experimental/wave13-kernel-fusion` in both repositories. Use the existing Wave 13 build as the control for future work. The Gantt closeout changed documentation and evidence tooling only. It used the saved captures without launching the model, a benchmark or a profiler.

## Revisions

| Purpose | Engine | Golden |
|---|---|---|
| Preserved Wave 12 | `e4105d41ad2ed7beb1850f3e9f987637f7931f77` | `93e25a27e04b88dc256164ed63592dfb77032afd` |
| Verified Wave 13 pair before Gantt | `90c01b52a324095276b73e9c9ee59d13ab1a8c1e` | `05429e6285ae6deafe1231f26e560b4c174ad709` |
| Integrated build and final Gantt evidence | `a69ae61349837d5b799d1a9953c7e7f5fd909122` | `0d7f3d8a06f7677fc67776563dad3716139e8468` |

The closeout Engine commit contains this handoff. Its full ID and the final Golden ID are recorded together in the paired checkpoint and local handoff under `Evidence/S01/3a7a9ae51213446697e437e6a4ba6e64` relative to the workspace root. Runtime sources are unchanged from the integrated build. Engine trial `3740e85c48050e49dbbeeb7b6c204760f6ce18f7` contains the separate fused-head and device-token experiments. Keep the integrated checked greedy reduction as the sampling control.

## Configuration and verified results

Select `--native-graphs 31 --fusion 183` with the mapped Wave 11 options below. Greedy readback is eight bytes. Resident and missing work remain split with asynchronous uploads. The comparison arm fast12 uses the identical configuration with fusion omitted. All measurements used one RTX 5070, Qwen4-35B-A3B-NVFP4, BF16 arithmetic and Release sm_120. Use CUDA 13.2, MSVC 14.43, Q4 drafts enabled, Silero off and QSA research off for ordinary runs. The research binary was used solely for tracing.

| Plain mean tok/s | 128 | 4K | 8K | 16K | Wide prefill at 12,288 |
|---|---:|---:|---:|---:|---:|
| fast12 | 37.99 | 32.52 | 25.00 | 23.74 | 581.91 |
| f183 | 41.63 | 34.85 | 26.59 | 25.02 | 582.60 |

Three interleaved rounds per arm, 128 generated IDs per context, all exact. Main and sampling campaigns together matched 29,184 plain IDs. Main wide gates matched the frozen output and EOS at 12,291. Preserve continuation, cancellation, rollback, retry, reset, invalid-score handling, seeded sampling, the 2,048 KV boundary, overflow and zero graph updates. The 45–50 short-context goal remains open.

The plain executable SHA-256 was `d4d96c8f6d7295d7127b443133357d3dae827cdbe8a330f6990586c0517a9e7e`. The two Gantt captures share research executable SHA-256 `775845783a707811322b0cd063dd87aeb90b9f0a023b2073113882fb0878bca4`. Use a common binary for each new paired comparison. Keep absolute measurements from different binaries separate.

## Where to look next

The 12 interior windows averaged 25.710 ms profiled wall and 5.497 ms GPU idle for f183 against 28.273 and 6.538 ms for fast12. The profiled wall includes tracing overhead. There were 1,398.42 physical kernels, 274.17 host kernel or graph submissions and 186.58 graph replays per step. Host blocking overlaps GPU service.

1. **Expert upload readiness.** The next activity after 1.980 ms of measured idle per step was an expert H2D. Of this, 1.161 ms occurred after the submitting API returned. Compare issue time, event readiness, transfer start and reader start per generation. Preserve the 0.879 ms mean intersection of expert DMA and resident compute. Step 6, layer 2 shows 46.113 µs of upload and kernel overlap.
2. **Score cast.** Measured idle preceding score casts was 1.616 ms, including 1.532 ms after API return. Summed fitted release intervals before the casts were 9.103 ms. Much of that overlaps other activity. Inspect step 6, layer 6 and the cross-stream waits before changing queue order. The earlier shared-tail scheduling experiment shifted expert transfers onto the winning chain. Inline routed scale conversion also regressed.
3. **Routing visibility.** GPU top-k completion to the mapped event-sync return totaled 0.302 ms per step, compared with 0.257 ms for fast12. A complete blocking API duration also contains earlier model work. Keep route ordering, mapped status publication and the 40 visibility fences in the dependency analysis.
4. **Sampling.** Standalone GPU greedy removed the full FP32 readback. The trial fused head saved 28.8 µs per token at 128 and lost time on average at the longer contexts. Direct device-token embedding and the combined path showed inconsistent gains. Keep these trial-only until a matched end-to-end benefit is reproducible.

These intervals are observations or fitted residuals. They cannot be added as potential savings. Rebuild the Max-Plus path after any material change and evaluate physical overlap as well as total time.

## Evidence and offline commands

* Engine `docs/qwen4/wave13.md` is the [full report](wave13.md).
* Golden `evidence/wave13/gantt.html` embeds all 24 steps. `GANTT.md` describes the controls, schema and read-only re-extraction. `gantt.json.gz` is the portable data. The generator and template are `scripts/q4_wave13_gantt.py` and `scripts/q4_wave13_gantt.html`.
* Golden `evidence/wave13/summary.json`, `path-{f183,fast12}.jsonl.gz`, `profile-*.json`, `layers-*.csv`, `idle-*.json` and `counters.csv` hold the measurements. The multi-arm viewer is `timeline.html`. The sampling appendix and handoff timeline are under `sampling/`.
* Private workspace captures are under `Evidence/S01/w13-23587282/v2/release/trace-{f183,fast12}/turn.sqlite`. Earlier handoff and sampling bundle are in `Evidence/S01/23587282650542cfb2be82b260dd3c69`. Wave 13 pre-Gantt paired checkpoint is `Archives/Checkpoints/S01/f67102702b544766bec6bff48d8bb79c/pair.json`.

Run from the paired Golden checkout for offline verification.

~~~powershell
$w = 'evidence/wave13'
python -B scripts/q4_wave13_gantt.py "$w/gantt.json.gz" --verify --out "$env:TEMP/decode-gantt.html"
node scripts/test_q4_wave13_gantt.cjs "$env:TEMP/decode-gantt.html"
python -B scripts/q4_wave13_verify.py $w
python -B scripts/q4_wave13_sampler_audit.py "$w/sampling"
~~~

## Future benchmark commands

These are instructions for a later authorized run. Use a fresh paired slot and fresh evidence directories. Set `$engine` to that Engine checkout, `$exe` to its ordinary Release CLI, `$model` to the local read-only model directory and `$runs` to a new private run directory. Run from Golden. The runner owns the GPU mutex for each child and serializes through its queue. Use one owner. Avoid nesting leases.

~~~powershell
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
python -B scripts/q4_wave10.py $engine $exe $model $runs --test plain --arms fast12 f183 --rounds 1 2 3
python -B scripts/q4_wave10.py $engine $exe $model $runs --test prefill --arms fast12 f183 --rounds 1 2 3
python -B scripts/q4_wave10_lifecycle.py $engine $exe $model $runs "$runs/lifecycle.json" --arms fast12 f183
python -B scripts/q4_wave13_boundary.py $engine $exe $model $runs "$runs/boundary.json" f183
~~~

For Wave 14 add each candidate alongside f183 after registering the new arm in the runner. The exact original 14-arm order, test filters and trace commands are recorded in Golden `evidence/wave13/README.md`. The runner builds the frozen prompts and resets between contexts. Its f183 plain settings expand to the following argument list plus the model path.

~~~text
--execution gpu --ctx 16544 --max-new-tokens 128 --prefill-width 1024 --prefill-mode wide
--slots 1024 --trace-tokens --attention-backend reference --expert-transfer late
--residency fixed --kv ram --kv-slots 2048 --kv-transfer async
--expert-storage pinned --pinned-mib 17408 --early-demand --reclaim-banks
--group-decode --protection 0 --query-demand --mapped-status --async-route
--defer-status --skip-merge-clear --split-decode --native-graphs 31 --fusion 183
~~~

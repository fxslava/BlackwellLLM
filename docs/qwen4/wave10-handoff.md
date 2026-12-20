# Wave 10 continuation

**Frozen by request.** No run is scheduled. These commands are for a later authorized session. The [technical report](wave10.md) and Golden evidence/wave10/tables.md distinguish measurements from projections. The local branch in both repositories is `experimental/wave10-expert-delivery`. The workspace manager retains its own slot-generated branch names during release.

## Validation starting point

Use GPU scheduling, wide 1,024 prefill, late replicated transfers, 1,024 fixed slots, native BF16, reference attention, RAM KV with 2,048 asynchronous slots, the admitted full pinned bank, early demand, reclaim, grouped execution and LRU. The **lru** arm is the best configuration with three completed diagnostic repetitions. **query** adds one nonblocking stream query when a layer has misses. It is still preliminary. The final CLI suffix for the reference is below. Use the leased driver for measurements.

~~~text
--execution gpu --ctx 16544 --max-new-tokens 128 --prefill-width 1024 --prefill-mode wide --slots 1024 --attention-backend reference --expert-transfer late --residency fixed --kv ram --kv-slots 2048 --kv-transfer async --expert-storage pinned --pinned-mib 17408 --early-demand --reclaim-banks --group-decode --protection 0
~~~

Pin admission is explicit. On a constrained host stop if the direct request cannot be met. A staged comparison is a separate arm. The 768-slot grouped arm uses the original protection depth. Keep the 1,536 MiB board reserve and physical host headroom. The fixed pool and replacement comparison applies to this corpus. No model or arithmetic changes are required.

## Outstanding cells at freeze

| Test family | Complete | Missing |
|---|---|---|
| Grid, four lengths × 128 generated IDs | p2, p3, group, group1024, lru each 3/3 | base, p0, p1, large, query each round 3 |
| Same-executable grid control | LRU off for rounds 1 and 2, paired with query on | control-3-lru and the matching grid-3-query above |
| 12,288-position check | base, group, group1024, lru each 3/3 | prefill-3-query |
| Plain with final token dump | 0/15 processes | base, group, group1024, lru, query each rounds 1–3 |
| Lifecycle, bounded profiling and replay | Completed for the freeze | No capture needed to read the existing evidence |

The queue had one timeout before acquiring the GPU. Its runner restarted with only pending cells. The stop request cancelled queued work, and the active LRU prefill finished. No partial turn enters the result. The ordinary grid has 25 of 30 processes, the control 2 of 3, prefill 14 of 15. The remaining matrix is 22 processes. Hold the GPU lease through each child exit. Keep paused or external sessions untouched.

## Commands for the original host

Use PowerShell 7 from the workspace. Acquire one fresh paired slot based on the frozen branches. Verify the base hashes against the archived handoff. The exact local binaries below preserve the original comparison builds. If these or their matching DLLs no longer exist, use the Golden runbook to build fresh and repeat each affected pair on one binary. Do not mix changed binaries silently. Keep the previous evidence read-only. Check free disk before acquiring a slot.

~~~powershell
Set-Location D:/Projects/Blackwell
./Tools/bw.ps1 doctor
./Tools/bw.ps1 slots list
$ticket = ./Tools/bw.ps1 slots acquire -Task wave10-validation -Type experiment -Base experimental/wave10-expert-delivery -Owner wave10-validation | ConvertFrom-Json
$engine = (Resolve-Path "Slots/$($ticket.Id)/Engine").Path
$golden = (Resolve-Path "Slots/$($ticket.Id)/Golden").Path
$old = 'D:/Projects/Blackwell/Evidence/S01/f50be8d72bc5430989759d715ce485ab/wave10'
$bin = 'D:/Projects/Blackwell/Builds/S01/f51fb9e615fc-02101707aa85/Wave10'
$early = "$bin/measure/blackwell_llm.exe"
$final = "$bin/Q/src/apps/Release/blackwell_llm.exe"
$model = 'F:/AI/models/Qwen4-35B-A3B-NVFP4'
$frozen = (Resolve-Path 'Engine/benchmarks/prefill-wave8.json').Path
$bench = "$golden/scripts/q4_wave10.py"
$logs = "$golden/evidence/wave10"
$snap = Get-Content "$logs/summary.json" -Raw | ConvertFrom-Json
if ((Get-FileHash $early).Hash -ne $snap.grid.base.trials[0].exe_sha) { throw 'Earlier binary changed' }
if ((Get-FileHash $final).Hash -ne $snap.grid.query.trials[0].exe_sha) { throw 'Query binary changed' }
$work = Join-Path (Resolve-Path $ticket.Evidence).Path 'continuation'
$runs = Join-Path $work 'runs'
New-Item -ItemType Directory -Path $runs -ErrorAction Stop | Out-Null
foreach ($trial in $snap.order) {
    $dst = New-Item -ItemType Directory -Path "$runs/$trial" -ErrorAction Stop
    foreach ($f in 'turn.json','turn.in','ok','progress.csv') {
        $src = "$old/runs/$trial/$f"
        if (Test-Path -LiteralPath $src) { Copy-Item -LiteralPath $src -Destination $dst.FullName }
    }
}
~~~

The copied inputs are private and stay under Evidence. The next commands fill the missing cells, using the final build for all new plain runs. Each script takes the workspace GPU lease. Do not wrap it in another lease. Run sequentially. The CLI driver refuses existing destinations.

~~~powershell
python -B $bench $engine $early $model $runs --test grid --arms base p0 p1 large --rounds 3
if ($LASTEXITCODE) {throw 'grid'}
python -B $bench $engine $final $model $runs --test control --arms lru --rounds 3
if ($LASTEXITCODE) {throw 'control'}
python -B $bench $engine $final $model $runs --test grid --arms query --rounds 3
if ($LASTEXITCODE) {throw 'query'}
python -B $bench $engine $final $model $runs --test prefill --arms query --rounds 3
if ($LASTEXITCODE) {throw 'gate'}
python -B $bench $engine $final $model $runs --test plain --arms base group group1024 lru query
if ($LASTEXITCODE) {throw 'plain'}
python -B "$golden/scripts/q4_wave10_summary.py" $runs $frozen --logs $logs > "$work/summary.json"
if ($LASTEXITCODE) {throw 'trajectory or counter mismatch'}
Copy-Item "$logs/rank.json","$logs/order.json","$logs/delivery-*.json" -Destination $work
python -B "$golden/scripts/q4_wave10_tables.py" $work > "$work/tables.md"
~~~

The raw input digest, exact ID hash, position, EOS, fallback, transfer provenance, frozen prefill counters and paired misses are acceptance criteria. Re-evaluate the independent quality gate before considering promotion. Recheck a drafts-off build after the query change if shipping it.

## Questions to resolve in later work

1. Confirm whether the query benefit survives diagnostic-free generation, other prompts and other driver conditions. Distinguish scheduling from bandwidth. One CUPTI capture cannot establish a WDDM packet cause.
2. Keep the fixed and observed-order release hypotheses separate. Test whether actual producer and consumer timing changes explain their divergence. A lack of overlap remains despite independent streams.
3. Re-evaluate LRU on prose and reasoning trajectories and longer steady windows. The frequency and previous-route shadow predictors showed high waste. No speculative execution is active.
4. Quantify patch-inclusive graph capture for stable subregions only if the residual is reproducible. A wide-to-hybrid transition needs a separate ownership and publication design. Avoid extrapolating the previous expert crossover.

The archived timeline is a self-contained HTML file. Golden evidence/wave10/README.md lists the ten fixture names, offline reproduction, full campaign and profile export commands. All prior raw SQLite files, private turns and test logs remain under the original evidence root.

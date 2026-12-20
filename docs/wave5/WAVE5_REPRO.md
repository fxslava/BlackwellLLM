# Reproducing Wave 5 on Windows

> Historical Wave 5 snapshot. Original paths and commands describe that run. Use the [canonical workflow](../workspace/DEVELOPMENT_WORKFLOW.md) and [archive map](../workspace/EXPERIMENT_ARCHIVE.md) for current builds and archived inputs.

The machine used an RTX 5070 with 12,227 MiB reported by the driver, SM120, CUDA 13.2.51, driver 595.79, VS 2022 Community, MSVC 14.43.34808 and PowerShell 7. The source pair is D:/Projects/w5/main/E and D:/Projects/w5/main/G. Keep the four checkpoint shards in F:/AI/models/Qwen4-35B-A3B-NVFP4 read-only. Do not start a GPU experiment during a conversation. Each application launcher acquires the shared Windows mutex. Avoid wrapping a launcher in a second process holding the same mutex.

## Existing Release launches

~~~powershell
Set-Location D:/Projects/w5/main/E
.\scripts\wave5\interactive.cmd
# After exiting the first session
.\scripts\wave5\long.cmd
~~~

Both scripts resolve their executable relative to the script directory. Interactive and Long use out/final/blackwell_llm.exe. The optional baseline.cmd preserves out/interactive/blackwell_llm.exe at 4,096 positions. Use the same script with appended options for a smaller context or different reply allowance. Start a console with Start-Process -FilePath $env:ComSpec -ArgumentList '/c D:\Projects\w5\main\E\scripts\wave5\interactive.cmd' -WindowStyle Normal. The console owns keyboard input. Support requires pwsh.exe on PATH for the launch scripts. The executables themselves are native.

## Clean build

Use a fresh build directory. CUDA include changes were missed once by incremental MSBuild and produced an invalid-argument error above 4096. Recompile both q4_indexer.cu and q4_paged_attention.cu after changing their included files. Do not rebuild over the preserved binaries. The offline dependency paths below come from the existing developer cache on this machine.

~~~powershell
Set-Location D:/Projects/w5/main/E
$env:VCToolsVersion='14.43.34808'
$env:CL_MPCount='3'
$deps=Get-Content D:/Projects/BW-Dev/out/draft/CMakeCache.txt |
    Where-Object {$_ -match '^FETCHCONTENT_SOURCE_DIR_.*=[A-Za-z]'} |
    ForEach-Object {"-D$_"}
cmake --preset core-release -B out/repro -DFETCHCONTENT_FULLY_DISCONNECTED=ON -DFETCHCONTENT_UPDATES_DISCONNECTED=ON -DUSE_SILERO_VAD=OFF @deps -DBLACKWELL_Q4_DRAFTS=ON -DBLACKWELL_QSA_RESEARCH=OFF
if ($LASTEXITCODE) {throw 'Configuration failed'}
cmake --build out/repro --config Release --target blackwell_llm validation_tests --parallel 3
if ($LASTEXITCODE) {throw 'Build failed'}
& .\out\repro\src\apps\Release\blackwell_llm.exe --help
~~~

The measured integration used out/w5. Copy the executable and both DirectStorage DLLs as a unit for a separate installation. The existing GPU benchmarks use three frozen directories under out. For fresh comparisons use a different paired root or supply --engine pointing to a parent of out with the same layout. Stage A was built at 94cd729, the six-way runs at 6bbf0c4 except the Stage A control, and the final admission and sustained runs at e1142cb.

## Validation

~~~powershell
Set-Location D:/Projects/w5/main/E
$tests='./out/w5/tests/Release/validation_tests.exe'
& $tests '--gtest_filter=Q4Cpu*.*:Q4WideCpu.*:Q4SpillPlan.*:InferenceChat.*'
if ($LASTEXITCODE) {throw 'CPU regression'}
$m=[Threading.Mutex]::new($false,'Local\BWQ4PrecisionGPU')
$held=$false
try {
    try {$held=$m.WaitOne(0)} catch [Threading.AbandonedMutexException] {$held=$true}
    if (!$held) {throw 'GPU busy'}
    & $tests '--gtest_filter=Q4*.*:InferenceChat.*' --gtest_output=json:out/repro-tests.json
    if ($LASTEXITCODE) {throw 'GPU regression'}
    python -B scripts/q4_wave5_continue.py out/final/blackwell_llm.exe
    if ($LASTEXITCODE) {throw 'Sampled resume'}
} finally {
    if ($held) {$m.ReleaseMutex()}
    $m.Dispose()
}
~~~

## Isolated measurements

Use the current paired Golden checkout with BW_ARCHIVE set as in the [archive map](../workspace/EXPERIMENT_ARCHIVE.md). Use Python 3.11 with psutil, NVML and NumPy for Golden analysis. These are test dependencies only. The driver creates a private input file, redirects both output streams and uses CREATE_NO_WINDOW. It refuses to benchmark while another application or lease is present. Use a fresh destination for each rerun. Board usage is sampled at approximately 50 ms and may miss brief peaks. Sample columns are elapsed seconds, board bytes, process RSS, private bytes and transcript size. Inter-token quantiles are nearest-rank statistics over visible callback intervals. Rows with one visible token have no measured intervals. Token progress is provisional until the final turn commits.

~~~powershell
Set-Location D:/Projects/w5/main/G
$dest='out/wave5-'+(Get-Date -Format yyyyMMdd-HHmmss)
$env:BW_WAVE5_ARCHIVE=Join-Path $env:BW_ARCHIVE 'historical/w5/main/E'
foreach($task in 'matrix','forced','code','long','fill','widths','competition'){
    python -B scripts/q4_wave5_matrix.py $dest --task $task
    if ($LASTEXITCODE) {throw $task}
}
python -B scripts/q4_wave5_audit.py --legacy-baseline "$dest/baseline.log" "$dest/unified.log" "$dest/offload.log" "$dest/async.log"
python -B scripts/q4_wave5_audit.py "$dest/resident.log" "$dest/sync1.log" "$dest/async1.log"
python -B scripts/q4_wave5_audit.py "$dest/tensor.log" "$dest/combined.log"
foreach($task in 'sustained','milestones','widths','competition'){
    python -B scripts/q4_wave5_summary.py $dest $task
    if ($LASTEXITCODE) {throw $task}
}
~~~

The optional sweep task runs fresh short requests at nine capacities. The fill task actually advances a single session through the milestones with repeated digit prompts. The long task uses an ordinary greedy model reply. It accepts --length for the ceiling. BW_Q4_PROGRESS is set for that child only. A partial CSV supports post-interruption analysis. No serialization or restoration of a live recurrent session across processes is implied.

## Offline audit

~~~powershell
Set-Location D:/Projects/w5/main/G
python -B scripts/test_q4_wave5_audit.py
python -B scripts/test_q4_wave5_reuse.py
python -B scripts/q4_wave5_tensor.py evidence/wave5/tensor --queries out/queries.csv --check evidence/wave5/tensor/report.json
python -B scripts/q4_wave5_audit.py evidence/wave5/runs/resident.log evidence/wave5/runs/sync1.log evidence/wave5/runs/async1.log
~~~

See [tensor replay](TENSOR_CORE_QSA_RESULTS.md) for the frozen input locations and build procedure. [QSA reuse](QSA_PAGE_REUSE.md) describes the raw trace replay. Keep the historical precision and Wave 4 archives unchanged.

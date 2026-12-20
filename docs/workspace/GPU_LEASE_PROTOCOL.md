# Shared GPU lease

Workspace reservations isolate source code, builds and evidence. GPU ownership is independent. All BlackwellLLM sessions on this Windows desktop share the named mutex `Local\BWQ4PrecisionGPU`. Use the same mutex for model inspection, inference, GPU tests, profiling and measurement. Hold it until every GPU child has exited. CPU-only compilation, test planning and offline analysis can proceed concurrently.

~~~powershell
$bw = Join-Path $root 'Tools/bw.ps1'
& $bw gpu status
nvidia-smi
~~~

Status probes the mutex without waiting and immediately releases it if acquired. It neither reserves the GPU nor identifies the owning process. A busy result means wait or continue offline. The mutex is local to the Windows session. An unrelated application or another desktop session may still consume GPU or host resources. Check available memory, commit and running processes before any allocation. If an abandoned mutex is recovered, inspect surviving workloads before proceeding. Never terminate an interactive conversation to free memory.

## Launchers

The existing Wave 5 command files already take the lease in their PowerShell launcher. Start one profile in its own visible terminal. Do not invoke that launcher through another wrapper holding the same mutex. Keep the console attached to the chat until the user exits. A queued launcher does not authorize parallel measurements.

## Direct tests

For an executable that does not take the lease itself, use a synchronous PowerShell call from the owning terminal. This example assumes a previously built validation suite in the slot's external build directory. Use a fresh output filename for each trial.

~~~powershell
$run = [guid]::NewGuid().ToString('N')
$report = Join-Path $evidence "$run.json"
$tests = Join-Path $build 'tests/Release/validation_tests.exe'
$mutex = [Threading.Mutex]::new($false,'Local\BWQ4PrecisionGPU')
$held = $false
try {
    try {
        $held = $mutex.WaitOne(0)
    } catch [Threading.AbandonedMutexException] {
        $held = $true
        throw 'Prior GPU owner exited unexpectedly. Check processes before retrying.'
    }
    if (!$held) { throw 'GPU occupied. Retry after the current workload exits.' }
    & $tests '--gtest_filter=Q4Spill*.*:Q4CudaElastic.*' "--gtest_output=json:$report"
    if ($LASTEXITCODE) { throw "Validation failed with $LASTEXITCODE" }
} finally {
    if ($held) { $mutex.ReleaseMutex() }
    $mutex.Dispose()
}
~~~

Do not start a detached subprocess and immediately release the lock. Keep acquisition and release on the same thread. If a wrapper or driver already coordinates GPU ownership, let that process acquire the lease. Capture the start and end time, executable hash, paired revision IDs, launch arguments and transfer policy with the result. A busy or interrupted trial cannot serve as isolated timing evidence.

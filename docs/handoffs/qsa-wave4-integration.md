# Wave 4 — Draft integration handoff

The integration is complete on the local codex/w4-main pair. The historical [experiment notes](qsa-wave4.md) describe the research phase. Read [execution](../wave4/execution.md), [ownership](../wave4/residency.md), [memory](../wave4/memory.md) and [decisions](../wave4/decisions.md) before changing any contracts. The paired Golden root holds WAVE4_RESULTS.md, WAVE4_INTEGRATED_VERIFICATION.md, WAVE4_INTEGRATED_RUNBOOK.md and WAVE4_INTEGRATION_HANDOFF.md. Use the latter for exact build identities, controls and archive paths.

## Running the draft

The working checkouts are D:/Projects/w4/main/E and D:/Projects/w4/main/G. Engine descends from 22d1e20 through the paused 1619597, Golden from dc5733b through 831ebc5. The final resolver is Engine 9f1648e and independent test revision 3d49e8e. Later Engine commits update the documentation. Do not reset the integration to the earlier checkpoints.

The standalone Release executable is out/integrated/src/apps/Release/blackwell_llm.exe. For a new process use the [CLI guide](../wave4/cli.md) and [API example](../wave4/session_example.cpp). Coordinate every GPU invocation with the accuracy study using the existing Windows mutex Local\BWQ4PrecisionGPU. From the Engine checkout in PowerShell 7, with no other timing jobs active, inspect the plan as follows.

~~~powershell
$mutex=[Threading.Mutex]::new($false,'Local\BWQ4PrecisionGPU')
$held=$false
try {
    try {$held=$mutex.WaitOne()} catch [Threading.AbandonedMutexException] {$held=$true}
    & ./out/integrated/src/apps/Release/blackwell_llm.exe --model F:/AI/models/Qwen4-35B-A3B-NVFP4 --inspect --execution gpu --prefill-mode auto --prefill-stats
    if($LASTEXITCODE){throw 'Plan inspection failed'}
} finally {
    if($held){$mutex.ReleaseMutex()}
    $mutex.Dispose()
}
~~~

For an actual chat omit --inspect and exit to release the mutex. The draft-only build requires neither research instrumentation nor Golden. Keep the model read-only and both optional build flags off by default. Keep the 384-position total cap and the separate private 4096 trajectory cap. No COM or public model release.

## Ownership and acceptance

* ChatOptions and the resolver own compatibility checks and admission. Explicit constraints are binding. The session owns weights, scratch, the transfer worker and conversation recovery. Generation reserves positions, retains phase boundaries for rollback and measures at the committed prompt boundary. Detailed counters are opt-in.
* DecoderSession controls scheduler and physical boundaries. The same 40-layer implementation serves the ordinary draft and the connected differential harness. Inside a wide session, transactions of eight rows or fewer return to native math. Full query slices, partial slices and recurrence have separate granularity. Preserve original BF16 K/V, raw indexer tail, PLE n-grams, ranked scatter and ordered recurrent updates.
* The expert cache controls source ownership, generation checks and reuse events. Streaming reserves two banks inside the total slot count. No prefetch is issued by decode. Automatic transfer stays on demand. An explicit wide session is GPU-only. The existing serial CPU-first and dynamic paths remain available.
* Independent review approved the opt-in draft modes. Default selection remains unchanged. The research-disabled rerun passed 52 selected synthetic tests and seven public API cases. The default build passed ten selected tests. The seven frozen generation cases matched the ordered Engine, including the inherited two exact-answer failures. Native BF16 upstream parity is separate. Racecheck excluded the 1024-row page transaction after instrumented host memory pressure. See Golden for the interrupted log, passing selection and scope.

## Starting the next investigation

1. Reproduce the standalone 128-prose and 320-code CLI jobs and the 64+16 continuation scenario. Keep binary identity, generation reserve, slot counts, prompts and pool history explicit. Check output IDs, EOS, position and first-decode latency alongside TTFT.
2. Profile router readback, per-expert status joins and PLE waits. Preserve the authoritative route order and completion fences. Compare against identical-bank serial release, late and eager controls. Avoid using worker completion alone as a performance metric.
3. Study occupancy of the **ordered** GDN update. Keep the failed reordered GDN revision 931dfdb and rejected MMA alternatives isolated. No new PTX or numerical gate changes.
4. Only revisit selective prefetch if real 256- or 512-row profiles reveal many partially delivered banks. Measure ranking cost, fallback, useful uploads and post-prefill cache retention. Keep oracle data outside execution.
5. Before any new default, repeat independent API, state, allocation, cancellation and sanitizer checks and interleave matched fast-decode trials. Release work remains blocked by upstream parity and quality. Preserve the separate accuracy branches and hand off resource coordination to the future manager only when it exists.

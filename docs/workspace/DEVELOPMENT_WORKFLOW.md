# Develop workflow

PowerShell 7 runs from the canonical workspace root. Keep the two develop checkouts clean. [Bootstrap](WORKSPACE_LAYOUT.md) installs the external manager and [session slots](CODEX_SESSION_SLOTS.md) describe all operations. Run the existing CLI with one visible console and use a separate job with redirected input and output for testing. Both launchers obtain the [GPU lease](GPU_LEASE_PROTOCOL.md) and preload before reading input.

~~~powershell
Set-Location D:/Projects/Blackwell
./Tools/bw.ps1 doctor
./Tools/bw.ps1 slots list
$env:BLACKWELL_Q4_MODEL='F:/AI/models/Qwen4-35B-A3B-NVFP4'
./Engine/scripts/wave5/interactive.cmd
# Exit the first chat before switching.
./Engine/scripts/wave5/long.cmd --ctx 65536 --max-new-tokens 65535
~~~

Interactive defaults to 4,096 positions, a 1,024-token reply allowance and resident BF16 KV. Long uses RAM backing and dynamic residency. Its unmodified logical ceiling is 1,048,576 positions. The user turn, template, history and EOS consume context. Use /continue for a length-limited reply, /reset for a fresh history and Ctrl+C to cancel. No million-position test was performed during consolidation. The original Stage A binary is available only through the historical baseline manifest. It predates the new allocator flags.

## Changes and clean builds

Acquire the pair from an approved develop revision. Use the actual returned slot identifier. Give each parallel agent its own reservation. Record the assigned owner and both revisions. The manager refuses mismatched develop revisions. Do not copy a built binary from one worktree over another.

~~~powershell
$owner='operator'
$job=./Tools/bw.ps1 slots acquire -Task review -Type feature -Owner $owner | ConvertFrom-Json
$id=$job.Id
$src="Slots/$id/Engine"
$golden="Slots/$id/Golden"
git -C $src status --short --branch
git -C $golden status --short --branch
pwsh -NoProfile -File "$src/scripts/wave5/build.ps1" -Jobs 3
if ($LASTEXITCODE) {throw 'Build failed'}
~~~

The script requires a clean source revision, uses the core-release preset, SM120, Release, Q4 drafts ON, private research OFF and no Golden directory. The offline source cache is Builds/deps. Use -Online to allow CMake to fetch the configured dependencies on a fresh machine. The script refuses reuse of a build directory. It leaves the executable, DirectStorage DLLs and a candidate chat.json under Builds/<slot>/<Engine12>/Release-chat. A SHA-256 digest detects changes. It is not a digital signature. Review results before installing a manifest under Tools. Keep the prior binary for any existing chat session.

~~~powershell
$sha=git -C $src rev-parse HEAD
$build="Builds/$id/$($sha.Substring(0,12))/Release-chat"
$record=Get-Content "$build/chat.json" -Raw | ConvertFrom-Json
if ($record.Engine -ne $sha -or (Get-FileHash $record.Path).Hash -ne $record.SHA256) { throw 'Binary mismatch' }
# Only the integration owner installs an approved build after regression review.
Copy-Item -LiteralPath "$build/chat.json" -Destination Tools/chat.json
~~~

For validation builds, use [the paired build recipe](WORKSPACE_LAYOUT.md). Build the default with BLACKWELL_Q4_DRAFTS=OFF in another fresh directory and keep BLACKWELL_QSA_RESEARCH=OFF. Build validation_tests and integration_tests. Enable BLACKWELL_GOLDEN_DIR for checkpoint tests. Preserve the external model and use the exact paired test commit. Commands and numerical scope are in [the integration report](DEVELOP_INTEGRATION_REPORT.md) and Golden/docs/workspace.

Review each staged path. Save logs under the ticket evidence path and write the handoff before checkpointing. Use the [branch rules](BRANCHING_STRATEGY.md) and the [release checks](CODEX_SESSION_SLOTS.md). Never point a new build at an archived CMake cache. The existing public release restrictions still apply.

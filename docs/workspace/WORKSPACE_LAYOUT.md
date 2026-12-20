# Blackwell workspace

The canonical workspace contains two independent Git histories. Each canonical checkout tracks its own local `develop`. Linked worktrees share objects only with the corresponding repository. A canonical checkout can itself be a linked worktree. Check `git rev-parse --git-common-dir` before migrating an older directory. Removing an object database would break every linked checkout.

| Relative location | Purpose |
|---|---|
| `Engine`, `Golden` | Clean integration baselines |
| `Slots/S01/Engine`, `Slots/S01/Golden` | One paired reservation, repeated for each occupied slot |
| `Builds/S01/<Engine12>-<Golden12>/<configuration>` | Out-of-tree CMake output for this revision pair |
| `Evidence/S01/<session>` | Session-owned test reports, measurements and handoffs |
| `Archives/Checkpoints/S01/<checkpoint>` | Paired preservation manifests and incremental Git bundles |
| `Locks` | Cross-process file lock and per-slot state |
| `Tools` | Installed manager, workspace settings and approved pair manifest |

Store models outside the workspace. Keep them read-only. Source commits should exclude checkpoint shards, developer-specific settings, build output, credentials and private session content. Treat archives and evidence as private until reviewed for publication.

## Bootstrap

Use PowerShell 7.2 or newer and Git for Windows. These commands assume that the approved Engine and Golden repositories already exist and that `$root` names the workspace. Bootstrap creates directories and installs the versioned manager. It does not create independent clones, change Git branches or overwrite the approved revision pair.

~~~powershell
$root = 'D:\Projects\Blackwell'
$bootstrap = Join-Path $root 'Engine/scripts/workspace/bootstrap.ps1'
& $bootstrap -Root $root -Count 8 -DryRun
& $bootstrap -Root $root -Count 8
$bw = Join-Path $root 'Tools/bw.ps1'
~~~

If the canonical checkouts are absent, locate the preserved repositories from the recovery manifest. List each worktree registration and confirm the exact approved revisions first. Move an existing linked `develop` checkout with `git -C $repo worktree move $old $new` only after confirming it is idle, clean and independently recoverable. If `develop` is available and has no current checkout, use `git -C $repo worktree add $new develop`. Use the verified local Golden history when it lacks a configured remote. Never assign Engine's `develop` as Golden's upstream.

The integration owner installs `Tools/pair.json` from an independently verified compatibility record. Both SHA-1 fields must be full commit IDs. Include the build settings and evidence location. The following example accepts a reviewed file at `$approved`. Keep earlier approval records in Evidence before replacing a pair.

~~~powershell
$pair = Get-Content -Raw -LiteralPath $approved | ConvertFrom-Json
foreach ($repo in 'Engine','Golden') {
    $path = Join-Path $root $repo
    if ((git -C $path branch --show-current) -ne 'develop' -or
        (git -C $path rev-parse HEAD) -ne $pair.$repo) { throw "Unverified $repo" }
}
if (!$pair.build -or !$pair.evidence) { throw 'Incomplete approval record' }
Copy-Item -LiteralPath $approved -Destination (Join-Path $root 'Tools/pair.json')
& $bw doctor
~~~

`doctor` checks both clean canonical checkouts, their `develop` branch names, approved HEADs and slot registrations. It reports GPU availability separately. It does not run inference or establish numerical compatibility. Default acquisition refuses a missing or mismatched pair. Re-run bootstrap with a larger `-Count` to expand the pool. Re-running it with a lower count keeps existing slots.

## Build isolation

After acquisition or a reviewed commit, use the paths reported by the manager. The `heartbeat` command refreshes HEADs and creates the revision-specific build directory. Use distinct configuration names such as `DraftRelease` and `DefaultRelease` when switching options. For clean verification use a fresh configuration name or a fresh subdirectory, especially after modifying included CUDA headers.

~~~powershell
$slot = & $bw slots heartbeat $id -Owner $owner | ConvertFrom-Json
$work = Join-Path $root "Slots/$id"
$build = Join-Path $root $slot.BuildDirectory
$evidence = Join-Path $root $slot.Evidence
Push-Location (Join-Path $work Engine)
try {
    cmake --preset core-release -B $build -DBLACKWELL_Q4_DRAFTS=ON -DBLACKWELL_QSA_RESEARCH=OFF -DUSE_SILERO_VAD=OFF "-DBLACKWELL_GOLDEN_DIR=$work/Golden"
    if ($LASTEXITCODE) { throw 'Configuration failed' }
    cmake --build $build --config Release --target blackwell_llm validation_tests golden_tests --parallel 3
    if ($LASTEXITCODE) { throw 'Build failed' }
} finally { Pop-Location }
~~~

Choose compatible dependency sources for this installation. A preserved offline dependency cache can supply CMake `FETCHCONTENT_SOURCE_DIR_*` options. Never reuse a previous workspace's generated CMake cache or incremental CUDA objects after relocation. Record the full pair hashes, dirty state, toolchain, build flags and executable digest with every result.

## Relocation

Pause changes, inspect active work, and safeguard the pair manifests, Git object stores, lock metadata, evidence and local settings. Move linked trees with Git from outside the affected directory. Where a parent repository was moved, repair its worktree links with `git worktree repair` and verify registrations and HEADs. Reinstall the manager at the destination and preserve the original Locks directory alongside the slot trees. Slot paths are relative to the workspace root. External reservations and absolute handoff paths must be reviewed separately. Run `doctor`, `slots list` and both `git worktree list --porcelain` commands before new work. See [slot lifecycle](CODEX_SESSION_SLOTS.md) and [GPU leasing](GPU_LEASE_PROTOCOL.md).

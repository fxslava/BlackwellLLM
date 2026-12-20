# Codex session slots

Install the tools and approved revision pair using [workspace setup](WORKSPACE_LAYOUT.md). The manager runs with PowerShell 7.2 or newer and emits JSON. Paths default to the parent of the installed Tools directory. Use `-Root` or `BW_ROOT` to select a different workspace. Run management commands outside the worktrees being released.

## Start work

~~~powershell
$root = 'D:\Projects\Blackwell'
$bw = Join-Path $root 'Tools/bw.ps1'
$owner = 'coordinator'
& $bw doctor
& $bw slots list
$ticket = & $bw slots acquire -Task qsa -Type experiment -Base develop -Build DraftRelease -Owner $owner | ConvertFrom-Json
$id = $ticket.Id
& $bw slots status $id
$engine = Join-Path $root "Slots/$id/Engine"
$golden = Join-Path $root "Slots/$id/Golden"
$evidence = Join-Path $root $ticket.Evidence
~~~

Acquisition reserves the first available slot. Supply a positional ID after `acquire` for a specific slot. The manager creates a pair of unique branches with the same name using a task slug, slot ID and session suffix. Types are `experiment` (default), `feature`, `fix`, `integration` and `release`. Task names use 1–63 letters, digits, underscores or dashes, starting with a letter or digit. An explicitly selected non-develop base must exist in both repositories. Review the compatibility of that branch pair with its owner before use.

Each subagent uses its own pair. Start from the parent's current committed pair if required. The parent records both branch names and hashes and reviews the resulting commits before integration.

~~~powershell
$child = & $bw slots acquire -Task validation -Type experiment -Parent $id -Owner verifier -Base $ticket.Engine.Branch | ConvertFrom-Json
& $bw slots status $child.Id
~~~

Owner defaults to the current Codex thread identifier, falling back to the local username. Supply the same explicit owner for mutations. This is a coordination check. Filesystem permissions remain the security boundary. Only edit the assigned pair. Keep builds and evidence under their assigned directories. GPU work requires the [separate lease](GPU_LEASE_PROTOCOL.md).

## Pause and continue

~~~powershell
& $bw slots heartbeat $id -Owner $owner
& $bw slots pause $id -Owner $owner -Handoff "$evidence/handoff.md"
& $bw slots status $id -StaleMinutes 120
& $bw slots resume $id -Owner $owner
~~~

Write the handoff first. Include current commits, dirty paths, build settings, unresolved issues and reproduction commands. Pause permits dirty work and preserves both checkouts. On resume compare the current HEADs and branch names with the handoff. Heartbeats are explicit. Stale indicates elapsed time since the last update, and grants no right to take another session. Closing the terminal leaves the reservation intact.

## Checkpoint and release

Review changes in both repositories. Stage only the intended paths, inspect each staged diff and make descriptive commits before requesting a checkpoint. Preserve unreviewed and excluded material in the private evidence archive.

~~~powershell
git -C $engine status --short
git -C $golden status --short
git -C $engine diff --cached
git -C $golden diff --cached
& $bw slots checkpoint $id -Owner $owner -Handoff "$evidence/handoff.md"
# When publication is authorized and Engine origin has been verified
& $bw slots checkpoint $id -Owner $owner -Push
& $bw slots release $id -Owner $owner -DryRun
& $bw slots release $id -Owner $owner
~~~

The manager never stages or commits files itself. Checkpoint requires both worktrees clean. Each checkpoint pins immutable commit IDs in distinct `refs/bw/checkpoints` references and records a paired manifest under Archives. A repository that advanced from its base gets an incremental bundle with hash, prerequisite verification and checked tip. The matching canonical object database or its recovery bundle is required for restoration. Unchanged base commits still receive preservation refs.

`-Push` publishes only the exact checkpointed Engine work branch to its configured origin, with a matching fetch and push endpoint. It never forces updates. It verifies the remote hash using `git ls-remote`. A failed publication leaves the local checkpoint intact. Golden stays local with a preservation ref and an incremental bundle for new work. Independent publication requirements still apply before historical consolidation.

Release validates both current branches, proof of preservation, bundle hashes and Git state. It refuses dirty or ignored files, hidden index changes, pending Git operations, locked worktrees, unexpected contents, and current-directory or detected executable use. Stop work and close editors and consoles first. A process using only data files or another process's working directory might escape detection. Resolve every blocker before retrying. Successful release removes only registered linked trees with ordinary `git worktree remove`, retains branches and archives, and records the last checkpoint. The parent releases each child separately using its recorded owner.

## Failure and migration

The manager serializes metadata updates with an exclusive file handle on `Locks/workspace.lock`. The OS closes the handle if a process exits. Each metadata write replaces a temporary file in the same directory. The lock file can remain on disk. Keep it in place.

| State | Meaning and recovery |
|---|---|
| FREE | Empty and available. Unregistered content blocks acquisition. |
| RESERVED | Intended bases and branches saved. Initialization can resume after interruption. |
| ACTIVE | Normal editable pair. A heartbeat refreshes metadata. |
| PAUSED | Protected reservation. Resume ordinary sessions only after coordination. |
| BLOCKED | Inspect the recorded reason. Preserve unknown files or repair registrations before recovery. |
| FINALIZING | Release is incomplete. Inspect both repositories and verify preservation before retrying. |

~~~powershell
& $bw slots status S03
& $bw slots recover S03 -Owner verifier -DryRun
& $bw slots recover S03 -Owner verifier
~~~

`recover` resumes only the recorded operation. It never resets dirty work or deletes an unexpected directory. For a partially initialized pair it reuses a matching worktree, can create a missing side from its recorded base, and refuses an advanced orphan branch. For interrupted release it checks both preservation records again. `-ReserveOnly` deliberately stops acquisition at RESERVED to test recovery.

Use import for already registered linked trees under an otherwise unmanaged slot. Both directories must use the corresponding canonical Git object databases. Review current branches before importing. A protected external reservation records a read-only pointer and cannot be resumed, released, checkpointed or recovered by this manager.

~~~powershell
& $bw slots import S03 -Task validation -Owner verifier -Parent S01 -DryRun
& $bw slots import S03 -Task validation -Owner verifier -Parent S01
& $bw slots reserve S08 -Task precision -Owner precision -External $preservedRoot -Handoff $pauseFile
~~~

These are one-time migration examples. Do not repeat them on occupied slots. If metadata is lost, inspect both Git registrations and restore archived state before attempting imports. Never infer that old or unregistered work is disposable.

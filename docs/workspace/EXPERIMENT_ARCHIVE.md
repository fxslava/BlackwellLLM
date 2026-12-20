# Historical experiments and current locations

The private inventory is Archives/20261220-1428 under the workspace root. Historical documents refer to the layout at measurement time. Resolve relocated records with this map. The original source trees can be reproduced as linked worktrees from their recorded commits.

~~~powershell
$root='D:/Projects/Blackwell'
$env:BW_ARCHIVE=Join-Path $root 'Archives/20261220-1428'
$env:BW_WAVE5_ARCHIVE=Join-Path $env:BW_ARCHIVE 'historical/w5/main/E'
$m=Get-Content "$env:BW_ARCHIVE/mapping.json" -Raw | ConvertFrom-Json
$m | Select-Object repo,path,branch,original,local,preserved,note
Get-Content "$env:BW_ARCHIVE/Engine-published.json" -Raw | ConvertFrom-Json
~~~

## Migration ledger

Paths in the left column are relative to the original Projects directory. The precise 85-row ledger includes original paths and HEADs, preservation branches and commits, remote branch names and verified remote HEADs. Golden entries have a null remote. For older Engine tips already present in published history the recorded remote can be a verified descendant. A separate local mapping records three nested backup copies with the same dirty changes. They are aliases of existing registrations. No additional independent project clone was found. An incomplete dependency .git directory containing only objects was left untouched in the original build cache.

| Historical location | Disposition |
|---|---|
| BW-Dev and BW-Golden-Dev | Moved with Git to canonical Engine and Golden. Old out and dumps are under historical/<original path>. |
| BlackwellLLM and BlackwellLLM-Golden | Original object databases and unfinished checkouts retained. Never remove these roots while registered worktrees depend on them. |
| BlackwellLLM/.claude/worktrees and backup/worktrees | Private settings and active or unfinished states retained. Independent WIP commits cover the three modified source trees. |
| BlackwellLLM-QSA | Retained because the paused build script reads its cache. |
| q4p and q4w | Protected original trees and evidence. S08 is an external PAUSED reservation for q4w. |
| BlackwellLLM-CPU, -DSV2, -Hybrid, -MoE, -Prefetch | Clean linked trees retired. Branches retained including codex/dsv2-exclusive-offload. Local outputs are under historical/<original path>. |
| BlackwellLLM-Golden-CPU, -Hybrid, -Prefetch, -QSA | Clean linked trees retired after local preservation. Outputs under historical/<original path>. |
| BW-QSA-Prefill and BW-Golden-QSA-Prefill | Clean trees retired. The capture root is historical/BW-Golden-QSA-Prefill/out. Preserve relative names from the tensor manifest. |
| w4 and w5 | All registered task trees retired. Their ignored outputs are under historical/<original path>. The remaining root logs, traces and paused Wave 4 prefill snapshots are under historical-files/w4 and historical-files/w5. |

The git worktree removals were limited to 38 individually reviewed, clean linked registrations. No standalone clone required quarantine. The remaining originals with uncommitted changes, protected paths and unresolved private settings stay in place. Additional local recovery records and checksums are listed in [repository recovery](REPOSITORY_RECOVERY.md). The existing wip/e8-uncommitted HEAD and working index remain in place. Its KV and E8 source snapshots were committed separately on archive/wave55/wip-blackwellllm. The Golden DSV2 comparison lives on archive/wave55/wip-blackwellllm-golden.

## Evidence and publication

Before removal, 8,393 files classified as evidence across 36 ignored paths were indexed by relative target, size and SHA-256 in evidence.ndjson. sizes.json records their containing trees. The approved.json gate binds the reviewed preview, migration list, verified publication map and evidence catalogue. The separate retained-evidence.json catalog covers historical-files and selected evidence in retained roots. release-objects.zip contains 1,775 stale CMake Release objects (5,088,318,892 bytes compressed to 1,448,641,750 bytes). Entries are checked individually before retiring the matching loose object. compressed.sha256 records their uncompressed digests. Original byte copies of dirty files, staged and unstaged binary patches, index snapshots and private outputs remain local. The object archives preserve more than the reachable Git history.

Engine-published.json lists the original 43 new remote references with exact hashes. Existing published branch names have been retained. Rejected experiments and precision checkpoints were preserved separately from the integrated runtime. No Golden remote was added or changed. The earlier Engine-hosted codex/golden-develop ref is historical. Golden remains local by explicit direction. Do not copy prompts, raw model weights, user recordings, dumps, credentials or private settings into publishable commits.

Wave 5 offline analysis can use Golden/evidence/wave5/runs directly. Historical GPU replay should run only under the shared lease with a new destination. Never run old binaries as proof of the new build. Use [the current workflow](DEVELOPMENT_WORKFLOW.md) for connected verification.

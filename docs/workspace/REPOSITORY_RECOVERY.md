# Repository recovery

The 20261220-1428 inventory under Archives is private. It contains uncommitted material. Never publish that directory. Work in a new recovery location outside active worktrees. Read [the archive map](EXPERIMENT_ARCHIVE.md) before touching linked registrations.

## Verify the base archives

~~~powershell
$root='D:/Projects/Blackwell'
$a=Join-Path $root 'Archives/20261220-1428'
foreach ($name in 'Engine','Golden') {
    $record=Get-Content "$a/$name-backup.json" -Raw | ConvertFrom-Json
    if ((Get-FileHash "$a/$name.bundle").Hash -ne $record.bundle) {throw 'Bundle mismatch'}
    if ((Get-FileHash "$a/$name-objects.zip").Hash -ne $record.objects) {throw 'Object archive mismatch'}
    git -C "$root/$name" bundle verify "$a/$name.bundle"
    if ($LASTEXITCODE) {throw 'Bundle verification failed'}
    git bundle list-heads "$a/$name.bundle"
}
~~~

Engine.json and Golden.json record refs, merge bases, local commits, original status, common directories, processes and unreachable objects. The original bundle includes stash and recovery refs as well as local branches. Each object ZIP also retains unreferenced blobs, trees and temporary object files. Keep those separate from normal Git remotes. A final full bundle of each integrated repository is recorded in final.json. Use it for develop recovery. A slot checkpoint bundle can have prerequisites. Verify the base bundle and import its objects first.

## Restore into an empty repository

~~~powershell
$name='Golden'
$dest=Join-Path $root "Archives/restore-$name-$(Get-Date -Format yyyyMMddHHmmss)"
if (Test-Path $dest) {throw 'Choose an empty destination'}
git init --bare $dest
if ($LASTEXITCODE) {throw 'Cannot initialize recovery repository'}
$bundle=Join-Path $a "$name-final.bundle"
$final=Get-Content "$a/final.json" -Raw | ConvertFrom-Json
if ((Get-FileHash $bundle).Hash -ne $final.$name.sha256) {throw 'Hash mismatch'}
git -C $dest bundle verify $bundle
if ($LASTEXITCODE) {throw 'Incomplete bundle'}
git -C $dest fetch $bundle 'refs/*:refs/*'
if ($LASTEXITCODE) {throw 'Restore failed'}
git -C $dest fsck --full
if ($LASTEXITCODE -or (git -C $dest rev-parse develop) -ne $final.$name.head) {throw 'Unexpected history'}
~~~

Repeat for Engine when necessary. Use git worktree add in a new location with the desired restored branch. Check the approved compatible pair before bootstrap. Preserve the active canonical roots. Never repoint an existing worktree to another object database by editing its .git file.

## Restore incomplete experiments

For committed WIP, locate the record in Engine-changes.json or Golden-changes.json. The local archive branch reconstructs the reviewed source snapshot. To reconstruct original staging, start at the record's original commit in a fresh detached tree. Apply nonempty staged.patch with git apply --index --binary and then nonempty unstaged.patch with git apply --binary. Restore only the recorded untracked files from changes/<name>/raw to that private copy. Compare SHA-256 for each path. The exact raw bytes and original index are also retained for line-ending and staging inspection. No staged edits existed in this audit. Preserve the original precision pause marker, local ignored files and continuation instructions. Do not start the investigation as a recovery check.

The retained Engine stash is available under refs/stash in the original bundle. Inspect it with git stash show before any independent application. For an unreachable object, verify the object ZIP and inspect an isolated extraction via GIT_ALTERNATE_OBJECT_DIRECTORIES in a disposable recovery process. Never overwrite another repository's object files. Use the reviewed histories for ordinary restoration.

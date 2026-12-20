#requires -Version 7.2
# Paired linked worktrees. Never delete branches, force removal, or infer
# authority to reclaim work from a stale heartbeat.
[CmdletBinding()]
param(
    [Parameter(Position=0,Mandatory)][ValidateSet('bootstrap','slots','gpu','doctor')][string]$Group,
    [Parameter(Position=1)][string]$Action,
    [Alias('Slot')][Parameter(Position=2)][ValidatePattern('^S[0-9]{2,4}$')][string]$Id,
    [string]$Root = $env:BW_ROOT,
    [string]$Task,
    [ValidateSet('experiment','feature','fix','integration','release')][string]$Type = 'experiment',
    [string]$Base = 'develop',
    [string]$Owner = $(if ($env:CODEX_THREAD_ID) { $env:CODEX_THREAD_ID } else { [Environment]::UserName }),
    [string]$Parent,
    [string]$Handoff,
    [string]$External,
    [ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$Build = 'Release',
    [ValidateRange(1,9999)][int]$Count = 8,
    [ValidateRange(1,525600)][int]$StaleMinutes = 120,
    [switch]$Push,
    [switch]$ReserveOnly,
    [switch]$DryRun
)
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
if (!$Root) { $Root = Split-Path $PSScriptRoot }
$Root = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Root)
$names = @('Engine','Golden')
$config = Join-Path $Root 'Tools/workspace.json'
$locks = Join-Path $Root 'Locks'
$gpuName = 'Local\BWQ4PrecisionGPU'
if ($Id) { $Id = $Id.ToUpperInvariant() }

function Get-BwUtc { [datetimeoffset]::UtcNow.ToString('o') }
function Read-BwFile($path) {
    # DateKind arrived in PowerShell 7.5. Keep ISO timestamps as strings
    # across a read-modify-write, including older supported PowerShell 7.
    if ($PSVersionTable.PSVersion -ge [version]'7.5') {
        return Get-Content -Raw -LiteralPath $path | ConvertFrom-Json -AsHashtable -DateKind String
    }
    Get-Content -Raw -LiteralPath $path | ConvertFrom-Json -AsHashtable
}
function Write-BwFile($path,$value) {
    $tmp = "$path.$([guid]::NewGuid().ToString('N')).tmp"
    [IO.File]::WriteAllText($tmp,($value | ConvertTo-Json -Depth 16))
    [IO.File]::Move($tmp,$path,$true)
}
function Write-BwJson($value) { ConvertTo-Json -InputObject $value -Depth 16 }
function Invoke-BwGit([string]$Dir,[string[]]$Arguments,[int[]]$Allow=@(0)) {
    $result = & git --no-optional-locks -C $Dir @Arguments 2>&1
    if ($LASTEXITCODE -notin $Allow) { throw "git $($Arguments[0]) in $Dir failed ($LASTEXITCODE). $($result -join ' ')" }
    if ($LASTEXITCODE) { return '' }
    return ($result -join [Environment]::NewLine).TrimEnd()
}
function Get-BwGpu {
    $mutex = [Threading.Mutex]::new($false,$gpuName)
    $held = $false
    try {
        try { $held = $mutex.WaitOne(0) } catch [Threading.AbandonedMutexException] { $held = $true }
        return [ordered]@{ Mutex=$gpuName; Busy=(!$held); Owner='unknown'; Observed=Get-BwUtc }
    } finally {
        if ($held) { $mutex.ReleaseMutex() }
        $mutex.Dispose()
    }
}
function Get-BwTreePath($ticket,$name) { Join-Path $Root "Slots/$($ticket.Id)/$name" }
function Get-BwStatePath($key) { Join-Path $locks "$key.json" }
function Save-BwState($ticket) {
    if ($ticket.Contains('BuildDirectory') -and $ticket.BuildDirectory) {
        $null = [IO.Directory]::CreateDirectory((Join-Path $Root $ticket.BuildDirectory))
    }
    $ticket.Heartbeat = Get-BwUtc
    Write-BwFile (Get-BwStatePath $ticket.Id) $ticket
}
function Read-BwState($key) {
    $path = Get-BwStatePath $key
    if (Test-Path -LiteralPath $path) {
        $s = Read-BwFile $path
        if ($s.Id -cne $key -or $s.State -notin 'FREE','ACTIVE','RESERVED','BLOCKED','PAUSED','FINALIZING') {
            throw "Invalid reservation metadata $path"
        }
    } else { $s = [ordered]@{ Id=$key; State='FREE' } }
    $folder = Join-Path $Root "Slots/$key"
    if ($s.State -eq 'FREE' -and (Get-ChildItem -LiteralPath $folder -Force | Select-Object -First 1)) {
        return [ordered]@{Id=$key;State='BLOCKED';Operation='Import';Reason='Unregistered files. Inspect and import the pair.'}
    }
    return $s
}
function Assert-BwFolder($path) {
    $item = Get-Item -LiteralPath $path -Force
    if (!$item.PSIsContainer -or ($item.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
        throw "Expected a real directory at $path"
    }
}
function Get-BwCommon($path) {
    $dir = Invoke-BwGit $path @('rev-parse','--path-format=absolute','--git-common-dir')
    [IO.Path]::GetFullPath($dir)
}
function Get-BwHead($path) { Invoke-BwGit $path @('rev-parse','--verify','HEAD') }
function Get-BwBranch($path) { Invoke-BwGit $path @('symbolic-ref','-q','--short','HEAD') }
function Get-BwBase($repo) {
    if ($Base -notmatch '^[a-zA-Z0-9][a-zA-Z0-9_./-]*$') { throw 'Specify a paired Git branch for -Base.' }
    $null = Invoke-BwGit $repo @('check-ref-format',"refs/heads/$Base")
    Invoke-BwGit $repo @('rev-parse','--verify',"refs/heads/$Base^{commit}")
}
function Assert-BwPair($manifest) {
    if (!$manifest.build -or !$manifest.evidence) { throw 'pair.json needs build and evidence.' }
    foreach ($name in $names) {
        $repo = Join-Path $Root $name
        $expected = $manifest[$name]
        if ($expected -notmatch '^[a-f0-9]{40}$' -or (Get-BwHead $repo) -ne $expected -or
            (Get-BwBranch $repo) -ne 'develop') {
            throw "Pair mismatch. $name must be on develop at $expected."
        }
    }
}
function Get-BwTree($ticket,$name,[switch]$Clean,[switch]$Removing) {
    $path = Get-BwTreePath $ticket $name
    $repo = Join-Path $Root $name
    Assert-BwFolder (Join-Path $Root "Slots/$($ticket.Id)")
    Assert-BwFolder $path
    if (!(Test-Path -LiteralPath (Join-Path $path '.git') -PathType Leaf) -or
        [IO.Path]::GetFullPath((Invoke-BwGit $path @('rev-parse','--show-toplevel'))) -ne $path -or
        (Get-BwCommon $path) -ne (Get-BwCommon $repo)) {
        throw "Unrecognized linked worktree $path"
    }
    $record = $ticket[$name]
    $branch = Get-BwBranch $path
    if ($branch -ne $record.Branch) { throw "Unexpected branch $branch at $path. Expected $($record.Branch)." }
    $record.Head = Get-BwHead $path
    $record.Upstream = Invoke-BwGit $path @('for-each-ref','--format=%(upstream:short)','--count=1',"refs/heads/$branch")
    if ($record.PublishedHead -ne $record.Head) { $record.PublishedHead = '' }
    $probe = @('status','--porcelain=v1','--untracked-files=all','--ignore-submodules=none')
    if ($Removing) { $probe += '--ignored=matching' }
    $dirty = Invoke-BwGit $path $probe
    $record.Dirty = [bool]$dirty
    if ($Clean -and $dirty) {
        $first = ($dirty -split '\r?\n')[0]
        throw "$path has unsaved files or local artifacts ($first). Review and commit changes or preserve files outside this worktree."
    }
    if ($Removing) {
        $flags = Invoke-BwGit $path @('ls-files','-v')
        if ($flags -cmatch '(?m)^([a-z]|S) ') {
            throw "Check assume-unchanged or skip-worktree files before releasing $path."
        }
        if ((Get-Location).Path.StartsWith("$path\",[StringComparison]::OrdinalIgnoreCase) -or
            (Get-Location).Path -eq $path) { throw "Leave $path before release." }
        $prefix = "$path\"
        $buildPrefix = (Join-Path $Root "Builds/$($ticket.Id)") + '\'
        if ($IsWindows) {
            $processes = Get-CimInstance Win32_Process -Property ProcessId,ExecutablePath
            foreach ($proc in $processes) {
                if ($proc.ExecutablePath -and (
                    $proc.ExecutablePath.StartsWith($prefix,[StringComparison]::OrdinalIgnoreCase) -or
                    $proc.ExecutablePath.StartsWith($buildPrefix,[StringComparison]::OrdinalIgnoreCase))) {
                    throw "Process $($proc.ProcessId) is using $path."
                }
            }
        }
        foreach ($marker in 'locked','MERGE_HEAD','CHERRY_PICK_HEAD','REVERT_HEAD','rebase-apply','rebase-merge','BISECT_LOG','sequencer') {
            $pending = Invoke-BwGit $path @('rev-parse','--path-format=absolute','--git-path',$marker)
            if (Test-Path -LiteralPath $pending) { throw "Unfinished $marker in $path" }
        }
    }
}
function Update-BwPair($ticket,[switch]$Clean) {
    foreach ($name in $names) { Get-BwTree $ticket $name -Clean:$Clean }
    $pair = $ticket.Engine.Head.Substring(0,12)+'-'+$ticket.Golden.Head.Substring(0,12)
    $ticket.BuildDirectory = "Builds/$($ticket.Id)/$pair/$($ticket.Build)"
}
function Get-BwStatus($ticket) {
    if ($ticket.Contains('Heartbeat')) {
        $ticket.Stale = ([datetimeoffset]::UtcNow - [datetimeoffset]$ticket.Heartbeat).TotalMinutes -gt $StaleMinutes
    }
    if ($ticket.State -in 'ACTIVE','PAUSED' -and !$ticket.External) {
        try { Update-BwPair $ticket } catch { $ticket.Issue = $_.Exception.Message }
    }
    $ticket.Gpu = Get-BwGpu
    return $ticket
}
function New-BwRecord($branch,$baseHash,$headHash) {
    [ordered]@{ Branch=$branch; Base=$baseHash; Head=$headHash; Upstream=''; PublishedHead=''; Dirty=$false }
}
function New-BwTicket($key) {
    if ($Task -notmatch '^[a-zA-Z0-9][a-zA-Z0-9_-]{0,62}$') { throw 'Provide a simple -Task name of up to 63 letters, digits, underscores or dashes.' }
    $token = [guid]::NewGuid().ToString('N')
    $s = [ordered]@{
        Id=$key; State='RESERVED'; Session=$token; Task=$Task; Owner=$Owner; Parent=$Parent
        Created=Get-BwUtc; Heartbeat=Get-BwUtc; BaseBranch=$Base; Build=$Build; BuildDirectory=''
        Evidence="Evidence/$key/$token"; Handoff=$Handoff; External=''; Gpu=Get-BwGpu
        Checkpoint=$null; Operation='Initialize'; Reason=''
    }
    if ($Action -eq 'reserve') {
        if (!$External -or !(Test-Path -LiteralPath $External -PathType Container)) { throw 'Specify the preserved external session directory with -External.' }
        $s.External = (Resolve-Path -LiteralPath $External).Path
        $s.Operation = 'External'
        $s.State = 'PAUSED'
        return $s
    }
    $suffix = $key.ToLowerInvariant()+'-'+$token.Substring(0,8)
    foreach ($name in $names) {
        $repo = Join-Path $Root $name
        $hash = Get-BwBase $repo
        $branch = "$Type/$Task-$suffix"
        $head = $hash
        if ($Action -eq 'import') {
            $path = Get-BwTreePath $s $name
            $branch = Get-BwBranch $path
            $head = Get-BwHead $path
            $hash = Invoke-BwGit $repo @('merge-base',$hash,$head)
        }
        $s[$name] = New-BwRecord $branch $hash $head
    }
    if ($Action -eq 'import') {
        Update-BwPair $s
        $s.State = 'ACTIVE'
        $s.Operation = ''
    }
    return $s
}
function Complete-BwInitialization($ticket) {
    foreach ($name in $names) {
        $path = Get-BwTreePath $ticket $name
        $repo = Join-Path $Root $name
        $record = $ticket[$name]
        if (!(Test-Path -LiteralPath (Join-Path $path '.git'))) {
            if (Test-Path -LiteralPath $path) {
                Assert-BwFolder $path
                if (Get-ChildItem -LiteralPath $path -Force | Select-Object -First 1) {
                    throw "Occupied partial path $path. Inspect and preserve its contents before recovery."
                }
            }
            $ref = "refs/heads/$($record.Branch)"
            $existing = Invoke-BwGit $repo @('show-ref','--verify','--hash',$ref) @(0,1,128)
            if ($existing) {
                if ($existing -ne $record.Base) { throw "Partial branch $ref advanced. Inspect before recovery." }
                $null = Invoke-BwGit $repo @('worktree','add',$path,$record.Branch)
            } else {
                $null = Invoke-BwGit $repo @('worktree','add','-b',$record.Branch,$path,$record.Base)
            }
        }
        Get-BwTree $ticket $name
    }
    Update-BwPair $ticket
    $ticket.State = 'ACTIVE'
    $ticket.Operation = ''
    $ticket.Reason = ''
    Save-BwState $ticket
}
function Test-BwSnapshot($ticket,$name) {
    $record = $ticket[$name]
    $cp = $ticket.Checkpoint
    if (!$cp -or $cp[$name].Head -ne $record.Head) { throw "Checkpoint $name at its current HEAD before release." }
    $repo = Join-Path $Root $name
    $hash = Invoke-BwGit $repo @('rev-parse','--verify',$cp.Ref)
    if ($hash -ne $record.Head) { throw "Missing or changed preservation ref for $name" }
    if ($record.Base -eq $record.Head) { return }
    $file = Join-Path $Root $cp[$name].Bundle
    if ((Get-FileHash -LiteralPath $file).Hash -ne $cp[$name].Sha256) { throw "Changed $name checkpoint bundle." }
    $null = Invoke-BwGit $repo @('bundle','verify',$file)
    $entry = Invoke-BwGit $repo @('bundle','list-heads',$file,$cp.Ref)
    if ($entry -ne "$hash $($cp.Ref)") { throw "$name checkpoint is missing its expected commit." }
}
function Save-BwSnapshot($ticket) {
    Update-BwPair $ticket -Clean
    $stamp = [guid]::NewGuid().ToString('N')
    $folder = "Archives/Checkpoints/$($ticket.Id)/$stamp"
    $ref = "refs/bw/checkpoints/$($ticket.Id)/$stamp"
    $cp = [ordered]@{ Ref=$ref; Created=Get-BwUtc; Manifest="$folder/pair.json" }
    if ($DryRun) { return }
    $null = [IO.Directory]::CreateDirectory((Join-Path $Root $folder))
    foreach ($name in $names) {
        $repo = Join-Path $Root $name
        $record = $ticket[$name]
        $null = Invoke-BwGit $repo @('update-ref',$ref,$record.Head,('0'*40))
        $cp[$name] = [ordered]@{ Head=$record.Head; Bundle=''; Sha256='' }
        if ($record.Head -ne $record.Base) {
            $cp[$name].Bundle = "$folder/$name.bundle"
            $file = Join-Path $Root $cp[$name].Bundle
            $null = Invoke-BwGit $repo @('bundle','create',$file,$ref,"^$($record.Base)")
            $cp[$name].Sha256 = (Get-FileHash -LiteralPath $file).Hash
        }
    }
    $ticket.Checkpoint = $cp
    foreach ($name in $names) { Test-BwSnapshot $ticket $name }
    Write-BwFile (Join-Path $Root $cp.Manifest) $ticket
    Save-BwState $ticket
    if ($Push) {
        $repo = Join-Path $Root 'Engine'
        $record = $ticket.Engine
        if ($record.Branch -notmatch '^(feature|fix|integration|experiment|release|archive)/') {
            throw 'Automatic publication is limited to Engine work branches.'
        }
        $dest = "refs/heads/$($record.Branch)"
        $url = Invoke-BwGit $repo @('remote','get-url','--all','origin')
        if (!$url -or $url.Contains([char]10) -or
            $url -ne (Invoke-BwGit $repo @('remote','get-url','--all','--push','origin'))) {
            throw 'Review origin. Require one matching Engine fetch and push endpoint.'
        }
        $null = Invoke-BwGit $repo @('push','origin',"${ref}:$dest")
        $remote = Invoke-BwGit $repo @('ls-remote','--heads','origin',$dest)
        if (($remote -split '\s+')[0] -ne $record.Head) { throw 'Engine remote verification failed.' }
        $record.PublishedHead = $record.Head
        Write-BwFile (Join-Path $Root $cp.Manifest) $ticket
        Save-BwState $ticket
    }
}
function Assert-BwRemoval($ticket,$name) {
    $path = Get-BwTreePath $ticket $name
    $repo = Join-Path $Root $name
    if (Test-Path -LiteralPath $path) {
        Get-BwTree $ticket $name -Clean -Removing
    } elseif ($ticket.Operation -ne 'Release') {
        throw "Missing $path. Repair the worktree before release."
    }
    $branchHead = Invoke-BwGit $repo @('rev-parse','--verify',"refs/heads/$($ticket[$name].Branch)")
    if ($branchHead -ne $ticket[$name].Head) { throw "$name branch changed since preservation." }
    Test-BwSnapshot $ticket $name
}
function Complete-BwRelease($ticket) {
    foreach ($name in $names) { Assert-BwRemoval $ticket $name }
    $folder = Join-Path $Root "Slots/$($ticket.Id)"
    if (Get-ChildItem -LiteralPath $folder -Force | Where-Object Name -NotIn $names) {
        throw "Move unregistered artifacts outside $folder first."
    }
    if ($DryRun) {
        $ticket.Preview = [ordered]@{
            Remove = @($names | ForEach-Object { Get-BwTreePath $ticket $_ })
            Retain = @($ticket.Engine.Branch,$ticket.Golden.Branch,$ticket.Checkpoint.Manifest,$ticket.Evidence)
        }
        return
    }
    $ticket.State = 'FINALIZING'
    $ticket.Operation = 'Release'
    Save-BwState $ticket
    foreach ($name in $names) {
        Assert-BwRemoval $ticket $name
        $path = Get-BwTreePath $ticket $name
        $repo = Join-Path $Root $name
        if (Test-Path -LiteralPath $path) {
            $null = Invoke-BwGit $repo @('worktree','remove','--',$path)
        }
        $registered = Invoke-BwGit $repo @('worktree','list','--porcelain')
        if (($registered -split '\r?\n') -contains ("worktree "+$path.Replace('\','/'))) {
            throw "Repair incomplete worktree removal at $path using git worktree repair."
        }
    }
    $released = [ordered]@{Id=$ticket.Id;State='FREE';LastCheckpoint=$ticket.Checkpoint.Manifest}
    Save-BwState $released
    return $released
}
function Invoke-BwManager {
    if ($Group -eq 'bootstrap') {
        if (Test-Path -LiteralPath $config) { $size = [Math]::Max($Count,[int](Read-BwFile $config).CountSlots) }
        else { $size = $Count }
        $plan = [ordered]@{CountSlots=$size;Version=1;DryRun=$DryRun.IsPresent}
        if (!$DryRun) {
            foreach ($folder in 'Tools','Builds','Evidence','Archives','Locks','Slots') {
                $null = [IO.Directory]::CreateDirectory((Join-Path $Root $folder))
            }
            for ($n=1;$n -le $size;$n++) {
                $null = [IO.Directory]::CreateDirectory((Join-Path $Root ('Slots/S{0:d2}' -f $n)))
            }
            Write-BwFile $config $plan
        }
        Write-BwJson $plan
        return
    }
    if (!(Test-Path -LiteralPath $config)) { throw "Run bootstrap.ps1 -Root '$Root' first." }
    $size = [int](Read-BwFile $config).CountSlots
    if ($size -lt 1 -or $size -gt 9999) { throw 'Invalid workspace size.' }
    $keys = @(1..$size | ForEach-Object {'S{0:d2}' -f $_})
    if ($Group -eq 'doctor') {
        $pair = Read-BwFile (Join-Path $Root 'Tools/pair.json')
        Assert-BwPair $pair
        foreach ($name in $names) {
            $repo = Join-Path $Root $name
            if (Invoke-BwGit $repo @('status','--porcelain')) { throw "$name canonical checkout is dirty." }
        }
        foreach ($key in $keys) {
            $slotState = Read-BwState $key
            if ($slotState.State -in 'BLOCKED','RESERVED','FINALIZING') { throw "$key is $($slotState.State). Inspect with slots status." }
            if ($slotState.State -in 'ACTIVE','PAUSED' -and !$slotState.External) { Update-BwPair $slotState }
        }
        Write-BwJson ([ordered]@{Healthy=$true;Slots=$size;Pair=$pair;Gpu=Get-BwGpu})
        return
    }
    if ($Action -eq 'list') {
        $list = @(foreach ($key in $keys) { Get-BwStatus (Read-BwState $key) })
        Write-BwJson $list
        return
    }
    if ($Id -and $Id -notin $keys) { throw "Unknown slot $Id" }
    if (!$Id -and $Action -ne 'acquire') { throw 'Provide a slot identifier such as S01.' }
    if (!$Owner.Trim()) { throw 'Provide a session owner.' }
    if ($Action -in 'acquire','reserve','import') {
        $key = $Id
        if (!$key) {
            foreach ($candidate in $keys) {
                if ((Read-BwState $candidate).State -eq 'FREE') { $key=$candidate; break }
            }
            if (!$key) { throw 'No FREE slot. Review reservations or expand with bootstrap.' }
        }
        $prior = Read-BwState $key
        if ($prior.State -ne 'FREE' -and !($Action -eq 'import' -and $prior.State -eq 'BLOCKED' -and $prior.Operation -eq 'Import')) {
            throw "$key is $($prior.State). Inspect before recovery."
        }
        Assert-BwFolder (Join-Path $Root "Slots/$key")
        if ($Action -eq 'acquire' -and $Base -eq 'develop') {
            $pairPath = Join-Path $Root 'Tools/pair.json'
            if (!(Test-Path -LiteralPath $pairPath)) { throw 'Install the verified Tools/pair.json before acquiring from develop.' }
            Assert-BwPair (Read-BwFile $pairPath)
        }
        $ticket = New-BwTicket $key
        if ($DryRun) { Write-BwJson $ticket; return }
        Save-BwState $ticket
        try {
            $null = [IO.Directory]::CreateDirectory((Join-Path $Root $ticket.Evidence))
            if ($Action -eq 'acquire' -and !$ReserveOnly) { Complete-BwInitialization $ticket }
        } catch {
            $ticket.State = 'BLOCKED'
            $ticket.Reason = $_.Exception.Message
            Save-BwState $ticket
            throw
        }
        Write-BwJson $ticket
        return
    }
    $ticket = Read-BwState $Id
    if ($Action -eq 'status') { Write-BwJson (Get-BwStatus $ticket); return }
    if ($ticket.State -eq 'FREE') { throw "$Id is FREE." }
    if ($ticket.Operation -eq 'Import') { throw "$Id needs manual inspection and import." }
    if ($ticket.External) { throw "Protected external session at $($ticket.External). No slot mutations permitted." }
    if ($ticket.Owner -cne $Owner) { throw "$Id belongs to $($ticket.Owner). Supply its owner explicitly after coordination." }
    if ($Handoff) { $ticket.Handoff = $Handoff }
    $operation = $Action
    if ($operation -eq 'recover') {
        if ($ticket.State -notin 'RESERVED','BLOCKED','FINALIZING') { throw "No interrupted operation. $Id is $($ticket.State)." }
        $operation = $ticket.Operation
        if ($DryRun) { Write-BwJson $ticket; return }
    } elseif ($operation -eq 'initialize' -or $ticket.Operation) { throw 'Use slots recover to inspect an incomplete reservation.' }
    switch ($operation) {
        'Initialize' {
            try {
                $null = [IO.Directory]::CreateDirectory((Join-Path $Root $ticket.Evidence))
                Complete-BwInitialization $ticket
            } catch {
                $ticket.State='BLOCKED'
                $ticket.Reason=$_.Exception.Message
                Save-BwState $ticket
                throw
            }
        }
        'release' {
            if ($ticket.State -notin 'ACTIVE','FINALIZING') { throw 'Resume and review the slot before release.' }
            $freed = Complete-BwRelease $ticket
            if ($freed) { $ticket=$freed }
        }
        'checkpoint' { Save-BwSnapshot $ticket }
        { $_ -in 'pause','resume','heartbeat' } {
            if ($operation -eq 'pause' -and $ticket.State -ne 'ACTIVE') { throw 'Only ACTIVE slots may pause.' }
            if ($operation -eq 'resume' -and $ticket.State -ne 'PAUSED') { throw 'Only PAUSED slots may resume.' }
            Update-BwPair $ticket
            if ($operation -eq 'pause') { $ticket.State = 'PAUSED' }
            if ($operation -eq 'resume') { $ticket.State = 'ACTIVE' }
            if (!$DryRun) { Save-BwState $ticket }
        }
        default { throw "Unknown slots command $Action." }
    }
    Write-BwJson $ticket
}

if ($Group -eq 'gpu') {
    if ($Action -ne 'status') { throw 'Use gpu status.' }
    Write-BwJson (Get-BwGpu)
    return
}
if ($Group -eq 'bootstrap' -and $DryRun) { Invoke-BwManager; return }
if ($Group -eq 'bootstrap') { $null = [IO.Directory]::CreateDirectory($locks) }
$deadline = [datetime]::UtcNow.AddSeconds(90)
$fileLock = $null
try {
    do {
        try {
            $fileLock = [IO.File]::Open((Join-Path $locks 'workspace.lock'),[IO.FileMode]::OpenOrCreate,
                                        [IO.FileAccess]::ReadWrite,[IO.FileShare]::None)
        } catch [IO.IOException] {
            if ([datetime]::UtcNow -gt $deadline) { throw 'Workspace busy. Retry after the active update.' }
            Start-Sleep -Milliseconds 75
        }
    } until ($fileLock)
    Invoke-BwManager
} finally {
    if ($fileLock) { $fileLock.Dispose() }
}

# Keep console input attached directly to the chat executable.
$ErrorActionPreference = 'Stop'
$profileName = $args[0]
if ($profileName -notin 'interactive','long','baseline') { throw 'Unknown Qwen4 profile' }
$root = $env:BW_ROOT
if (!$root) {
    $root = (Resolve-Path "$PSScriptRoot/../../..").Path
    if ((Split-Path $root -Leaf) -match '^S\d{2,4}$') { $root = Split-Path (Split-Path $root) }
}
$entry = if ($profileName -eq 'baseline') { 'baseline.json' } else { 'chat.json' }
$manifest = Join-Path $root "Tools/$entry"
if (!(Test-Path -LiteralPath $manifest)) { throw "Missing $manifest. See docs/workspace/DEVELOPMENT_WORKFLOW.md." }
$binary = Get-Content -Raw -LiteralPath $manifest | ConvertFrom-Json
$exe = Join-Path $root $binary.Path
if ((Get-FileHash -LiteralPath $exe).Hash -ne $binary.SHA256) { throw 'Executable hash differs from the verified build.' }
$flags = $args[1..($args.Length-1)]
if ($env:BLACKWELL_Q4_MODEL -and $flags[0] -eq '--model') { $flags[1] = $env:BLACKWELL_Q4_MODEL }
if ($flags -contains '--lazy') { throw 'Profiles load weights before prompting.' }
if ($flags -contains '--help') { & $exe @flags; exit $LASTEXITCODE }
$mutex = [Threading.Mutex]::new($false,'Local\BWQ4PrecisionGPU')
$held = $false
try {
    try {
        $held = $mutex.WaitOne(0)
        if (!$held) {
            Write-Host "Waiting for the active GPU session to finish..."
            $held = $mutex.WaitOne()
        }
    } catch [Threading.AbandonedMutexException] { $held=$true }
    Write-Host "Loading Qwen4 before chat..."
    & $exe @flags
    exit $LASTEXITCODE
} finally {
    if ($held) { $mutex.ReleaseMutex() }
    $mutex.Dispose()
}

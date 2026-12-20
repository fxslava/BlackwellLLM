# Keep console input attached directly to the chat executable.
$ErrorActionPreference = 'Stop'
$profileName = $args[0]
if ($profileName -notin 'interactive','long','baseline') { throw 'Unknown Qwen4 profile' }
$folder = if ($profileName -eq 'baseline') { 'interactive' } else { 'final' }
$exe = Join-Path $PSScriptRoot "../../out/$folder/blackwell_llm.exe"
$flags = $args[1..($args.Length-1)]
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

#requires -Version 7.2
[CmdletBinding()]
param([string]$Root=$env:BW_ROOT,[switch]$Online,[ValidateRange(1,16)][int]$Jobs=3)
$ErrorActionPreference='Stop'
$source=(Resolve-Path "$PSScriptRoot/../..").Path
$parent=Split-Path $source
$slot=Split-Path $parent -Leaf
if ($slot -match '^S\d{2,4}$' -and (Split-Path (Split-Path $parent) -Leaf) -eq 'Slots') {
    if (!$Root) { $Root=Split-Path (Split-Path $parent) }
} else {
    $slot='develop'
    if (!$Root) { $Root=$parent }
}
$Root=(Resolve-Path $Root).Path
$hash=git -C $source rev-parse HEAD
if ($LASTEXITCODE -or $hash -notmatch '^[0-9a-f]{40}$') { throw 'Cannot identify Engine' }
$changes=git -C $source status --porcelain --untracked-files=all
if ($LASTEXITCODE -or $changes) { throw 'Commit reviewed changes before building a revision-labelled executable.' }
$out=Join-Path $Root "Builds/$slot/$($hash.Substring(0,12))/Release-chat"
if (Test-Path $out) { throw "Build exists at $out. Preserve it and build in a fresh slot." }
$deps=@()
if (!$Online) {
    $deps+='-DFETCHCONTENT_FULLY_DISCONNECTED=ON'
    $deps+='-DFETCHCONTENT_UPDATES_DISCONNECTED=ON'
    foreach ($dep in 'directstorage_sdk','dr_libs','googletest','imgui','miniaudio','nlohmann_json','pocketfft','tree_sitter','tree_sitter_cpp','webview2_sdk') {
        $path=Join-Path $Root "Builds/deps/$dep-src"
        if (!(Test-Path -LiteralPath $path -PathType Container)) { throw "Missing $path. Populate the cache or use -Online." }
        $deps+="-DFETCHCONTENT_SOURCE_DIR_$($dep.ToUpperInvariant())=$($path.Replace('\','/'))"
    }
}
$env:VCToolsVersion='14.43.34808'
$env:CL_MPCount="$Jobs"
Push-Location $source
try {
    cmake --preset core-release -B $out @deps -DCMAKE_CUDA_ARCHITECTURES=120-real -DBLACKWELL_Q4_DRAFTS=ON -DBLACKWELL_QSA_RESEARCH=OFF
    if ($LASTEXITCODE) { throw 'CMake configure failed' }
    cmake --build $out --config Release --target blackwell_llm --parallel $Jobs
    if ($LASTEXITCODE) { throw 'Release build failed' }
    $binary=Join-Path $out 'src/apps/Release/blackwell_llm.exe'
    $current=git rev-parse HEAD
    $changes=git status --porcelain --untracked-files=all
    if ($LASTEXITCODE -or $hash -ne $current -or $changes) { throw 'Source changed during build. Do not install.' }
    $info=@{Engine=$hash;Path=[IO.Path]::GetRelativePath($Root,$binary);SHA256=(Get-FileHash $binary).Hash}
    $info | ConvertTo-Json | Set-Content (Join-Path $out 'chat.json')
    Write-Output "Verified build identity saved in $out/chat.json"
} finally { Pop-Location }

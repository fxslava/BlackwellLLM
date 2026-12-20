#requires -Version 7.2
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Root,
    [ValidateRange(1,9999)][int]$Count = 8,
    [switch]$DryRun
)
$ErrorActionPreference = 'Stop'
$Root = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Root)
$tool = Join-Path $Root 'Tools/bw.ps1'
$source = Join-Path $PSScriptRoot 'bw.ps1'
if (!(Test-Path -LiteralPath $source -PathType Leaf)) { throw "Missing $source" }
if (!$DryRun) {
    $null = [IO.Directory]::CreateDirectory((Split-Path $tool))
    $temp = "$tool.$([guid]::NewGuid().ToString('N')).tmp"
    [IO.File]::Copy($source,$temp)
    [IO.File]::Move($temp,$tool,$true)
    & $tool bootstrap -Root $Root -Count $Count
} else {
    & $source bootstrap -Root $Root -Count $Count -DryRun
}

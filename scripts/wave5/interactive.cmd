@echo off
setlocal
title BlackwellLLM - Qwen4 Interactive
pwsh.exe -NoProfile -File "%~dp0lease.ps1" interactive --model F:/AI/models/Qwen4-35B-A3B-NVFP4 --ctx 4096 --max-new-tokens 1024 --kv gpu --attention reference --execution gpu --prefill-mode wide --prefill-width 128 --prefill-stats %*
if errorlevel 1 pause

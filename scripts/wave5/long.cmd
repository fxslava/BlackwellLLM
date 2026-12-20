@echo off
setlocal
title BlackwellLLM - Qwen4 Long Generation
pwsh.exe -NoProfile -File "%~dp0lease.ps1" long --model F:/AI/models/Qwen4-35B-A3B-NVFP4 --ctx 1048576 --max-new-tokens 1048575 --kv ram --kv-slots 128 --residency dynamic --kv-transfer sync --attention reference --execution gpu --prefill-mode wide --prefill-width 128 --prefill-stats %*
if errorlevel 1 pause

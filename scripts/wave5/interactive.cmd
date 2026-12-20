@echo off
setlocal
title BlackwellLLM - Qwen4 Interactive
"%~dp0..\..\out\interactive\blackwell_llm.exe" --model F:/AI/models/Qwen4-35B-A3B-NVFP4 --lazy --ctx 4096 --max-new-tokens 1024 --execution gpu --prefill-mode wide --prefill-width 128 --prefill-stats %*
if errorlevel 1 pause

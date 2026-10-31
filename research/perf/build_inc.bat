@echo off
rem Build a standalone research benchmark that #includes production kernel sources
rem (needs -I src so "kernels/..." resolves).
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
set "INCLUDE=%INCLUDE%;C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2\include"
nvcc -O3 -arch=sm_120 -I "%~dp0..\..\src" -o "%~dp0%~1.exe" "%~dp0%~1.cu" || exit /b 1
echo built %~1.exe

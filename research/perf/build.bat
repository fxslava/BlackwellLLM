@echo off
rem Build the standalone research micro-benchmarks (vcvars64 for cl.exe + CUDA headers).
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
set "INCLUDE=%INCLUDE%;C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2\include"
nvcc -O3 -arch=sm_120 -o "%~dp0%~1.exe" "%~dp0%~1.cu" || exit /b 1
echo built %~1.exe

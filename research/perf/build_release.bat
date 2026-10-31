@echo off
rem Release build of a single target (vcvars64 + CUDA headers, then the x64-release preset).
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
set "INCLUDE=%INCLUDE%;C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2\include"
cmake --build --preset x64-release --target %1

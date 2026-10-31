@echo off
rem build_ssm.bat <bench-name> [path-to-alternate-ssm_kernels.cu]
rem Builds the SSM benchmark against the current tree, or against another copy of
rem ssm_kernels.cu so the two binaries' outputs can be diffed bitwise.
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
set "INCLUDE=%INCLUDE%;C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2\include"
if "%~2"=="" (
  nvcc -O3 -arch=sm_120 -I "%~dp0..\..\src" -o "%~dp0%~1.exe" "%~dp0%~1.cu" || exit /b 1
  echo built %~1.exe [current tree]
) else (
  nvcc -O3 -arch=sm_120 -I "%~dp0..\..\src" -I "%~dp0..\..\src\kernels" -DSSM_SRC=\"%~2\" -o "%~dp0%~1_alt.exe" "%~dp0%~1.cu" || exit /b 1
  echo built %~1_alt.exe [%~2]
)

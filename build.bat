@echo off
REM Build flash_attn.exe on Windows.
REM Run from "x64 Native Tools Command Prompt for VS 2022" (nvcc needs cl.exe).
REM Override the GPU arch with:  set ARCH=sm_86 && build.bat
setlocal
if "%ARCH%"=="" set ARCH=sm_89

where nvcc >nul 2>nul
if errorlevel 1 (
  echo [error] nvcc not found. Install the CUDA Toolkit and reopen the prompt.
  exit /b 1
)
where cl >nul 2>nul
if errorlevel 1 (
  echo [error] cl.exe not found. Open "x64 Native Tools Command Prompt for VS 2022" and run this again.
  exit /b 1
)

echo Building for %ARCH% ...
nvcc -O3 -std=c++17 -arch=%ARCH% -lineinfo -Xptxas -v -D_CRT_SECURE_NO_WARNINGS src\flash_attn.cu -o flash_attn.exe
if errorlevel 1 (
  echo [error] build failed
  exit /b 1
)
echo.
echo Built flash_attn.exe  (register / shared-memory usage per kernel is printed above)

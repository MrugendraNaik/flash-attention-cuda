@echo off
REM Nsight Compute profiling on Windows (equivalent of scripts/profile.sh).
REM   profile.bat                         N=4096, B=2, H=8, non-causal
REM   set N=8192 && set CAUSAL=1 && profile.bat
REM If ncu reports ERR_NVGPUCTRPERM: run this prompt as Administrator, or
REM NVIDIA Control Panel > Desktop > Enable Developer Settings, then
REM Developer > Manage GPU Performance Counters > "Allow access to the GPU performance counters to all users".
setlocal
if "%N%"=="" set N=4096
if "%B%"=="" set B=2
if "%H%"=="" set H=8
if "%CAUSAL%"=="" set CAUSAL=0
set EXTRA=
if "%CAUSAL%"=="1" set EXTRA=--causal
set TAG=N%N%_B%B%_H%H%_c%CAUSAL%
set APP=flash_attn.exe --profile --n %N% --b %B% --h %H% %EXTRA%

if not exist flash_attn.exe (
  echo [error] flash_attn.exe not found - run build.bat first
  exit /b 1
)
where ncu >nul 2>nul
if errorlevel 1 (
  echo [error] ncu not found. Add "C:\Program Files\NVIDIA Corporation\Nsight Compute <version>" to PATH.
  exit /b 1
)
if not exist profiles mkdir profiles

set M=gpu__time_duration.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,dram__bytes_read.sum,dram__bytes_write.sum,lts__t_bytes.sum,sm__throughput.avg.pct_of_peak_sustained_elapsed,sm__warps_active.avg.pct_of_peak_sustained_active,sm__maximum_warps_per_active_cycle_pct,launch__registers_per_thread,launch__shared_mem_per_block_static,launch__occupancy_limit_registers,launch__occupancy_limit_shared_mem,launch__occupancy_limit_warps,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum

echo ^>^> collecting key metrics (%TAG%)
call ncu --metrics %M% --csv --page raw --print-units base --print-kernel-base function %APP% > profiles\metrics_%TAG%.csv
if errorlevel 1 (
  echo [error] ncu failed - see profiles\metrics_%TAG%.csv. ERR_NVGPUCTRPERM means counter access is blocked, see the note at the top of this file.
  exit /b 1
)

echo ^>^> collecting full report (open in the Nsight Compute GUI)
call ncu --set full --import-source yes -o profiles\full_%TAG% -f %APP%
if not exist profiles\full_%TAG%.ncu-rep if not exist profiles\full_%TAG%.ncu-repz (
  echo [error] full report was not created - read the ncu messages above
  exit /b 1
)

python scripts\ncu_report.py profiles\metrics_%TAG%.csv > profiles\summary_%TAG%.md
type profiles\summary_%TAG%.md
echo.
echo ^>^> wrote profiles\summary_%TAG%.md and the full report:
dir /b profiles\full_%TAG%.ncu-rep*

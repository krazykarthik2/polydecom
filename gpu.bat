@echo off
REM ===================================================================
REM Intel oneAPI + Raylib + Eigen hybrid compile script (SYCL enabled)
REM Author: Karthik
REM ===================================================================

REM --- Setup Intel oneAPI environment (ensures SYCL + libs visible) ---
call "C:\Program Files (x86)\Intel\oneAPI\setvars.bat" --force >nul 2>&1

REM --- Paths ---
set VS2017=C:\Program Files (x86)\Microsoft Visual Studio\2017\BuildTools\VC\Tools\MSVC\14.16.27023
set SDK10=C:\Program Files (x86)\Windows Kits\10
set ONEAPI=C:\Program Files (x86)\Intel\oneAPI\compiler\2025.3
set EIGEN=..\..\eigen-5.0.0
set RAYLIB=C:\raylib

REM --- Compile ---
"%ONEAPI%\bin\icx.exe" -fsycl -std=c++17 /EHsc ^
  /I "%ONEAPI%\lib\clang\21\include" ^
  /I "%VS2017%\include" ^
  /I "%SDK10%\Include\10.0.26100.0\ucrt" ^
  /I "%SDK10%\Include\10.0.26100.0\um" ^
  /I "%SDK10%\Include\10.0.26100.0\shared" ^
  /I "%EIGEN%" ^
  /I "%RAYLIB%\include" ^
  %* ^
  /link ^
  /LIBPATH:"%VS2017%\lib\x64" ^
  /LIBPATH:"%SDK10%\Lib\10.0.26100.0\ucrt\x64" ^
  /LIBPATH:"%SDK10%\Lib\10.0.26100.0\um\x64" ^
  /LIBPATH:"%RAYLIB%\lib" ^
  raylib.lib ^
  legacy_stdio_definitions.lib 
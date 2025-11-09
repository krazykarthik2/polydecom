@echo off
REM Usage: compile.bat <basename>
REM Builds <basename>.cpp into <basename>.exe using the same flags as before
IF "%~1"=="" (
	echo Usage: %~nx0 ^<basename^>
	echo Example: %~nx0 kan
	exit /b 1
)

set BASENAME=%~1
g++ "%BASENAME%.cpp" -o "%BASENAME%.exe" -I "..\..\eigen-5.0.0" -I "C:\raylib\include" -L "C:\raylib\lib" -lraylib -lopengl32 -lgdi32 -lwinmm -g
@echo off
chcp 65001 >nul
cd /d "%~dp0.."
set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
if "%~1"=="" (
  echo Drag a video file - ComfyUI must be running - onto this file.
  echo.
  pause
  exit /b
)
%PY% fix_drops.py "%~1" --dry-run
echo.
echo This is the list of repairs. Close this window to stop, or
pause
%PY% fix_drops.py "%~1"
echo.
pause

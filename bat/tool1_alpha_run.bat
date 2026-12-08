@echo off
chcp 65001 >nul
cd /d "%~dp0.."
set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
if "%~1"=="" (
  echo Drag a FOLDER of alpha .mov files - ComfyUI must be running - onto this file.
  echo.
  pause
  exit /b
)
%PY% run_all.py "%~1"
echo.
pause

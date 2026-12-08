@echo off
chcp 65001 >nul
cd /d "%~dp0.."
set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
if "%~1"=="" (
  echo Drag the edited video file - ComfyUI must be running - onto this file.
  echo.
  pause
  exit /b
)
%PY% batch_fix.py "%~1" --workflow comfy_api_1.json
echo.
pause

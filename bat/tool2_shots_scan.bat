@echo off
chcp 65001 >nul
cd /d "%~dp0.."
set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
if "%~1"=="" (
  echo Drag the edited video file onto this file.
  echo.
  pause
  exit /b
)
%PY% scan_shots.py "%~1"
echo.
pause

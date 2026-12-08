@echo off
chcp 65001 >nul
cd /d "%~dp0.."
set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
if "%~1"=="" (
  echo Drag a video file or a folder of videos onto this file.
  echo.
  pause
  exit /b
)
%PY% scan_drops.py "%~1" --report "%~dp1%~n1_drops.csv"
echo.
pause

@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  if exist "C:\ProjectFiles\.venv\Scripts\python.exe" (
    set "PY=C:\ProjectFiles\.venv\Scripts\python.exe"
  ) else (
    py -3.14 -m venv .venv
    if errorlevel 1 (echo Python 3.14 unavailable. & pause & exit /b 1)
    set "PY=.venv\Scripts\python.exe"
  )
) else (set "PY=.venv\Scripts\python.exe")
"%PY%" -m pip install -r requirements.txt
if errorlevel 1 (pause & exit /b 1)
"%PY%" scripts\pipeline.py
if errorlevel 1 (echo Pipeline FAILED. Check traceback and runs folder. & pause & exit /b 1)
echo Complete. Outputs in publication folder.
pause

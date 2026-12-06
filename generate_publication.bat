@echo off
setlocal
cd /d "%~dp0"
if exist "C:\ProjectFiles\.venv\Scripts\python.exe" (
 set "PY=C:\ProjectFiles\.venv\Scripts\python.exe"
) else (set "PY=.venv\Scripts\python.exe")
"%PY%" -m pip install -r requirements.txt
if errorlevel 1 (pause & exit /b 1)
"%PY%" scripts\pipeline.py publish
if errorlevel 1 (echo Generate materials FAILED. Run experiments first. & pause & exit /b 1)
pause

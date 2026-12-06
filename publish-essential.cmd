@echo off
setlocal EnableExtensions
cd /d "%~dp0"

echo ============================================================
echo  HYDROGEN EMS - SELECTIVE RESEARCH RELEASE TO GITHUB
echo ============================================================
echo.

where git >nul 2>&1
if errorlevel 1 (echo ERROR: Git is not installed or available in PATH.& exit /b 1)
if not exist "README.md" (echo ERROR: Put README.md beside this script.& exit /b 1)
if not exist "FROZEN_SHA256.json" (echo ERROR: Run inside hybrid_microgrid_ems project root.& exit /b 1)
if not exist "data\external\public_monthly_sales.csv" (echo ERROR: Source dataset missing.& exit /b 1)
if not exist "data\external\shageluk_nsrdb_polar_2019.csv" (echo ERROR: Solar resource dataset missing.& exit /b 1)

echo IMPORTANT: The ZIP's LICENSE says ownership clearance is pending.
echo Check permission to publish the scientific source, figures, and
 echo third-party datasets, including NSRDB usage/redistribution terms.
set /p APPROVED="I confirm that public release/redistribution rights are cleared (type YES): "
if /I not "%APPROVED%"=="YES" (echo Not published. Resolve rights clearance before pushing.& exit /b 1)

if not exist ".git" (
  git init -b main
  if errorlevel 1 exit /b 1
)
git remote get-url origin >nul 2>&1
if errorlevel 1 (
  git remote add origin https://github.com/ogatech4real/hybrid_microgrid_ems.git
  if errorlevel 1 exit /b 1
)

echo.
echo Confirm that the following origin points to YOUR intended repository:
git remote get-url origin
set /p TARGET_OK="If correct, type YES: "
if /I not "%TARGET_OK%"=="YES" (echo Aborted; no push.& exit /b 1)

REM Only the approved publication/reproducibility material is staged.
REM NEVER replace the following with 'git add .'
git add -- README.md .gitignore LICENSE FROZEN_SHA256.json SCIENTIFIC_SOURCE_SHA256.json
if errorlevel 1 goto :failed
git add -- requirements.txt requirements-win314-reference.txt requirements-linux-audit.txt
if errorlevel 1 goto :failed
git add -- src scripts evidence/original_24h
if errorlevel 1 goto :failed
git add -- data/p4
if errorlevel 1 goto :failed
git add -- data/external/public_monthly_sales.csv data/external/public_monthly_sales.md data/external/public_monthly_sales.json data/external/public_monthly_sales.yml data/external/shageluk_nsrdb_polar_2019.csv
if errorlevel 1 goto :failed
git add -- publication/figures/*.png publication/tables/*.csv
if errorlevel 1 goto :failed

echo.
echo STAGED FILES (verify before publishing):
git diff --cached --name-only
REM Preserve CRLF and archived evidence bytes; do not rewrite files for whitespace checks.

echo.
set /p PUSH_OK="If the staged file list is correct, type PUBLISH: "
if not "%PUSH_OK%"=="PUBLISH" (echo Aborted. Staged files remain local; nothing pushed.& exit /b 1)

git diff --cached --quiet
if errorlevel 1 (
  git commit -m "Publish hydrogen EMS research baseline, evidence and figures"
  if errorlevel 1 (echo ERROR: Commit failed; configure git user.name and user.email.& exit /b 1)
) else (
  echo No new tracked changes to commit.
)
git branch -M main
if errorlevel 1 goto :failed
git push -u origin main
if errorlevel 1 goto :failed

echo.
echo SUCCESS: https://github.com/ogatech4real/hybrid_microgrid_ems
exit /b 0

:failed
echo ERROR: Command failed; no forced push was attempted.
exit /b 1

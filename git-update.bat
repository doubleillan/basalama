@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul
set "PYTHONUTF8=1"

python "%~dp0scripts\git_update.py" %*
set "EXIT_CODE=%ERRORLEVEL%"

if "%EXIT_CODE%" NEQ "0" (
    echo [git-update] Failed with exit code %EXIT_CODE%.
)

echo %CMDCMDLINE% | find /i "/c" >nul
if "%ERRORLEVEL%"=="0" (
    if "%BASALAMA_NO_PAUSE%"=="" pause
)
exit /b %EXIT_CODE%

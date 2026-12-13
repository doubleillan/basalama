@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul
set "PYTHONUTF8=1"

python "%~dp0basalama_app.py" %*
set "EXIT_CODE=%ERRORLEVEL%"

if "%EXIT_CODE%" NEQ "0" (
    echo [basalama-gui] Exited with code %EXIT_CODE%.
    if "%BASALAMA_NO_PAUSE%"=="" pause
)
exit /b %EXIT_CODE%

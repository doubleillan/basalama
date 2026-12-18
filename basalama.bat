@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul
set "PYTHONUTF8=1"
set "BASALAMA_PYTHON=python"
if exist "%~dp0.venv\Scripts\python.exe" set "BASALAMA_PYTHON=%~dp0.venv\Scripts\python.exe"

if "%~1"=="" goto gui
"%BASALAMA_PYTHON%" "%~dp0basalama.py" %*
exit /b %ERRORLEVEL%

:gui
"%BASALAMA_PYTHON%" "%~dp0basalama_app.py"
set "EXIT_CODE=%ERRORLEVEL%"
if not "%EXIT_CODE%"=="0" (
    echo [basalama] Exited with code %EXIT_CODE%.
    if "%BASALAMA_NO_PAUSE%"=="" pause
)
exit /b %EXIT_CODE%

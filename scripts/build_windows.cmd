@echo off
setlocal
cd /d "%~dp0\.."

set "BUILD_DIR=%~1"
if "%BUILD_DIR%"=="" set "BUILD_DIR=build\qwen4exp-release"

set "MODELS=%~2"
if "%MODELS%"=="" set "MODELS=qwen4exp"

set "CUDA_ARCH=%~3"
if "%CUDA_ARCH%"=="" set "CUDA_ARCH=120"

set "VCVARS="
if exist "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" (
    set "VCVARS=C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
    set "NINJA_DIR=C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja"
) else if exist "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" (
    set "VCVARS=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
    set "NINJA_DIR=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja"
)

if "%VCVARS%"=="" (
    echo [ERROR] Visual Studio 2022 vcvars64.bat not found.
    exit /b 1
)

call "%VCVARS%" >nul || exit /b 1
if exist "%NINJA_DIR%" set "PATH=%NINJA_DIR%;%PATH%"

cmake -S . -B "%BUILD_DIR%" -G Ninja -DBASALT_MODELS=%MODELS% -DBUILD_TESTING=OFF -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=%CUDA_ARCH% || exit /b 1
cmake --build "%BUILD_DIR%" --target basalt -j 8 || exit /b 1
echo [OK] Build complete: bin\basalt.exe
exit /b 0

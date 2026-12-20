@echo off
setlocal
cd /d "%~dp0\.."

set "MODELS=qwen4exp"
set "CUDA_ARCH=120"
set "JOBS=8"
set "BUILD_DIR="
set "TARGETS=basalt basalt-probe basalt-bench basalt-vision"

:parse_args
if "%~1"=="" goto :args_done
if /i "%~1"=="all" (
    set "MODELS=all"
    shift
    goto :parse_args
)
if /i "%~1"=="--models" (
    set "MODELS=%~2"
    shift
    shift
    goto :parse_args
)
if /i "%~1"=="--arch" (
    set "CUDA_ARCH=%~2"
    shift
    shift
    goto :parse_args
)
if /i "%~1"=="--jobs" (
    set "JOBS=%~2"
    shift
    shift
    goto :parse_args
)
if /i "%~1"=="--build-dir" (
    set "BUILD_DIR=%~2"
    shift
    shift
    goto :parse_args
)
if /i "%~1"=="--target" (
    set "TARGETS=%~2"
    shift
    shift
    goto :parse_args
)
if /i "%~1"=="--help" goto :usage
if /i "%~1"=="-h" goto :usage
echo [ERROR] Unknown option: %~1
goto :usage

:args_done
if "%BUILD_DIR%"=="" set "BUILD_DIR=build\%MODELS:+= -%-release"
set "MODELS_CMAKE=%MODELS:,=;%"
set "MODELS_CMAKE=%MODELS_CMAKE:+=;%"

echo [basalama-build] Models=%MODELS_CMAKE%  CUDA_ARCH=%CUDA_ARCH%  Jobs=%JOBS%  BuildDir=%BUILD_DIR%
echo [basalama-build] Targets=%TARGETS%

:: 1. Locate Visual Studio C++ toolchain via vswhere.exe (prefer full VS IDE, fallback to BuildTools)
set "VS_INSTALL="
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" goto :skip_vswhere
for /f "usebackq delims=" %%i in (`"%VSWHERE%" -latest -prerelease -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VS_INSTALL=%%i"
if not "%VS_INSTALL%"=="" goto :skip_vswhere
for /f "usebackq delims=" %%i in (`"%VSWHERE%" -latest -prerelease -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VS_INSTALL=%%i"
if not "%VS_INSTALL%"=="" goto :skip_vswhere
for /f "usebackq delims=" %%i in (`"%VSWHERE%" -latest -prerelease -products * -property installationPath`) do if exist "%%i\VC\Auxiliary\Build\vcvars64.bat" set "VS_INSTALL=%%i"
:skip_vswhere

set "VCVARS="
if not "%VS_INSTALL%"=="" if exist "%VS_INSTALL%\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=%VS_INSTALL%\VC\Auxiliary\Build\vcvars64.bat"
if not "%VCVARS%"=="" goto :got_vcvars
if exist "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
if not "%VCVARS%"=="" goto :got_vcvars
if exist "C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat"
if not "%VCVARS%"=="" goto :got_vcvars
if exist "C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat"
if not "%VCVARS%"=="" goto :got_vcvars
if exist "C:\Program Files\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=C:\Program Files\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
if not "%VCVARS%"=="" goto :got_vcvars
if exist "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"

:got_vcvars
if not "%VCVARS%"=="" goto :init_vs
echo [ERROR] Visual Studio 2022+ C++ x64 build tools (vcvars64.bat) not found.
echo         Install Visual Studio 2022 Community or Build Tools with "Desktop development with C++".
exit /b 1

:init_vs
call "%VCVARS%" >nul
if errorlevel 1 (
    echo [ERROR] Failed to initialize Visual Studio environment.
    exit /b 1
)

:: 2. Add bundled VS Ninja / CMake to PATH if present
if "%VS_INSTALL%"=="" goto :check_tools
set "VS_NINJA=%VS_INSTALL%\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja"
set "VS_CMAKE=%VS_INSTALL%\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin"
if exist "%VS_NINJA%" set "PATH=%VS_NINJA%;%PATH%"
if exist "%VS_CMAKE%" set "PATH=%VS_CMAKE%;%PATH%"

:check_tools
where cmake >nul 2>&1
if errorlevel 1 (
    echo [ERROR] cmake not found on PATH. Install CMake 3.24+ or VS CMake tools.
    exit /b 1
)
where ninja >nul 2>&1
if errorlevel 1 (
    echo [ERROR] ninja not found on PATH. Install Ninja or VS CMake tools.
    exit /b 1
)
where nvcc >nul 2>&1
if not errorlevel 1 goto :run_cmake
if not "%CUDA_PATH%"=="" if exist "%CUDA_PATH%\bin\nvcc.exe" set "PATH=%CUDA_PATH%\bin;%PATH%"
where nvcc >nul 2>&1
if errorlevel 1 (
    echo [ERROR] nvcc (CUDA Toolkit 13.0+) not found. Install CUDA Toolkit 13.0+ and ensure CUDA_PATH is set.
    exit /b 1
)

:run_cmake
cmake -S . -B "%BUILD_DIR%" -G Ninja ^
    "-DBASALT_MODELS=%MODELS_CMAKE%" ^
    -DBUILD_TESTING=OFF ^
    -DCMAKE_BUILD_TYPE=Release ^
    -DCMAKE_CUDA_ARCHITECTURES=%CUDA_ARCH%
if errorlevel 1 exit /b 1

cmake --build "%BUILD_DIR%" --target %TARGETS% -j %JOBS%
if errorlevel 1 exit /b 1

:: Bundle required CUDA runtime DLLs beside bin\basalt.exe for portable deployment across PCs
if not "%CUDA_PATH%"=="" (
    for %%D in ("%CUDA_PATH%\bin\x64" "%CUDA_PATH%\bin") do (
        if exist "%%~D\cublas64_*.dll" (
            copy /y "%%~D\cublas64_*.dll" "bin\" >nul 2>&1
            copy /y "%%~D\cublasLt64_*.dll" "bin\" >nul 2>&1
            copy /y "%%~D\cudart64_*.dll" "bin\" >nul 2>&1
        )
    )
)

echo.
echo [OK] Build complete. Generated executables in bin\:
dir /b bin\*.exe 2>nul
exit /b 0

:usage
echo Usage: build.bat [all] [--models LIST] [--arch 120^|121] [--jobs N] [--build-dir DIR] [--target "basalt ..."]
echo Examples:
echo   build.bat                       Build qwen4exp + tools into bin\
echo   build.bat all                   Build all built-in models + tools into bin\
echo   build.bat --target basalt       Build only bin\basalt.exe
exit /b 1

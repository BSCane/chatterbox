@echo off
REM ---------------------------------------------------------------------------
REM One-click device-optimized setup for the Chatterbox Chinese GUI.
REM
REM Creates a self-contained virtual environment (.venv) inside the project and
REM runs the full install flow (hardware detection, mirror testing, PyTorch
REM CUDA/CPU install, chatterbox + mic deps, model pre-download) so the GUI
REM starts fully configured for the current device.
REM
REM Usage:  setup.bat [/debug]
REM   /debug   Enable KEY2VOICE_DEBUG=1 for verbose setup logging.
REM ---------------------------------------------------------------------------

setlocal EnableExtensions

set "PROJECT_DIR=%~dp0"
set "VENV_DIR=%PROJECT_DIR%.venv"

if /i "%~1"=="/debug" (
    set "KEY2VOICE_DEBUG=1"
)

where python >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Python not found in PATH.
    echo         Install Python 3.10 or newer first, then run this script again.
    exit /b 1
)

echo [INFO] Project : %PROJECT_DIR%
echo [INFO] Python  :
python --version

if not exist "%VENV_DIR%\Scripts\python.exe" (
    echo [INFO] Creating virtual environment in "%VENV_DIR%" ...
    python -m venv "%VENV_DIR%"
    if errorlevel 1 (
        echo [ERROR] Failed to create the virtual environment.
        exit /b 1
    )
) else (
    echo [INFO] Virtual environment already exists, skipping creation.
)

echo [INFO] Upgrading pip ...
"%VENV_DIR%\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 (
    echo [ERROR] pip upgrade failed.
    exit /b 1
)

echo [INFO] Running device-optimized setup ...
cd /d "%PROJECT_DIR%"
"%VENV_DIR%\Scripts\python.exe" setup_env.py
if errorlevel 1 (
    echo [ERROR] Setup failed. Review the messages above.
    exit /b 1
)

echo.
echo [OK] Setup complete. Launch the GUI with run.bat
endlocal

@echo off
REM ---------------------------------------------------------------------------
REM One-click setup for the Chatterbox Chinese GUI.
REM
REM Creates a self-contained virtual environment (.venv) inside the project and
REM installs the core Python dependencies into it. The whole app then runs
REM without conda; all downloaded models/caches are kept inside the project.
REM
REM Usage:  setup.bat
REM ---------------------------------------------------------------------------

setlocal EnableExtensions

set "PROJECT_DIR=%~dp0"
set "VENV_DIR=%PROJECT_DIR%.venv"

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

echo [INFO] Installing core + mic dependencies (pip install -e .[mic]) ...
"%VENV_DIR%\Scripts\python.exe" -m pip install -e "%PROJECT_DIR%[mic]"
if errorlevel 1 (
    echo [ERROR] Dependency installation failed.
    exit /b 1
)

echo.
echo [OK] Setup complete. Launch the GUI with run.bat
endlocal

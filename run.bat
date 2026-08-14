@echo off
REM ---------------------------------------------------------------------------
REM Launch the Chatterbox Chinese GUI with the self-contained venv.
REM
REM Usage:  run.bat [/debug]
REM   /debug   Enable KEY2VOICE_DEBUG=1 for verbose cache-redirect logging.
REM ---------------------------------------------------------------------------

setlocal EnableExtensions

set "PROJECT_DIR=%~dp0"
set "VENV_DIR=%PROJECT_DIR%.venv"

if /i "%~1"=="/debug" (
    set "KEY2VOICE_DEBUG=1"
)

if not exist "%VENV_DIR%\Scripts\python.exe" (
    echo [ERROR] Virtual environment not found.
    echo         Run setup.bat first.
    exit /b 1
)

cd /d "%PROJECT_DIR%"
"%VENV_DIR%\Scripts\python.exe" gui_app.py
endlocal

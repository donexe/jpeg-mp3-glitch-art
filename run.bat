@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\pythonw.exe" (
    echo .venv не найден. Сначала запустите setup.bat
    pause
    exit /b 1
)

start "" ".venv\Scripts\pythonw.exe" "app.py"

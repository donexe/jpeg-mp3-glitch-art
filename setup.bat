@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set NONSTOP=%~1

echo ============================================
echo  MP3 Glitch - установка
echo ============================================
echo.

set PY=
where py >nul 2>nul
if not errorlevel 1 set PY=py -3.11
if not defined PY (
    where python >nul 2>nul
    if not errorlevel 1 set PY=python
)
if not defined PY (
    echo [!] Python не найден в PATH.
    echo     Установите Python 3.11+ с python.org, включив "Add to PATH".
    goto :fail
)

echo [1/3] Проверяю .venv ...
if not exist ".venv\Scripts\python.exe" (
    %PY% -m venv .venv
    if errorlevel 1 (
        echo [!] Не удалось создать .venv
        goto :fail
    )
) else (
    echo       уже существует, использую его
)

echo [2/3] Проверяю зависимости ...
".venv\Scripts\python.exe" -c "import numpy, PIL" >nul 2>nul
if not errorlevel 1 (
    echo       numpy и pillow уже стоят, сеть не нужна
    goto :deps_ok
)

echo       не хватает пакетов, ставлю из requirements.txt ...
".venv\Scripts\python.exe" -m pip install --upgrade pip --quiet --disable-pip-version-check
".venv\Scripts\python.exe" -m pip install -r requirements.txt --quiet --disable-pip-version-check
if errorlevel 1 (
    echo.
    echo [!] Не удалось поставить зависимости ^(нет сети или PyPI недоступен^).
    echo     Проверьте интернет и запустите setup.bat ещё раз.
    goto :fail
)
:deps_ok

echo [3/3] Проверяю ffmpeg ...
".venv\Scripts\python.exe" -c "from mp3glitch import ffmpeg; p = ffmpeg.find_ffmpeg(); print('      ffmpeg:', p or 'НЕ НАЙДЕН'); print('      libmp3lame:', ffmpeg.has_mp3lame(p) if p else False)"
if errorlevel 1 (
    echo [!] Проверка зависимостей не прошла
    goto :fail
)

echo.
echo Готово. Запускайте run.bat
if not defined NONSTOP pause
exit /b 0

:fail
if not defined NONSTOP pause
exit /b 1

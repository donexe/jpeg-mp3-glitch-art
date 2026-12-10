#!/usr/bin/env bash
# Установка для Linux/macOS: python3 -m venv + зависимости, без глобальных пакетов.
set -euo pipefail
cd "$(dirname "$0")"

echo "============================================"
echo " JPEG ↔ MP3 Glitch — установка"
echo "============================================"
echo

PY=""
for candidate in python3.12 python3.11 python3; do
    if command -v "$candidate" >/dev/null 2>&1; then
        PY="$candidate"
        break
    fi
done

if [ -z "$PY" ]; then
    echo "[!] Python 3.11+ не найден. Установите python3 и повторите."
    exit 1
fi
echo "[1/3] Python: $($PY --version 2>&1)"

if [ -d ".venv" ] && [ -x ".venv/bin/python" ]; then
    echo "[2/3] .venv уже существует"
else
    echo "[2/3] Создаю .venv ..."
    "$PY" -m venv .venv
fi

if .venv/bin/python -c "import numpy, PIL" >/dev/null 2>&1; then
    echo "      numpy и pillow уже стоят, сеть не нужна"
else
    echo "      ставлю зависимости ..."
    .venv/bin/python -m pip install --upgrade pip --quiet --disable-pip-version-check
    .venv/bin/python -m pip install -r requirements.txt --quiet --disable-pip-version-check
fi

echo "[3/3] Проверяю ffmpeg ..."
.venv/bin/python - <<'PYEOF'
from mp3glitch import ffmpeg
path = ffmpeg.find_ffmpeg()
print("      ffmpeg:", path or "НЕ НАЙДЕН")
print("      libmp3lame:", ffmpeg.has_mp3lame(path) if path else False)
PYEOF

echo
echo "Готово. Запускайте ./run.sh"

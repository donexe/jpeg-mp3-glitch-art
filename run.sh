#!/usr/bin/env bash
# Запуск приложения (Linux/macOS).
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -x ".venv/bin/python" ]; then
    echo ".venv не найден. Сначала запустите ./setup.sh"
    exit 1
fi

exec .venv/bin/python app.py

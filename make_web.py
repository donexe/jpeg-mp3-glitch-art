"""Собирает статический сайт веб-версии в `web/site/`.

Сайт — это те же исходники движка (params.py, engine.py) плюс браузерные
модули из `web/` (воркер, интерфейс, адаптер ffmpeg). Скрипт один раз
раскладывает всё в одну папку, которую можно открыть как обычную статику
или отдать GitHub Pages.

Запуск:  python make_web.py
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WEB = ROOT / "web"
OUT = WEB / "site"

STATIC = [
    "index.html", "style.css", "app.js", "controls.js", "config.js",
    "worker.js", "favicon.png", "fonts",
]
# Файлы, которые заменяются браузерными версиями или заменяют их.
ENGINE_FILES = ["__init__.py", "params.py", "presets.py", "engine.py"]
OVERLAYS = ["ffmpeg.py", "glitchapp.py"]   # лежат в web/, становятся частью пакета


def build() -> Path:
    # папку не сносим целиком: на Windows её может держать локальный сервер,
    # который как раз отдаёт сайт. Перезаписываем файлы по месту.
    OUT.mkdir(parents=True, exist_ok=True)

    for name in STATIC:
        src = WEB / name
        dst = OUT / name
        if src.is_dir():
            shutil.copytree(src, dst, dirs_exist_ok=True)
        elif src.is_file():
            shutil.copy2(src, dst)
        else:
            raise SystemExit(f"нет файла для сборки сайта: {src}")

    pkg = OUT / "mp3glitch"
    pkg.mkdir(exist_ok=True)
    for name in ENGINE_FILES:
        shutil.copy2(ROOT / "mp3glitch" / name, pkg / name)
    for name in OVERLAYS:
        shutil.copy2(WEB / name, pkg / name)

    # GitHub Pages не должен прогонять файлы через Jekyll
    (OUT / ".nojekyll").write_text("", encoding="utf-8")

    # контроль: интерфейс ссылается на ручки, которые есть в Params
    size = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file())
    print(f"сайт собран: {OUT}")
    print(f"файлов: {sum(1 for p in OUT.rglob('*') if p.is_file())}, "
          f"вес: {size / 1024:.0f} КБ")
    return OUT


if __name__ == "__main__":
    build()
    sys.exit(0)

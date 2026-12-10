"""Пользовательские пресеты: сохранение и загрузка в .json рядом с прогой.

Пресет — это снимок всех параметров (`Params`) в человекочитаемом JSON.
Файлы лежат в папке `presets/` рядом с приложением (рядом с exe в сборке),
чтобы пользователю не пришлось искать их по диску.

Формат файла:
    {
      "format": "mp3glitch-preset",
      "version": 1,
      "name": "Мой пресет",
      "created": "2026-12-10T16:00:00",
      "params": { ...все поля Params... }
    }

Загрузчик терпим к чужим файлам: понимает и обёрнутый формат, и «плоский»
словарь параметров, игнорирует незнакомые ключи и прогоняет результат через
`Params.validated()`, поэтому битый/старый файл не ломает приложение.
"""
from __future__ import annotations

import datetime
import json
import re
from dataclasses import fields
from pathlib import Path

from .ffmpeg import app_dir
from .params import Params

PRESET_FORMAT = "mp3glitch-preset"
PRESET_VERSION = 1

_PARAM_FIELDS = frozenset(f.name for f in fields(Params))

# Имена, которые Windows не даёт использовать как имена файлов.
_RESERVED = {"CON", "PRN", "AUX", "NUL",
             *(f"COM{i}" for i in range(1, 10)),
             *(f"LPT{i}" for i in range(1, 10))}


def presets_dir() -> Path:
    """Папка с пресетами рядом с приложением (создаётся при сохранении)."""
    return app_dir() / "presets"


def _safe_name(name: str) -> str:
    """Превращает название пресета в безопасное имя файла."""
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name)
    cleaned = re.sub(r"\s+", " ", cleaned).strip().strip(".")
    if not cleaned:
        cleaned = "preset"
    if cleaned.split(".")[0].upper() in _RESERVED:
        cleaned = "_" + cleaned
    return cleaned[:120]


def preset_path(name: str, directory: Path | None = None) -> Path:
    """Полный путь к файлу пресета по его названию."""
    base = Path(directory) if directory is not None else presets_dir()
    return base / f"{_safe_name(name)}.json"


def save_preset(name: str, params: Params | dict,
                directory: Path | None = None) -> Path:
    """Сохраняет параметры в .json и возвращает путь к файлу (перезаписывает)."""
    base = Path(directory) if directory is not None else presets_dir()
    base.mkdir(parents=True, exist_ok=True)

    data = params.to_dict() if isinstance(params, Params) else dict(params)
    data = {k: v for k, v in data.items() if k in _PARAM_FIELDS}

    payload = {
        "format": PRESET_FORMAT,
        "version": PRESET_VERSION,
        "name": name,
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "params": data,
    }
    path = preset_path(name, base)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                    encoding="utf-8")
    return path


def list_presets(directory: Path | None = None) -> list[tuple[str, Path]]:
    """Список (название, путь) всех .json-пресетов, по названию."""
    base = Path(directory) if directory is not None else presets_dir()
    if not base.is_dir():
        return []
    items: list[tuple[str, Path]] = []
    for path in base.glob("*.json"):
        name = path.stem
        try:
            meta = json.loads(path.read_text("utf-8"))
            if isinstance(meta, dict) and isinstance(meta.get("name"), str):
                name = meta["name"] or path.stem
        except (OSError, ValueError):
            pass
        items.append((name, path))
    items.sort(key=lambda pair: pair[0].lower())
    return items


def load_preset(path: str | Path) -> Params:
    """Читает .json и возвращает проверенные параметры."""
    raw_text = Path(path).read_text("utf-8")
    meta = json.loads(raw_text)

    if isinstance(meta, dict) and isinstance(meta.get("params"), dict):
        raw = meta["params"]
    elif isinstance(meta, dict):
        raw = meta
    else:
        raise ValueError("файл пресета не содержит параметров")

    merged = {**Params().to_dict(),
              **{k: v for k, v in raw.items() if k in _PARAM_FIELDS}}
    return Params(**merged).validated()

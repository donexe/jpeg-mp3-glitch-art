"""Мост между сайтом и движком mp3glitch. Живёт внутри Pyodide.

Интерфейс не трогает numpy напрямую: он получает описание ручек и пресетов
(`info`), отдаёт воркеру параметры для превью (`preview`) и полного кадра
(`export`). Картинка передаётся файлами в файловой системе Pyodide:

    /work/input         байты исходного изображения (как выбрал пользователь)
    /work/original.bin  превью-кадр RGBA — то, что видно до обработки
    /work/result.bin    результат: RGBA для превью или готовый JPEG для экспорта

Формат пресетов здесь не живёт: пользовательские пресеты сайт хранит сам
(в браузере) и шлёт сюда уже словарём параметров `Params`.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from . import __version__, engine
from .params import (LAYOUTS, MODES, PRESETS, RGB_ROUTE_LABELS, SAMPLE_RATES,
                     SUBSAMPLINGS, Params, allowed_bitrates)

WORK = Path("/work")
INPUT = WORK / "input"
ORIGINAL = WORK / "original.bin"
PREVIEW = WORK / "preview.bin"
META = WORK / "meta.json"
RESULT = WORK / "result.bin"


def _work() -> None:
    WORK.mkdir(parents=True, exist_ok=True)


def _params(spec_json: str) -> Params:
    spec = json.loads(spec_json)
    merged = {**Params().to_dict(), **spec}
    return Params(**merged).validated()


def _source_size(path: Path) -> tuple[int, int]:
    """Размер кадра с учётом EXIF-поворота — без полного декодирования."""
    try:
        with Image.open(path) as im:
            w, h = im.size
            try:
                orientation = int(im.getexif().get(274, 1))
            except Exception:
                orientation = 1
        if orientation in (5, 6, 7, 8):
            return h, w
        return w, h
    except Exception:
        return 0, 0


# ------------------------------------------------------------------- описание
def info() -> str:
    """Всё, что интерфейсу нужно знать о движке: версия, пресеты, таблицы."""
    return json.dumps({
        "version": __version__,
        "defaults": Params().to_dict(),
        "presets": PRESETS,
        "modes": MODES,
        "layouts": LAYOUTS,
        "routes": RGB_ROUTE_LABELS,
        "sampleRates": list(SAMPLE_RATES),
        "subsamplings": {str(k): v for k, v in SUBSAMPLINGS.items()},
        "bitrates": {str(sr): list(allowed_bitrates(sr)) for sr in SAMPLE_RATES},
    }, ensure_ascii=False)


# ------------------------------------------------------------------- загрузка
def prepare(max_side: int) -> str:
    """Готовит превью-кадр из /work/input.

    Превью считается на уменьшенной копии (как в настольной версии), поэтому
    кадр режется один раз здесь; экспорт потом декодирует исходник заново.
    """
    _work()
    rgb = engine.load_image(INPUT, max_side=int(max_side))
    h, w = rgb.shape[:2]
    PREVIEW.write_bytes(np.ascontiguousarray(rgb).tobytes())
    rgba = np.empty((h, w, 4), np.uint8)
    rgba[..., :3] = rgb
    rgba[..., 3] = 255
    ORIGINAL.write_bytes(np.ascontiguousarray(rgba).tobytes())
    full_w, full_h = _source_size(INPUT)
    META.write_text(json.dumps({"w": w, "h": h,
                                "fullW": full_w, "fullH": full_h}), "utf-8")
    return json.dumps({"w": w, "h": h, "fullW": full_w, "fullH": full_h,
                       "bytes": rgba.size})


def _preview_rgb() -> np.ndarray:
    meta = json.loads(META.read_text("utf-8"))
    w, h = int(meta["w"]), int(meta["h"])
    buf = np.frombuffer(PREVIEW.read_bytes(), dtype=np.uint8)
    return buf.reshape(h, w, 3).copy()


# --------------------------------------------------------------------- превью
def preview(spec_json: str) -> str:
    """Прогоняет превью-кадр через движок и кладёт RGBA в /work/result.bin.

    Финальный JPEG здесь не кодируется — на превью видны сами пиксели после
    mp3-цикла, как и в настольной версии. Качество JPEG работает при экспорте.
    """
    _work()
    params = _params(spec_json)
    rgb = _preview_rgb()
    t0 = time.perf_counter()
    out, warns, stats = engine.run_pipeline(rgb, params)
    ms = round((time.perf_counter() - t0) * 1000)
    h, w = out.shape[:2]
    rgba = np.empty((h, w, 4), np.uint8)
    rgba[..., :3] = out
    rgba[..., 3] = 255
    RESULT.write_bytes(np.ascontiguousarray(rgba).tobytes())
    return json.dumps({
        "w": w, "h": h, "ms": ms, "bytes": int(rgba.size),
        "warns": warns,
        "mp3Bytes": int(stats.get("mp3_bytes", 0)),
        "delta": round(float(stats.get("mean_delta", 0.0)), 2),
        "kind": "rgba",
    }, ensure_ascii=False)


# --------------------------------------------------------------------- экспорт
def export(spec_json: str) -> str:
    """Полный кадр: исходник целиком → mp3-цикл → финальный JPEG."""
    _work()
    params = _params(spec_json)
    rgb = engine.load_image(INPUT)
    t0 = time.perf_counter()
    out, warns, stats = engine.run_pipeline(rgb, params)
    data = engine.encode_jpeg(out, params)
    ms = round((time.perf_counter() - t0) * 1000)
    RESULT.write_bytes(data)
    h, w = out.shape[:2]
    return json.dumps({
        "w": w, "h": h, "ms": ms, "bytes": len(data),
        "warns": warns,
        "mp3Bytes": int(stats.get("mp3_bytes", 0)),
        "delta": round(float(stats.get("mean_delta", 0.0)), 2),
        "kind": "jpeg",
    }, ensure_ascii=False)

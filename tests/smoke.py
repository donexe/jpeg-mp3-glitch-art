"""Дымовой тест: гоняет все пресеты через движок.

Запуск: python tests/smoke.py
Возвращает ненулевой код, если хоть один пресет сломался.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Консоль Windows-раннера по умолчанию в cp1251: без этого кириллица
# в названиях пресетов роняет печать с UnicodeEncodeError.
for stream in (sys.stdout, sys.stderr):
    try:
        stream.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass

from mp3glitch import engine, ffmpeg, presets as preset_store  # noqa: E402
from mp3glitch.params import LAYOUTS, PRESETS, Params  # noqa: E402


def test_image() -> np.ndarray:
    """Синтетическая картинка: градиенты + контуры, без внешних файлов."""
    h, w = 160, 240
    yy, xx = np.mgrid[0:h, 0:w]
    r = (xx * 255 // (w - 1)).astype(np.uint8)
    g = (yy * 255 // (h - 1)).astype(np.uint8)
    b = ((np.sin(xx / 9.0) * 0.5 + 0.5) * 255).astype(np.uint8)
    return np.dstack([r, g, b])


def main() -> int:
    exe = ffmpeg.find_ffmpeg()
    if not exe:
        print("FAIL: ffmpeg не найден")
        return 1
    if not ffmpeg.has_mp3lame(exe):
        print("FAIL: в ffmpeg нет libmp3lame")
        return 1

    rgb = test_image()
    fails = 0
    for name, kw in PRESETS.items():
        params = Params(**{**Params().to_dict(), **kw}).validated()
        try:
            out, warns, stats = engine.run_pipeline(rgb, params)
        except Exception as exc:  # noqa: BLE001
            print(f"FAIL {name}: {type(exc).__name__}: {exc}")
            fails += 1
            continue
        if out.shape != rgb.shape:
            print(f"FAIL {name}: форма {out.shape} вместо {rgb.shape}")
            fails += 1
        elif stats.get("mean_delta", 0) < 0.4:
            print(f"FAIL {name}: артефакт не появился (delta "
                  f"{stats.get('mean_delta', 0):.2f})")
            fails += 1
        else:
            print(f"ok   {name:14s} delta {stats['mean_delta']:5.1f}  "
                  f"mp3 {stats['mp3_bytes'] // 1024} КБ")

    # JPEG-энкодер на шумном кадре (регресс: broken data stream)
    params = Params(jpeg_quality=95).validated()
    noisy = np.random.default_rng(0).integers(0, 256, (300, 300, 3),
                                              dtype=np.uint8)
    try:
        data = engine.encode_jpeg(noisy, params)
        back = engine.decode_jpeg_rgb(data)
        assert back.shape == noisy.shape
        print(f"ok   jpeg q95 на шуме: {len(data) // 1024} КБ")
    except Exception as exc:  # noqa: BLE001
        print(f"FAIL jpeg: {type(exc).__name__}: {exc}")
        fails += 1

    # раскладки: каждая перестановка обязана быть обратимой байт в байт,
    # иначе кадр «вернётся» не туда, и это будет тихая порча, а не эффект
    try:
        rng = np.random.default_rng(3)
        bad = []
        for layout in LAYOUTS:
            for (h, w) in ((7, 11), (16, 9)):
                src = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
                p = Params(layout=layout, block_side=30.0,
                           skew_step=12.0).validated()
                routes = (p.route_r, p.route_g, p.route_b)
                flat, shape = engine.to_stream_bytes(src, layout,
                                                     p.block_side,
                                                     p.skew_step, routes)
                back = engine.from_stream_bytes(flat, layout, shape,
                                                p.block_side, p.skew_step,
                                                routes)
                if back.shape != src.shape or not np.array_equal(back, src):
                    bad.append(f"{layout} {h}x{w}")
        if bad:
            print(f"FAIL раскладки необратимы: {', '.join(bad)}")
            fails += 1
        else:
            print(f"ok   раскладки: все {len(LAYOUTS)} обратимы")
    except Exception as exc:  # noqa: BLE001
        print(f"FAIL раскладки: {type(exc).__name__}: {exc}")
        fails += 1

    # пользовательские пресеты: сохранение/список/загрузка (.json)
    try:
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            src = Params(**{**Params().to_dict(),
                            **PRESETS["Мрамор"]}).validated()
            path = preset_store.save_preset("Тест", src, directory=tmp)
            listed = preset_store.list_presets(tmp)
            restored = preset_store.load_preset(path)
            assert [n for n, _ in listed] == ["Тест"], listed
            assert (restored.bitrate == src.bitrate
                    and restored.layout == src.layout
                    and restored.mode == src.mode)
            # плоский словарь и незнакомые ключи не должны ломать загрузку
            flat = Path(tmp) / "flat.json"
            flat.write_text('{"bitrate": 128, "bogus": 1}', encoding="utf-8")
            assert preset_store.load_preset(flat).bitrate == 128
            print("ok   пресеты: сохранение/список/загрузка .json")
    except Exception as exc:  # noqa: BLE001
        print(f"FAIL пресеты: {type(exc).__name__}: {exc}")
        fails += 1

    print(f"\nFAILS: {fails}")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
"""Генерирует assets/icon.ico — иконку приложения и релиза.

Рисуется кодом, без внешних картинок: тёмный скруглённый квадрат и три
цветные полосы со сдвигом — тот самый срыв строк, который и делает проект.
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

OUT = Path(__file__).resolve().parent / "assets" / "icon.ico"
SIZES = (16, 24, 32, 48, 64, 128, 256)
BASE = 256
BG = (15, 17, 22, 255)
PLATE = (23, 26, 33, 255)
ROW_R = (255, 92, 92, 255)
ROW_G = (86, 214, 160, 255)
ROW_B = (91, 157, 255, 255)
ROW_W = (233, 236, 242, 255)


def build(size: int = BASE) -> Image.Image:
    s = size
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)

    # фон: скруглённый квадрат с тонкой рамкой
    pad = round(s * 0.055)
    radius = round(s * 0.22)
    d.rounded_rectangle((pad, pad, s - 1 - pad, s - 1 - pad), radius=radius,
                        fill=BG, outline=PLATE, width=max(1, round(s * 0.012)))

    # три полосы со сдвигом: R уезжает влево, B вправо — срыв строк
    bar_h = round(s * 0.13)
    gap = round(s * 0.085)
    dy = round(s * 0.015)
    # разная длина у каждой полосы читается даже в 16 px
    spans = ((0.13, 0.70), (0.22, 0.82), (0.33, 0.92))
    colors = (ROW_R, ROW_G, ROW_B)
    for i, color in enumerate(colors):
        x0 = round(s * spans[i][0])
        x1 = round(s * spans[i][1])
        y0 = round(s * 0.22) + i * (bar_h + gap)
        y1 = y0 + bar_h
        d.rounded_rectangle((x0, y0 + dy, x1, y1 + dy),
                            radius=bar_h // 2, fill=color)
        inset = max(1, round(bar_h * 0.33))
        d.rounded_rectangle((x0, y0 + dy + inset, x1, y1 + dy - inset),
                            radius=bar_h // 3, fill=ROW_W)

    # нижняя линия-развёртка: намёк на сбой синхронизации
    d.rectangle((round(s * 0.20), round(s * 0.80), round(s * 0.80),
                 round(s * 0.815)), fill=ROW_B)
    return img


def main() -> int:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    master = build(BASE)
    # Pillow сам масштабирует базовую картинку во все указанные размеры
    master.save(OUT, format="ICO", sizes=[(n, n) for n in SIZES])
    png = OUT.with_suffix(".png")
    master.save(png)

    with Image.open(OUT) as check:
        # перебираем кадры, чтобы убедиться, что внутри все размеры
        got = set()
        for i in range(getattr(check, "n_frames", 1)):
            check.seek(i)
            got.add(check.size)
    print(f"иконка: {OUT} ({OUT.stat().st_size} байт), "
          f"размеры: {sorted(n for n, _ in got)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
"""Собирает docs/fx.png: до/после для каждого механизма.

Картинка в README должна показывать, что именно делает каждый блок регуляторов,
а не только пресеты. Один и тот же кадр, одна и та же настройка базы, отличается
только один эффект.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.stdout.reconfigure(encoding="utf-8")

from PIL import Image, ImageDraw, ImageFont

from mp3glitch import engine
from mp3glitch.params import Params

OUT = Path("docs")
OUT.mkdir(exist_ok=True)
src = Path("image.jpg")
if not src.exists():
    src = Path(r"C:\Windows\Web\Wallpaper\ThemeC\img28.jpg")

# База: нейтральная настройка, чтобы было видно вклад именно эффекта.
BASE = dict(bitrate=96, sample_rate=44100, layout="planar", jpeg_quality=92,
            jpeg_subsampling=0)

CASES = [
    ("Оригинал", {}),
    ("Раскладка: змейка", dict(bitrate=24, layout="snake")),
    ("Раскладка: Morton", dict(bitrate=16, layout="morton", block_side=20.0)),
    ("Раскладка: косой", dict(bitrate=24, layout="skew", skew_step=12.0)),
    ("Чётности", dict(bitrate=24, layout="parity")),
    ("Три маршрута", dict(bitrate=16, layout="rgb_routes", route_r="morton",
                          route_g="snake", route_b="skew", skew_step=14.0,
                          block_side=18.0)),
    ("Двойной обход", dict(bitrate=24, layout="snake",
                           layout_alt="columns", passes=2, jpeg_quality=90)),
    ("Форманта вверх", dict(fx_formant=55.0)),
    ("Эквалайзер «V»", dict(eq_60=12.0, eq_170=-8.0, eq_400=-10.0,
                            eq_1000=-6.0, eq_3000=12.0, eq_8000=10.0)),
    ("Сатурация", dict(fx_saturator=65.0)),
    ("Фазовое стекло", dict(fx_phase_glass=100.0)),
    ("Слепок", dict(fx_snapshot=100.0)),
    ("Биения", dict(fx_bin_shift=100.0)),
    ("Гранулы", dict(fx_grain_loop=55.0, fx_grain_size=192.0)),
    ("Неровный ход", dict(fx_transport=100.0)),
    ("Складки", dict(fx_wavefold=40.0)),
    ("Магнит", dict(fx_hysteresis=100.0)),
    ("Вокодер", dict(fx_vocoder=100.0, channels=2)),
    ("Отражение", dict(fx_convolution=100.0)),
    ("Лестница (Haar)", dict(fx_haar=85.0)),
    ("Битовые этажи", dict(fx_bitfloor=100.0)),
    ("Предсказатель", dict(fx_predict=100.0, fx_predict_leak=96.0)),
    ("Фейзер", dict(fx_phaser=85.0, fx_phaser_rate=25.0)),
    ("Реверб + форманта", dict(fx_reverb=100.0, fx_reverb_size=100.0,
                               fx_formant=45.0)),
]

rgb = engine.load_image(str(src), max_side=300)

font = None
for cand in (r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\arial.ttf"):
    try:
        font = ImageFont.truetype(cand, 13)
        break
    except OSError:
        continue

tiles = []
for name, kw in CASES:
    if not kw:
        tiles.append((name, Image.fromarray(rgb)))
        continue
    p = Params(**{**Params().to_dict(), **BASE, **kw}).validated()
    out, _warns, stats = engine.run_pipeline(rgb, p)
    print(f"{name:20s} Δ {stats['mean_delta']:5.1f}", flush=True)
    tiles.append((name, Image.fromarray(out)))

cw, ch = tiles[0][1].size
cols = 6
rows = (len(tiles) + cols - 1) // cols
pad, lh = 8, 22
sheet = Image.new("RGB", (cw * cols + pad * (cols + 1),
                          (ch + lh) * rows + pad * (rows + 1)), (15, 17, 22))
d = ImageDraw.Draw(sheet)
for i, (name, im) in enumerate(tiles):
    x = pad + (i % cols) * (cw + pad)
    y = pad + (i // cols) * (ch + lh + pad)
    d.text((x + 2, y + 4), name, fill=(232, 236, 242), font=font)
    sheet.paste(im, (x, y + lh))
sheet.save(OUT / "fx.png", optimize=True)
print("saved", OUT / "fx.png", sheet.size)

"""Собирает превью-сетку всех пресетов для README."""
import sys
from pathlib import Path
from PIL import Image, ImageDraw
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mp3glitch.params import Params, PRESETS
from mp3glitch import engine

OUT = Path("docs")
OUT.mkdir(exist_ok=True)
# картинка, на которой собираются примеры для README (лежит в корне проекта)
src = Path("image.jpg")
if not src.exists():
    src = r"C:\Windows\Web\Wallpaper\ThemeC\img28.jpg"
rgb = engine.load_image(str(src), max_side=380)

from PIL import ImageFont

font = None
for candidate in (r"C:\Windows\Fonts\segoeui.ttf",
                  r"C:\Windows\Fonts\arial.ttf",
                  r"C:\Windows\Fonts\Verdana.ttf"):
    try:
        font = ImageFont.truetype(candidate, 15)
        break
    except OSError:
        continue

tiles = []
for name, kw in PRESETS.items():
    p = Params(**{**Params().to_dict(), **kw}).validated()
    out, warns, stats = engine.run_pipeline(rgb, p)
    tiles.append((name, Image.fromarray(out)))

cw, ch = tiles[0][1].size
cols = 4
rows = (len(tiles) + cols - 1) // cols
pad, label_h = 10, 26
sheet = Image.new("RGB",
                 (cw * cols + pad * (cols + 1),
                  (ch + label_h) * rows + pad * (rows + 1)),
                 (15, 17, 22))
d = ImageDraw.Draw(sheet)
for i, (name, im) in enumerate(tiles):
    x = pad + (i % cols) * (cw + pad)
    y = pad + (i // cols) * (ch + label_h + pad)
    d.text((x + 2, y + 5), name, fill=(232, 236, 242), font=font)
    sheet.paste(im, (x, y + label_h))
sheet.save(OUT / "presets.jpg", quality=90, subsampling=0, optimize=True)
print("saved", OUT / "presets.jpg", sheet.size)
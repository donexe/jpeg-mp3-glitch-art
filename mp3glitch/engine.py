"""Ядро: пиксели → PCM → MP3 → PCM → пиксели.

Вся обработка идёт над аудиопотоком до кодека — «педалборда» перед mp3.
Никакой пост-обработки поверх картинки: если нужно наложить что-то ещё,
это делается отдельно, в графическом редакторе.

Порядок важен: изображение декодируется один раз, MP3-цикл не перемешивается
с лишними JPEG-перекодированиями, финальный JPEG пишется ровно один раз
(или N раз, если явно заданы повторные JPEG-проходы).
"""
from __future__ import annotations

import contextlib
import io
import os
import threading
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from . import ffmpeg
from .params import Params, SWAP_LAYOUTS, allowed_bitrates, frame_samples

INT16_MAX = 32767
_STDERR_LOCK = threading.Lock()


class Cancelled(RuntimeError):
    pass


# ------------------------------------------------------------------ вход ---
def load_image(path: str | Path, max_side: int = 0) -> np.ndarray:
    """Читает файл в uint8 RGB, применяя EXIF-поворот и убирая альфу."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        if max_side and max(im.size) > max_side:
            im = im.copy()
            im.thumbnail((max_side, max_side), Image.LANCZOS)
        if im.mode in ("RGBA", "LA", "P"):
            im = im.convert("RGBA")
            bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
            im = Image.alpha_composite(bg, im)
        im = im.convert("RGB")
        arr = np.array(im, dtype=np.uint8)
    if not arr.flags.c_contiguous:
        arr = np.ascontiguousarray(arr)
    return arr


# --------------------------------------------------------------- раскладка ---
def _snake_index(h: int, w: int) -> np.ndarray:
    """Змейка: чётные строки слева-направо, нечётные — справа-налево.

    Соседние сэмплы в потоке остаются соседями по картинке, но направление
    меняется через строку — и на границе строк вместо скачка на всю ширину
    получается стык «конец-в-конец». Кадровые границы mp3 начинают резать
    строки с разных сторон, поэтому потёк идёт навстречу сам себе.
    """
    rows = np.arange(h, dtype=np.intp)[:, None] * w
    xs = np.arange(w, dtype=np.intp)[None, :]
    xs = np.where(np.arange(h)[:, None] % 2 == 0, xs, w - 1 - xs)
    return (rows + xs).reshape(-1)


def _skew_index(h: int, w: int, step_pct: float) -> np.ndarray:
    """Косой обход: строка y начинается со столбца k·y по модулю ширины.

    k берётся в процентах ширины, поэтому на превью и на полном кадре
    наклон получается одинаковый. Вертикали в такой раскладке перестают
    быть вертикалями в потоке: одна колонка картинки размазывается по
    всему потоку, а кадровые границы mp3 идут по диагонали.
    """
    k = max(0, int(round(w * step_pct / 100.0)))
    if k == 0:
        return np.arange(h * w, dtype=np.intp)
    rows = np.arange(h, dtype=np.intp)[:, None] * w
    shift = (k * np.arange(h, dtype=np.intp))[:, None] % w
    src = (np.arange(w, dtype=np.intp)[None, :] + shift) % w
    return (rows + src).reshape(-1)


def _morton_index(h: int, w: int, tile: int) -> np.ndarray:
    """Morton / Z-порядок: кадр делится на квадранты, они читаются вглубь.

    Не «строка за строкой», а TL → TR → BL → BR на каждом уровне. В итоге
    соседи в потоке — это соседи по квадратику, а не по горизонтали: mp3
    тратит биты на маленькую область и выжимает её как целое, а далёкие
    области получают разные бюджеты. Рекурсия останавливается на плитке
    `tile` пикселей — внутри неё порядок обычный.
    """
    tile = max(1, tile)
    chunks: list[np.ndarray] = []
    stack = [(0, 0, h, w)]
    while stack:
        y0, x0, hh, ww = stack.pop()
        if hh <= tile or ww <= tile:
            ys = np.arange(y0, y0 + hh, dtype=np.intp)[:, None] * w
            xs = np.arange(x0, x0 + ww, dtype=np.intp)[None, :]
            chunks.append((ys + xs).reshape(-1))
            continue
        htop = (hh + 1) // 2
        hbot = hh - htop
        wtop = (ww + 1) // 2
        wbot = ww - wtop
        # в стек кладём в обратном порядке, чтобы первым вышел левый верх
        if hbot and wbot:
            stack.append((y0 + htop, x0 + wtop, hbot, wbot))   # BR
        if hbot:
            stack.append((y0 + htop, x0, hbot, wtop))          # BL
        if wbot:
            stack.append((y0, x0 + wtop, htop, wbot))          # TR
        stack.append((y0, x0, htop, wtop))                     # TL
    return np.concatenate(chunks)


def _parity_index(h: int, w: int) -> np.ndarray:
    """Разделение чётностей: сначала «белые» клетки, потом «чёрные».

    Соседние сэмплы потока отстоят на два пикселя по горизонтали и по
    вертикали. Горизонтальная частота содержимого удваивается — кодек
    видит вдвое более высокие частоты и срезает их, а на выходе картинка
    распадается на шахматную сетку с полосой Найквиста.
    """
    idx = np.arange(h * w, dtype=np.int32).reshape(h, w)
    even = ((np.arange(h, dtype=np.int32)[:, None]
             + np.arange(w, dtype=np.int32)[None, :]) % 2 == 0)
    return np.concatenate([idx[even], idx[~even]])


def _route_index(route: str, h: int, w: int, block_side: float,
                 skew_step: float) -> np.ndarray | None:
    """Порядок обхода одного слоя (h·w пикселей) для маршрута канала."""
    if route in ("interleaved", "planar"):
        return None                     # обычный построчный порядок
    if route == "columns":
        return np.ascontiguousarray(
            np.arange(h * w, dtype=np.int32).reshape(h, w).T).reshape(-1)
    if route == "snake":
        return _snake_index(h, w).astype(np.int32)
    if route == "skew":
        return _skew_index(h, w, skew_step).astype(np.int32)
    if route == "morton":
        side = max(2, int(round(w * block_side / 100.0)))
        return _morton_index(h, w, side).astype(np.int32)
    if route == "parity":
        return _parity_index(h, w)
    return None


def to_stream_bytes(rgb: np.ndarray, layout: str,
                    block_side: float = 6.0, skew_step: float = 4.0,
                    routes: tuple[str, str, str] = ("interleaved", "snake",
                                                    "skew")
                    ) -> tuple[np.ndarray, tuple]:
    """Переводит H×W×3 в плоскую последовательность байт заданным обходом.

    Все обходы — перестановки пикселей, поэтому любой из них обратим:
    обратная операция разбрасывает байты по своим местам, а не «примерно
    похоже». Только `blocks` дополняет кадр до кратности плитке, и это
    учтено в дескрипторе `shape`.
    """
    h, w, c = rgb.shape
    if layout == "planar":
        flat = np.ascontiguousarray(rgb.transpose(2, 0, 1)).reshape(-1)
        return flat, ("planar", h, w, c)
    if layout == "columns":
        flat = np.ascontiguousarray(rgb.transpose(1, 0, 2)).reshape(-1)
        return flat, ("columns", h, w, c)
    if layout == "blocks":
        side = max(2, int(round(w * block_side / 100.0)))
        ph = -(-h // side) * side
        pw = -(-w // side) * side
        padded = np.zeros((ph, pw, c), np.uint8)
        padded[:h, :w] = rgb
        # (ряды плиток, side, столбцы плиток, side, c) → плитки подряд
        tiled = padded.reshape(ph // side, side, pw // side, side, c)
        tiled = tiled.transpose(0, 2, 1, 3, 4)
        return tiled.reshape(-1), ("blocks", h, w, c, side, ph, pw)
    if layout == "rgb_routes":
        planes = []
        for ci, route in enumerate(routes):
            plane = np.ascontiguousarray(rgb[..., ci]).reshape(-1)
            idx = _route_index(route, h, w, block_side, skew_step)
            planes.append(plane if idx is None else plane[idx])
        return np.concatenate(planes), ("rgb_routes", h, w, c) + tuple(routes)

    if layout == "snake":
        idx = _snake_index(h, w)
    elif layout == "skew":
        idx = _skew_index(h, w, skew_step)
    elif layout == "morton":
        side = max(2, int(round(w * block_side / 100.0)))
        idx = _morton_index(h, w, side)
    elif layout == "parity":
        idx = _parity_index(h, w).astype(np.intp)
    else:
        return rgb.reshape(-1), ("row", h, w, c)
    return rgb.reshape(-1, c)[idx].reshape(-1), (layout, h, w, c)


def from_stream_bytes(flat: np.ndarray, layout: str, shape: tuple,
                      block_side: float = 6.0, skew_step: float = 4.0,
                      routes: tuple[str, str, str] = ("interleaved", "snake",
                                                      "skew")
                      ) -> np.ndarray:
    """Обратная операция к to_stream_bytes: байты → H×W×3."""
    if layout == "planar":
        _, h, w, c = shape
        return flat.reshape(c, h, w).transpose(1, 2, 0)
    if layout == "columns":
        _, h, w, c = shape
        return flat.reshape(w, h, c).transpose(1, 0, 2)
    if layout == "blocks":
        _, oh, ow, c, side, ph, pw = shape
        tiled = flat.reshape(ph // side, pw // side, side, side, c)
        padded = tiled.transpose(0, 2, 1, 3, 4).reshape(ph, pw, c)
        return padded[:oh, :ow]
    if layout == "rgb_routes":
        _, h, w, c = shape[:4]
        n = h * w
        out = np.empty((h, w, c), np.uint8)
        for ci, route in enumerate(routes):
            part = flat[ci * n:(ci + 1) * n]
            idx = _route_index(route, h, w, block_side, skew_step)
            plane = out[..., ci].reshape(-1)
            if idx is None:
                plane[:] = part
            else:
                plane[idx] = part
        return out

    h, w, c = shape[1], shape[2], shape[3]
    pixels = flat.reshape(-1, c)
    if layout == "snake":
        idx = _snake_index(h, w)
    elif layout == "skew":
        idx = _skew_index(h, w, skew_step)
    elif layout == "morton":
        side = max(2, int(round(w * block_side / 100.0)))
        idx = _morton_index(h, w, side)
    elif layout == "parity":
        idx = _parity_index(h, w).astype(np.intp)
    else:
        return flat.reshape(h, w, c)
    out = np.empty((h * w, c), np.uint8)
    out[idx] = pixels
    return out.reshape(h, w, c)


# ----------------------------------------------------------- пиксели ↔ PCM ---
def bytes_to_pcm(flat: np.ndarray, params: Params) -> np.ndarray:
    """uint8-поток → int16 PCM нужной кратности по каналам."""
    if params.mode == "raw16":
        n = flat.size
        align = 2 * params.channels
        if n % align:
            flat = np.concatenate([flat, np.zeros(align - n % align, np.uint8)])
        pcm = flat.view("<i2").astype(np.int16, copy=True)
        return pcm

    gain = params.gain
    samples = flat.astype(np.float32)
    samples -= 128.0
    samples *= 256.0 * gain
    pcm = np.rint(samples).astype(np.int16)
    if params.channels > 1 and pcm.size % params.channels:
        # добиваем до целого стерео-кадра нулём (тишина ⇒ 128 после декода)
        pcm = np.concatenate([pcm, np.zeros(params.channels - pcm.size % params.channels, np.int16)])
    return pcm


def pcm_to_bytes(pcm: np.ndarray, flat_len: int, params: Params) -> np.ndarray:
    """int16 PCM → uint8-поток ровно flat_len байт."""
    if params.mode == "raw16":
        raw = pcm[: (flat_len + 1) // 2].astype("<i2", copy=False).view(np.uint8)
        if raw.size < flat_len:
            raw = np.concatenate([raw, np.zeros(flat_len - raw.size, np.uint8)])
        return raw[:flat_len]

    values = pcm[:flat_len].astype(np.float32)
    values /= 256.0 * params.gain
    values += 128.0
    np.rint(values, out=values)
    np.clip(values, 0, 255, out=values)
    return values.astype(np.uint8)


# ---------------------------------------------------------------- MP3-цикл ---
def _encode(mp3_path: Path, pcm: np.ndarray, params: Params) -> int:
    """Кодирует PCM в mp3. Возвращает дописанное число сэмплов тишины.

    Очень короткий поток (десятки миллисекунд) не переживает mp3: кодек
    выбрасывает кадр целиком. Поэтому недостающее дополняется тишиной, а
    хвост потом отрезается по длине входа — на картинку это не влияет,
    потому что изображения всегда дают поток длиной в сотни тысяч сэмплов.
    """
    frame = frame_samples(params.sample_rate)
    min_frames = 8
    needed = frame * min_frames * params.channels
    pad = 0
    data = pcm
    if pcm.size < needed:
        pad = needed - pcm.size
        pad += (-pad) % params.channels
        data = np.concatenate([pcm, np.zeros(pad, np.int16)])

    args = [
        "-y", "-f", "s16le", "-ar", str(params.sample_rate),
        "-ac", str(params.channels), "-i", "pipe:0",
        "-map", "0:a:0", "-c:a", "libmp3lame",
    ]
    if params.vbr:
        args += ["-q:a", str(params.vbr_quality)]
    else:
        args += ["-b:a", f"{params.bitrate}k"]
    args += ["-write_xing", "1", str(mp3_path)]
    ffmpeg.run_bytes(args, data.astype("<i2", copy=False).tobytes())
    return pad


def _decode(mp3_path: Path, params: Params) -> tuple[np.ndarray, str | None]:
    warning = None
    raw = ffmpeg.run_bytes([
        "-i", str(mp3_path), "-map", "0:a:0",
        "-f", "s16le", "-ac", str(params.channels), "pipe:1",
    ])
    if len(raw) % 2:
        raw = raw[: len(raw) - 1]
        warning = "декодер вернул неполный сэмпл"
    return np.frombuffer(raw, dtype="<i2").copy(), warning


def _trim_stream(mp3_path: Path, fraction: float) -> None:
    """Обрезает хвост сжатого потока: провоцирует обрыв/консилмент декодера."""
    if fraction <= 0:
        return
    size = mp3_path.stat().st_size
    keep = max(0, int(size * (1.0 - fraction)))
    with open(mp3_path, "r+b") as f:
        f.truncate(keep)


def _fit_length(pcm: np.ndarray, expected: int) -> tuple[np.ndarray, str | None]:
    if pcm.size == expected:
        return pcm, None
    msg = f"длина PCM {pcm.size} вместо {expected} — выровнено"
    if pcm.size > expected:
        return pcm[:expected], msg
    out = np.zeros(expected, np.int16)
    out[: pcm.size] = pcm
    return out, msg


# ------------------------------------------------------------ цвет до кодека ---
def posterize(rgb: np.ndarray, levels: int, dither: float,
              seed: int = 1234) -> np.ndarray:
    """Сводит канал к нескольким уровням; дизеринг разбивает ступени в зерно."""
    if levels < 2:
        return rgb
    step = 256.0 / levels
    src = rgb.astype(np.float32)
    if dither > 0:
        rng = np.random.default_rng(seed)
        src = src + rng.uniform(-0.5, 0.5, src.shape) * (dither / 100.0) * step
    out = np.floor(src / step) * step
    np.clip(out, 0, 255, out=out)
    return out.astype(np.uint8)


def crush_bits(rgb: np.ndarray, bits: int) -> np.ndarray:
    """Грубая лестница уровней: биткруш без дизеринга."""
    if bits >= 8:
        return rgb
    shift = 8 - max(1, bits)
    out = ((rgb >> shift) << shift).astype(np.uint8)
    # расширяем обратно, чтобы картинка не стала тёмной
    return (out | (out >> shift)).astype(np.uint8)


# ------------------------------------------------------- аудио-эффекты до кодека ---
def _delay_line(frames: np.ndarray, params: Params, sr: int) -> np.ndarray:
    """Многократное эхо с затуханием по обратной связи (векторизовано)."""
    d = max(1, int(sr * params.fx_delay_time / 1000.0))
    level = params.fx_delay / 100.0
    fb = params.fx_delay_feedback / 100.0
    n = frames.shape[0]
    out = frames.copy()
    for i in range(1, 17):
        k = d * i
        if k >= n:
            break
        w = level * (fb ** (i - 1))
        if w <= 1e-4:
            break
        out[k:] += frames[: n - k] * w
    return out


def _reverb(frames: np.ndarray, params: Params, sr: int,
            seed: int = 1234) -> np.ndarray:
    """Диффузный реверб: набор случайных отражений + лёгкое размытие."""
    amount = params.fx_reverb / 100.0
    size = params.fx_reverb_size / 100.0
    n, ch = frames.shape
    rng = np.random.default_rng(seed)
    # длина хвоста: от ~15 мс до ~260 мс в зависимости от размера
    hi = max(int(sr * 0.016), int(sr * (0.016 + 0.24 * size)))
    delays = np.unique(rng.integers(int(sr * 0.006), hi + 1, size=24))
    wet = np.zeros_like(frames)
    # Суммарное усиление отражений нормируется на 1: иначе при 24 отражениях
    # сигнал складывается сам с собой и кадр просто вымывается в белое.
    weights = np.array([0.72 ** j for j in range(len(delays))], np.float32)
    norm = float(weights.sum()) or 1.0
    for j, dly in enumerate(delays):
        if dly >= n:
            continue
        g = amount * weights[j] / norm
        wet[dly:] += frames[: n - dly] * g
    # возвращаем уровень «мокрого» к уровню сухого — тогда эффект только
    # размывает, а не задирает яркость
    wet_peak = float(np.percentile(np.abs(wet), 99.5))
    dry_peak = float(np.percentile(np.abs(frames), 99.5))
    if wet_peak > 1e-6 and dry_peak > 1e-6:
        wet *= min(4.0, dry_peak / wet_peak)
    # размытие хвоста, чтобы это был реверб, а не отдельные щелчки
    k = max(8, int(sr * 0.004))
    kernel = np.ones(k, dtype=np.float32) / k
    for c in range(ch):
        wet[:, c] = np.convolve(wet[:, c], kernel, mode="same")
    return frames + wet


def _equalizer(frames: np.ndarray, params: Params, sr: int) -> np.ndarray:
    """6-полосный эквалайзер на FFT: усиление в дБ на каждой полосе.

    Полосы заданы «музыкально» (60, 170, 400, 1к, 3к, 8к Гц). Кривая
    усиления интерполируется по логарифму частоты и умножается на спектр —
    так получается плавный тембр без щелчков и без разрывов между полосами.
    """
    gains = np.array([params.eq_60, params.eq_170, params.eq_400,
                      params.eq_1000, params.eq_3000, params.eq_8000],
                     dtype=np.float32)
    if not np.any(np.abs(gains) > 0.01):
        return frames
    centers = np.array([60.0, 170.0, 400.0, 1000.0, 3000.0, 8000.0])
    n = frames.shape[0]
    spec = np.fft.rfft(frames, axis=0)
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    # усиление в дБ → по логарифмической оси частот
    with np.errstate(divide="ignore"):
        log_f = np.log2(freqs + 1.0)
        log_c = np.log2(centers)
    curve_db = np.interp(log_f, log_c, gains, left=gains[0], right=gains[-1])
    boost = np.power(10.0, curve_db / 20.0).astype(np.float32)
    spec *= boost[:, None]
    return np.fft.irfft(spec, n=n, axis=0).astype(np.float32)


def _compressor(frames: np.ndarray, params: Params) -> np.ndarray:
    """Простой компрессор: тихое подтягивает, громкое прижимает.

    Порог задан в процентах от пика, сила — глубина, с которой сигнал выше
    порога прижимается к нему. В картинке это выравнивает контраст и
    «вытягивает» детали в тенях.
    """
    strength = params.fx_comp / 100.0
    thr = max(0.02, params.fx_comp_threshold / 100.0) * 0.9
    # мягкое ограничение через tanh-подобную кривую, взвешенное по силе
    head = max(1e-4, 1.0 - thr)
    excess = np.maximum(np.abs(frames) - thr, 0.0)
    compressed = np.sign(frames) * (thr + head * np.tanh(excess / head))
    return frames * (1.0 - strength) + compressed * strength


def _saturator(frames: np.ndarray, params: Params) -> np.ndarray:
    """Асимметричная сатурация — «тёплый» перегруз вместо жёсткого клиппинга.

    В отличие от дисторшна, кривая здесь не симметрична: к сигналу добавляется
    постоянное смещение, ограничение срабатывает по-разному для плюса и минуса.
    Отсюда чётные гармоники — в звуке это «лампа», в картинке цвет густеет,
    а тени и света получают разный характер вместо одинакового перегруза.
    """
    amount = params.fx_saturator / 100.0
    if amount <= 0:
        return frames
    # нормируем по фактическому пику сигнала: тогда кривая только меняет
    # форму, но не задирает уровень — иначе кадр просто вымывается в белое
    peak = float(np.percentile(np.abs(frames), 99.5))
    if peak < 1e-5:
        return frames
    drive = 1.0 + amount * 11.0
    bias = 0.25 * amount

    def curve(x: np.ndarray) -> np.ndarray:
        return np.tanh(x / peak * drive + bias) - np.tanh(bias)

    # масштаб подбираем так, чтобы точка «пик» осталась на месте
    scale = peak / max(float(curve(np.array([peak], np.float32))[0]), 1e-6)
    shaped = curve(frames) * scale
    return frames * (1.0 - amount) + shaped * amount


def _formant_shift(frames: np.ndarray, params: Params, sr: int,
                   row_len: int = 0) -> np.ndarray:
    """Сдвиг формант — спектральной оболочки сигнала, без смены длины.

    Если питч растягивает сигнал во времени (и картинка начинает двоиться),
    то форманта двигает сами частоты: содержимое спектра переезжает по оси
    частот, а позиция сэмплов остаётся на месте. Для картинки это значит, что
    масштаб деталей меняется «внутри» цвета, а геометрия кадра не трогается.

    Спектр считается ПОСТРОЧНО (row_len — длина строки потока в сэмплах).
    Это принципиально: если взять FFT по всему потоку, сдвиг спектра
    перепутает фазы между строками и кадр рассыплется в горизонтальную
    гребёнку. Построчный FFT сохраняет каждую строку на своём месте.

    ±100 % — сдвиг оболочки на октаву: вверх «сушит» и оголяет зерно кодека,
    вниз «увлажняет» и размазывает цветовые переходы.
    """
    amount = params.fx_formant / 100.0
    if abs(amount) < 0.01:
        return frames
    ratio = 2.0 ** amount
    n, ch = frames.shape
    span = row_len if 1 < row_len <= n else n
    rows = n // span
    usable = rows * span
    if rows < 1:
        return frames

    body = frames[:usable].reshape(rows, span, ch)
    spec = np.fft.rfft(body, axis=1)
    mag = np.abs(spec)
    phase = np.angle(spec)

    idx = np.arange(mag.shape[1], dtype=np.float64)
    src = idx / ratio
    warped = _interp_axis1(mag, src)
    # постоянную составляющую оставляем как была, иначе кадр «всплывёт»
    warped[:, 0, :] = mag[:, 0, :]
    out = np.fft.irfft(warped * np.exp(1j * phase), n=span, axis=1)

    result = frames.copy()
    result[:usable] = out.astype(np.float32).reshape(usable, ch)
    return result


def _interp_axis1(data: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """Линейная интерполяция 3D-массива (строки, частоты, каналы) по оси 1.

    np.interp умеет только одномерные значения, поэтому индексы собираются
    вручную: выборка по маске плюс смешивание с дробной частью.
    """
    nf = data.shape[1]
    lo = np.floor(positions).astype(np.int64)
    frac = (positions - lo).astype(np.float32)
    hi = lo + 1
    ok_lo = (lo >= 0) & (lo < nf)
    ok_hi = (hi >= 0) & (hi < nf)
    lo_c = np.clip(lo, 0, nf - 1)
    hi_c = np.clip(hi, 0, nf - 1)
    a = data[:, lo_c, :] * ok_lo[None, :, None]
    b = data[:, hi_c, :] * ok_hi[None, :, None]
    return a * (1.0 - frac)[None, :, None] + b * frac[None, :, None]


def _chorus(frames: np.ndarray, params: Params, sr: int) -> np.ndarray:
    """Хорус: сигнал смешивается с копиями, плавающими по времени (LFO).

    Даёт «удвоение» контуров и лёгкое дрожание — как расстроенный магнитофон.
    """
    amount = params.fx_chorus / 100.0
    rate = 0.2 + params.fx_chorus_rate / 100.0 * 5.0   # Гц
    n, ch = frames.shape
    t = np.arange(n, dtype=np.float32) / sr
    base = max(2, int(sr * 0.012))
    depth = max(1, int(sr * 0.006))
    out = frames.copy()
    taps = 2
    for k in range(1, taps + 1):
        lfo = np.sin(2.0 * np.pi * rate * t * k + k) * depth
        for c in range(ch):
            delay = base * k + lfo
            pos_src = np.arange(n, dtype=np.float64) - delay
            idx = np.clip(pos_src, 0, n - 1)
            wet = np.interp(idx, np.arange(n, dtype=np.float64),
                            frames[:, c]).astype(np.float32)
            out[:, c] += wet * (amount / taps * 0.7)
    return out


def _flanger(frames: np.ndarray, params: Params, sr: int) -> np.ndarray:
    """Фленжер: очень короткая плавающая задержка, смешанная с сухим сигналом.

    Задержка в доли миллисекунды — это уже не «эхо», а гребенчатый фильтр:
    сухой и задержанный сигнал складываются с разной фазой, и по спектру
    бегут провалы. В картинке это поперечные полосы, ползущие по кадру.
    """
    amount = params.fx_flanger / 100.0
    if amount <= 0:
        return frames
    rate = 0.05 + params.fx_flanger_rate / 100.0 * 2.5    # Гц
    n, ch = frames.shape
    t = np.arange(n, dtype=np.float32) / sr
    # Базовая задержка 2.5 мс, размах ±2 мс. Это принципиально: при задержке
    # в доли миллисекунды провалы гребёнки встают на 2-3 кГц, где содержимое
    # картинки уже пустое, и эффекта не видно. 2.5 мс даёт провалы в области
    # 100-500 Гц — это как раз «тело» изображения, полосы становятся видны.
    base = max(2.0, sr * 0.0025)
    depth = max(1.0, sr * 0.0020)
    lfo = np.sin(2.0 * np.pi * rate * t) * depth
    out = frames.copy()
    for c in range(ch):
        pos = np.arange(n, dtype=np.float64) - (base + lfo)
        idx = np.clip(pos, 0, n - 1)
        wet = np.interp(idx, np.arange(n, dtype=np.float64),
                        frames[:, c]).astype(np.float32)
        # смешиваем близко к противофазе — так провалы получаются глубокими
        out[:, c] = frames[:, c] * (1.0 - amount * 0.7) + wet * (amount * 0.9)
    return out


def _phaser(frames: np.ndarray, params: Params, sr: int) -> np.ndarray:
    """Фейзер: каскад аллпассов с плавающей частотой, смешанный с сухим.

    Настоящий фейзер — это цепочка аллпасс-фильтров, которая крутит фазу, не
    трогая амплитуду. Сложенная с сухим сигналом, она даёт провалы, которые
    стоят НЕ на гармонических частотах, а плывут по спектру вслед за LFO —
    в отличие от фленжера, где провалы строго равномерные.

    Считаем блоками с перекрытием: на каждый блок берём текущее положение LFO,
    поворачиваем фазу спектра на отклик четырёх аллпассов и складываем окна.
    """
    amount = params.fx_phaser / 100.0
    if amount <= 0:
        return frames
    rate = 0.05 + params.fx_phaser_rate / 100.0 * 2.0    # Гц
    n, ch = frames.shape
    size = 2048
    if n < size * 2:
        return frames
    hop = size // 2
    window = np.hanning(size).astype(np.float32)[:, None]
    out = np.zeros_like(frames)
    weight = np.zeros((n, 1), dtype=np.float32)
    freqs = np.fft.rfftfreq(size, d=1.0 / sr)
    # четыре аллпасса: фаза = -4·2·atan(f/fc)
    stages = 4

    for start in range(0, n - size + 1, hop):
        centre = (start + size / 2.0) / sr
        lfo = 0.5 + 0.5 * np.sin(2.0 * np.pi * rate * centre)
        # частота среза гуляет от ~180 Гц до ~2.4 кГц
        fc = 180.0 * (2400.0 / 180.0) ** lfo
        with np.errstate(divide="ignore"):
            phase = -stages * 2.0 * np.arctan(freqs / fc)
        rot = np.exp(1j * phase)[:, None]
        block = frames[start:start + size]
        spec = np.fft.rfft(block * window, axis=0) * rot
        wet = np.fft.irfft(spec, n=size, axis=0).astype(np.float32)
        mixed = block * (1.0 - amount * 0.5) + wet * (amount * 0.8)
        out[start:start + size] += mixed * window
        weight[start:start + size] += window

    weight[weight < 1e-6] = 1.0
    return out / weight


def _ring_mod(frames: np.ndarray, params: Params, sr: int) -> np.ndarray:
    """Ринг-модуляция: сигнал умножается на синус несущей.

    В звуке это «металл» и инопланетные тона; в картинке — интерференция
    полосами и появление цветовых сдвигов.
    """
    depth = params.fx_ring / 100.0
    freq = max(1.0, params.fx_ring_freq)
    n = frames.shape[0]
    t = np.arange(n, dtype=np.float32) / sr
    carrier = np.sin(2.0 * np.pi * freq * t)[:, None]
    return frames * (1.0 - depth) + frames * carrier * depth


# ---------------------------------------------------- спектральные эффекты ---
def _rows(frames: np.ndarray, row_len: int,
          body) -> np.ndarray:
    """Применяет построчную операцию к блокам сигнала.

    body(spectrum) получает спектр пачки строк формы (строк, частот, каналов)
    и возвращает такой же по форме. Строки, не влезшие в целое число строк,
    остаются как были — лучше не тронуть хвост, чем сдвинуть кадр.
    """
    n, _ch = frames.shape
    span = row_len if 1 < row_len <= n else n
    rows = n // span
    if rows < 1:
        return frames
    usable = rows * span
    body_rows = frames[:usable].reshape(rows, span, _ch)
    spec = np.fft.rfft(body_rows, axis=1)
    out = np.fft.irfft(body(spec), n=span, axis=1)
    result = frames.copy()
    result[:usable] = out.astype(np.float32).reshape(usable, _ch)
    return result


def _phase_glass(frames: np.ndarray, params: Params, row_len: int,
                 seed: int = 1234) -> np.ndarray:
    """Фазовое стекло: крутим только фазу спектра, магнитуды не трогаем.

    Магнитуда спектра — это «сколько» каждой частоты в строке, фаза — «где»
    она стоит. Психоакустическая модель mp3 решает, сколько битов дать
    полосе, именно по магнитудам: они остались на месте, поэтому кодек
    отдаёт строке ровно тот же бюджет. А вот взаимное положение деталей
    внутри строки после обратного FFT оказывается другим — изображение
    «смотрит сквозь стекло»: контуры целы, а внутренняя структура съехала.

    Глубина до 3 радиан: при больших значениях фаза успевает намотаться
    несколько раз и шум по строке становится равномерным, картинка просто
    рассыпается в шум.
    """
    amount = params.fx_phase_glass / 100.0
    if amount <= 0:
        return frames
    depth = 3.0 * amount
    rng = np.random.default_rng(seed + 11)

    def body(spec: np.ndarray) -> np.ndarray:
        # Гладкая случайная фаза по частотам: соседние бины крутятся похоже,
        # поэтому на выходе получаются потёки, а не белый шум.
        nf = spec.shape[1]
        raw = rng.normal(0.0, 1.0, (spec.shape[0], nf))
        k = max(3, nf // 48)
        kernel = np.ones(k, dtype=np.float32) / k
        smooth = np.empty_like(raw, dtype=np.float32)
        for i in range(raw.shape[0]):
            smooth[i] = np.convolve(raw[i], kernel, mode="same")
        smooth /= np.maximum(np.abs(smooth).max(axis=1, keepdims=True), 1e-6)
        # нулевая частота — средняя яркость строки, её не крутим вообще
        smooth[:, 0] = 0.0
        return spec * np.exp(1j * (depth * smooth))[:, :, None]

    return _rows(frames, row_len, body)


def _spectral_snapshot(frames: np.ndarray, params: Params, row_len: int,
                       seed: int = 1234) -> np.ndarray:
    """Спектральный слепок: магнитуды берутся с другого участка потока.

    Фаза остаётся своя, а «сколько энергии в каждой частоте» приходит из
    предыдущей строки (сдвиг в несколько строк и по кругу). Кодек видит
    правдоподобный спектр — но принадлежащий другому месту кадра: биты
    распределяются по чужой фактуре. В результате внутри объекта появляется
    фактура соседней области, а собственные детали исчезают.
    """
    amount = params.fx_snapshot / 100.0
    if amount <= 0:
        return frames
    rng = np.random.default_rng(seed + 23)

    def body(spec: np.ndarray) -> np.ndarray:
        rows = spec.shape[0]
        mag = np.abs(spec)
        phase = np.angle(spec)
        # откуда берём магнитуду: сдвиг на несколько строк, чтобы это была
        # другая фактура, а не она же
        lag = max(1, int(round(rows * 0.08)))
        donor = np.roll(mag, lag, axis=0)
        mixed = mag * (1.0 - amount) + donor * amount
        return mixed * np.exp(1j * phase)

    return _rows(frames, row_len, body)


def _bin_shift(frames: np.ndarray, params: Params, row_len: int,
               sr: int) -> np.ndarray:
    """Сдвигатель частот: весь спектр строки переезжает на N герц.

    Настоящий сдвиг частот — это перенос спектра, а не растяжение: каждая
    составляющая получает прибавку `N Гц`, интервалы между ними сохраняются.
    В картинке это значит, что вертикальная детализация «уезжает» в другую
    полосу: тонкие линии превращаются в грубые волны, а между старым и новым
    положением возникают биения — полосы, идущие по кадру.

    Шаг считается в бинах и округляется до целого: дробный сдвиг в FFT
    невозможен без утечки, и вместо чистого переноса получилась бы каша.
    """
    amount = params.fx_bin_shift / 100.0
    if amount <= 0:
        return frames
    # Сдвиг берём малый: полосы идут с шагом частотного сдвига, и при
    # большом сдвиге шаг получается мелким — на экране это просто рябь.
    shift = max(1, int(round(amount * 6.0)))

    def body(spec: np.ndarray) -> np.ndarray:
        nf = spec.shape[1]
        moved = np.zeros_like(spec)
        keep = max(1, nf - shift)
        moved[:, shift:shift + keep, :] = spec[:, :keep, :]
        # Сухой остаток: чистый перенос теряет половину энергии, и кадр
        # просто выцветает. Вместе старая и новая копия дают биения —
        # медленную интерференцию, которая и видна полосами по кадру.
        return (moved * 0.75 + spec * 0.55).astype(spec.dtype)

    return _rows(frames, row_len, body)


# ------------------------------------------- нелинейности и память сигнала ---
def _wavefold(frames: np.ndarray, params: Params) -> np.ndarray:
    """Складки напряжения: сигнал не срезается, а складывается обратно.

    `tanh` мягко прижимает всё, что выше порога, к потолку — детали там
    теряются безвозвратно. Wavefolding перегибает кривую: превысив потолок,
    значение идёт вниз, потом снова вверх. Форма волны складывается
    «гармошкой», и в спектре появляются высокие гармоники, которых в сигнале
    не было. В картинке это значит: пересветы получают внутреннюю структуру
    вместо ровной белой заливки, а на границах ярких пятен идут полосы.
    """
    amount = params.fx_wavefold / 100.0
    if amount <= 0:
        return frames
    # Нормируем по фактическому пику: складка должна появляться там, где
    # сигнал реально близок к пределу, а не по всему кадру сразу.
    peak = float(np.percentile(np.abs(frames), 99.5))
    if peak < 1e-5:
        return frames
    drive = 1.0 + 2.2 * amount
    folded = np.sin(frames / peak * drive * np.pi * 0.5) * peak
    return frames * (1.0 - amount) + folded * amount


def _hysteresis(frames: np.ndarray, params: Params) -> np.ndarray:
    """Магнитная память: порог включения выше порога выключения.

    Обычный ограничитель смотрит только на текущий сэмпл. Здесь состояние
    «намагничено / нет» зависит от прошлого: чтобы выйти из насыщения, сигнал
    должен упасть заметно ниже уровня, на который вошёл. Получаются
    направленные хвосты — там, где яркость растёт, граница встаёт в одном
    месте, а где падает — в другом. Это и есть гистерезис: разная история
    у одного и того же значения.

    Считаем блоками: настоящий цикл по каждому сэмплу на кадре в 9 мегапикселей
    занял бы минуты. Блок в 4096 сэмплов сохраняет состояние между блоками,
    поэтому хвосты всё равно тянутся вдоль всего потока.
    """
    amount = params.fx_hysteresis / 100.0
    if amount <= 0:
        return frames
    peak = float(np.percentile(np.abs(frames), 99.5))
    if peak < 1e-5:
        return frames
    high = (0.72 + 0.2 * (1.0 - amount)) * peak
    low = high * (1.0 - 0.35 * amount)
    n, ch = frames.shape
    mag = np.abs(frames)
    # События по каждому каналу: +1 — вошли в насыщение, −1 — вышли.
    # Пороги не пересекаются (high > low), поэтому между событиями состояние
    # просто держится. Значит, состояние в точке — это «каким было последнее
    # событие»: так весь поток считается векторно, без цикла по сэмплам.
    ev = np.where(mag >= high, 1, 0).astype(np.int8) \
        - np.where(mag <= low, 1, 0).astype(np.int8)
    idx = np.arange(n, dtype=np.int64)[:, None] * np.ones(ch, np.int64)
    last = np.maximum.accumulate(np.where(ev != 0, idx, -1), axis=0)
    last_val = np.take_along_axis(ev, np.clip(last, 0, n - 1), axis=0)
    state = (last >= 0) & (last_val > 0)
    x = np.where(state, np.sign(frames) * high, frames)
    return frames * (1.0 - amount) + x * amount


# ------------------------------------- взаимные эффекты между каналами/уровнями ---
def _vocoder(frames: np.ndarray, params: Params, sr: int) -> np.ndarray:
    """Межполосный паразит: огибающая одного канала управляет другим.

    Вокодер раскладывает сигнал на полосы фильтрами и переносит огибающую
    (громкость полосы) с одного входа на другой. Здесь роль входов играют
    каналы: огибающая R управляет уровнем G, G — уровнем B, B — уровнем R.
    В картинке это значит, что цвет перестаёт быть самостоятельным: яркость
    красного начинает залезать в зелёный и так по кругу, цвета «протекают»
    друг в друга, а на границах цветовых областей появляются чужие обводки.
    """
    amount = params.fx_vocoder / 100.0
    if amount <= 0:
        return frames
    ch = frames.shape[1]
    if ch < 3:
        # в моно каналов нет — тогда полосы условные: низ, середина, верх
        return _vocoder_bands(frames, params, sr)
    n = frames.shape[0]
    # огибающая: сглаженный модуль, чтобы управление шло медленно и кадр
    # не превращался в шум
    k = max(16, int(sr * 0.004))
    kernel = np.ones(k, dtype=np.float32) / k
    env = np.empty_like(frames)
    for c in range(3):
        env[:, c] = np.convolve(np.abs(frames[:, c]), kernel, mode="same")
    env /= np.maximum(env.max(axis=0, keepdims=True), 1e-6)
    out = frames.copy()
    # R ← B, G ← R, B ← G: кольцо, поэтому ни один канал не главный
    src = {0: 2, 1: 0, 2: 1}
    for c, s in src.items():
        out[:, c] = frames[:, c] * (1.0 - amount * 0.5) \
            + frames[:, c] * env[:, s] * amount * 1.5
    return out


def _vocoder_bands(frames: np.ndarray, params: Params, sr: int) -> np.ndarray:
    """То же кольцо, но полосами одного канала: низ → середина → верх."""
    amount = params.fx_vocoder / 100.0
    n = frames.shape[0]
    spec = np.fft.rfft(frames, axis=0)
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    edges = (0.0, 300.0, 1500.0, 1e9)
    masks = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        masks.append(((freqs >= lo) & (freqs < hi)).astype(np.float32)[:, None])
    bands = [np.fft.irfft(spec * m, n=n, axis=0) for m in masks]
    k = max(16, int(sr * 0.004))
    kernel = np.ones(k, dtype=np.float32) / k
    env = []
    for band in bands:
        e = np.convolve(np.abs(band[:, 0]), kernel, mode="same")
        env.append(np.maximum(e, 1e-9))
    out = np.zeros_like(frames)
    src = {0: 2, 1: 0, 2: 1}
    for c, s in src.items():
        gain = env[s] / np.maximum(env[c].max(), 1e-9)
        out += bands[c] * (1.0 - amount * 0.5) + bands[c] * gain[:, None] * amount * 1.5
    return out


def _convolution(frames: np.ndarray, params: Params,
                 seed: int = 1234) -> np.ndarray:
    """Чужая свёртка: ядро фильтра — кусок самой картинки.

    Свёртка с импульсным откликом делает то же, что эхо с непрерывной
    лентой отражений: спектр умножается на отклик ядра. Здесь ядро — не
    что-то постороннее, а другой участок этого же потока: картинка
    «отражается в себе». У каждого канала своё ядро, поэтому отклик в
    каналах разный и цвет начинает расползаться слоями. Длину сигнала
    держим прежней: берём линейную свёртку и обрезаем.
    """
    amount = params.fx_convolution / 100.0
    if amount <= 0:
        return frames
    n, ch = frames.shape
    rng = np.random.default_rng(seed + 41)
    out = frames.copy()
    # Ядро — не весь кусок, а несколько его самых крупных пиков. Плотный
    # кусок работает как сглаживающее окно и просто размывает кадр; редкий
    # отклик — это набор дискретных отражений, и на картинке видно именно
    # их: второй и третий контур со сдвигом, а не молоко.
    length = max(16, min(n // 16, 384))
    peaks = 5
    for c in range(ch):
        start = int(rng.integers(0, max(1, n - length)))
        chunk = frames[start:start + length, c].astype(np.float64)
        chunk = chunk - chunk.mean()
        kernel = np.zeros(length, dtype=np.float64)
        pick = np.argpartition(np.abs(chunk), -peaks)[-peaks:]
        kernel[pick] = chunk[pick]
        total = float(np.abs(kernel).sum()) or 1.0
        kernel = kernel / total
        # сухой сигнал в ядре: без него свёртка только усредняет и гасит
        # контраст, а с ним получается гребёнка «прямое + отражения».
        # Отражения держим на уровне около половины прямого сигнала — тогда
        # второй контур видно, но кадр не превращается в кашу.
        kernel[0] += 1.0
        size = 1 << int(np.ceil(np.log2(n + length)))
        full = np.fft.rfft(frames[:, c].astype(np.float64), size) * \
            np.fft.rfft(kernel, size)
        wet = np.fft.irfft(full, size)[:n]
        dry = frames[:, c].astype(np.float64)
        # ядро сохраняет постоянную составляющую, но редкие пики могут
        # поднять уровень — подрезаем по перцентилю, чтобы кадр не выгорел
        wet_p = float(np.percentile(np.abs(wet - wet.mean()), 99.5))
        dry_p = float(np.percentile(np.abs(dry - dry.mean()), 99.5))
        if wet_p > 1e-9 and dry_p > 1e-9 and wet_p > dry_p * 1.6:
            wet = (wet - wet.mean()) * (dry_p * 1.6 / wet_p) + wet.mean()
        out[:, c] = (dry * (1.0 - amount) + wet * amount).astype(np.float32)
    return out


def _haar_ladder(frames: np.ndarray, params: Params, row_len: int,
                 seed: int = 1234) -> np.ndarray:
    """Лестница масштабов: Haar-разложение и обмен деталями между уровнями.

    Вейвлет Хаара делит каждую строку на средние (что остаётся на грубом
    уровне) и разности (детали этого уровня), потом делит средние снова.
    Это лестница масштабов: крупное, среднее, мелкое. Здесь детали одного
    уровня подмешиваются в другой — крупное берёт резкость у мелкого, а
    мелкое размывается крупным. Гладкие заливки начинают «кипеть» текстурой
    соседнего масштаба, а контуры становятся ступенчатыми.
    """
    amount = params.fx_haar / 100.0
    if amount <= 0:
        return frames
    n, ch = frames.shape
    span = row_len if 1 < row_len <= n else n
    even = span - span % 2
    if even < 8:
        return frames
    rows = n // span
    body = frames[: rows * span].reshape(rows, span, ch).copy()
    rng = np.random.default_rng(seed + 43)

    level = body[:, :even]
    a = level[:, 0::2]      # средние
    b = level[:, 1::2]      # детали
    # средние и полуразности — классический шаг Хаара
    low = (a + b) * 0.5
    high = (a - b) * 0.5
    # обмен: к деталям подмешиваем среднее, к среднему — детали
    high_mix = high * (1.0 - amount) + low * amount * 0.8
    low_mix = low * (1.0 - amount * 0.5) + high * amount * 0.5
    back = np.empty_like(level)
    back[:, 0::2] = low_mix + high_mix
    back[:, 1::2] = low_mix - high_mix
    body[:, :even] = back
    # немного шума по уровню — лестница не должна быть идеально чистой
    if rows > 1:
        dither = rng.normal(0.0, 0.004 * amount, body.shape).astype(np.float32)
        body += dither
    result = frames.copy()
    result[: rows * span] = body.reshape(rows * span, ch)
    return result


def _bitfloor(frames: np.ndarray, params: Params,
              seed: int = 1234) -> np.ndarray:
    """Микшер битовых этажей: разряды PCM обрабатываются по отдельности.

    Байт пикселя — это восемь двоичных разрядов с разным весом: старший
    задаёт крупную форму, младший — тонкую рябь. Если обращаться с разрядами
    по отдельности (каждый как свой слой), можно переставить их местами или
    сдвинуть один этаж относительно другого. Старшие этажи при этом
    сохраняют геометрию, младшие переносят её в другое место — и картинка
    получает контуры, обведённые «двойником» из младшего разряда.
    """
    amount = params.fx_bitfloor / 100.0
    if amount <= 0:
        return frames
    n, ch = frames.shape
    ints = np.rint(frames * 32767.0).astype(np.int32)
    mag = np.abs(ints)
    sign = np.sign(ints).astype(np.int32)
    # Этажи: младшие разряды уезжают по потоку, старшие держат форму.
    # Сколько именно разрядов считать «младшими» задаёт регулятор; при
    # четырёх и больше форма начинает рваться, потому что в младших разрядах
    # уже лежит не рябь, а сама геометрия.
    low_mask = (1 << (9 + int(round(amount * 5)))) - 1
    low = mag & low_mask
    high = mag & ~low_mask
    lag = max(1, int(round(n * 0.03)))
    low = np.roll(low, lag, axis=0)
    return (sign * (high | low)).astype(np.float32) / 32767.0


def _predict_leak(frames: np.ndarray, params: Params,
                 decode: bool = False) -> np.ndarray:
    """Предсказатель с утечкой: кодируем ошибку предсказания, а не сигнал.

    Само по себе это не эффект, а другой способ упаковать тот же сигнал.
    Предсказание `x̂[i] = a·x[i-1]` с коэффициентом `a` около 0.94–0.98:
    в поток уходит разность `x[i] − x̂[i]`, и у гладких участков она почти
    нулевая. Такой поток кодек сжимает иначе: тихие участки (они же —
    плавные заливки) стоят ему почти ничего, а все биты достаются границам.
    При обратном преобразовании ошибка кодека возвращается в те же места,
    но выглядит уже не как шум по яркости, а как направленные потёки вдоль
    строки: ошибка накапливается по ходу предсказания.
    """
    amount = params.fx_predict / 100.0
    if amount <= 0:
        return frames
    a = params.fx_predict_leak / 100.0
    n, ch = frames.shape
    # Разность x[i] − a·x[i−1] по всему потоку — это свёртка с ядром
    # [1, −a], а восстановление — с ядром [1, a, a², …]: ошибка кодека
    # возвращается в те же места, но растянуто по строке. Рекурсию заменяем
    # одной свёрткой, иначе на кадре в 9 МП это считалось бы секундами.
    tail = min(n, 2048)
    kernel = np.power(a, np.arange(tail, dtype=np.float32))
    if decode:
        wet = np.convolve(frames[:, 0], kernel, mode="full")[:n][:, None] \
            if ch == 1 else np.stack([
                np.convolve(frames[:, c], kernel, mode="full")[:n]
                for c in range(ch)], axis=1)
    else:
        diff = np.empty_like(frames)
        diff[0] = frames[0]
        diff[1:] = frames[1:] - a * frames[:-1]
        wet = diff
    return frames * (1.0 - amount) + wet.astype(np.float32) * amount
def _grain_loop(frames: np.ndarray, params: Params,
                seed: int = 1234) -> np.ndarray:
    """Зерновая петля: куски по 96/192/384 сэмпла читаются повторно.

    Каждый кусок остаётся на своём месте по длине (сигнал не съезжает), но
    его содержимое заменяется копией другого места — часть гранул играется
    задом наперёд. Внутри куска структура сохраняется, а между кусками
    возникают разрывы: кодек видит на стыках широкополосный щелчок, тратит
    на него биты и размазывает окрестности. На картинке это мелкая
    «пересыпанная» фактура с ровными рядами срывов.
    """
    amount = params.fx_grain_loop / 100.0
    if amount <= 0:
        return frames
    n = frames.shape[0]
    size = int(params.fx_grain_size)
    if n < size * 4:
        return frames
    rng = np.random.default_rng(seed + 31)
    blocks = n // size
    hits = np.flatnonzero(rng.random(blocks) < amount)
    if hits.size == 0:
        return frames
    src = rng.integers(0, blocks, size=blocks)
    reverse = rng.random(blocks) < 0.35
    offs = np.arange(size, dtype=np.int64)
    order = np.where(reverse[hits][:, None], size - 1 - offs[None, :],
                     offs[None, :])
    rows = src[hits][:, None] * size + order          # (хиты, size)
    body = frames[:blocks * size].reshape(blocks, size, -1)
    out = frames.copy()
    out[:blocks * size].reshape(blocks, size, -1)[hits] = body.reshape(
        blocks * size, -1)[rows.reshape(-1)].reshape(hits.size, size, -1)
    return out


def _uneven_transport(frames: np.ndarray, params: Params, sr: int,
                      row_len: int, seed: int = 1234) -> np.ndarray:
    """Неровный транспорт: локальная скорость чтения гуляет по кадру.

    Читаем сигнал по «виртуальной» оси позиций, где скорость то выше, то
    ниже, и позицию считаем через накопленную сумму (`cumsum`) плюс
    интерполяцию по этой оси. Период колебания специально не кратен длине
    строки, поэтому одна и та же скорость не попадает дважды в одно место
    кадра: строки съезжают относительно друг друга, и вертикали начинают
    «дышать». Длина потока сохраняется — меняется только то, откуда взят
    каждый сэмпл, так что кадр не уезжает и не двоится целиком.
    """
    amount = params.fx_transport / 100.0
    if amount <= 0:
        return frames
    n, ch = frames.shape
    if n < 64:
        return frames
    rng = np.random.default_rng(seed + 37)
    # период: 0.7–2.3 строки, заведомо не целое число строк
    span = row_len if 1 < row_len <= n else max(2, n // 8)
    period = span * (0.7 + 1.6 * rng.random())
    depth = 0.12 * amount
    t = np.arange(n, dtype=np.float64)
    wobble = depth * (np.sin(2.0 * np.pi * t / period)
                      + 0.5 * np.sin(2.0 * np.pi * t / (period * 0.37) + 1.3))
    speed = 1.0 + wobble
    pos = np.cumsum(speed) - speed[0]      # накопленная позиция чтения
    # держим позицию в пределах кадра, чтобы не читать пустоту с краёв
    pos = np.clip(pos, 0.0, n - 1.0)
    out = np.empty_like(frames)
    grid = np.arange(n, dtype=np.float64)
    for c in range(ch):
        out[:, c] = np.interp(pos, grid, frames[:, c])
    return out


def apply_audio_fx(pcm: np.ndarray, params: Params,
                   row_len: int = 0) -> np.ndarray:
    """Цепочка эффектов над PCM до mp3.

    Порядок как в реальной педалборде: EQ → компрессор → форманта → дисторшн
    → сатуратор → складки → память → транспорт → гранулы → фазовое стекло →
    слепок → сдвиг частот → Haar → этажи → хорус → фленжер → фейзер → ринг →
    вокодер → свёртка → дилей → реверб.
    Длина всегда сохраняется, чтобы сигнал остался выровнен с картинкой.
    row_len — длина строки пикселей в потоке, в сэмплах одного канала: по ней
    считаются построчные эффекты (форманта, стекло, слепок, сдвиг, Haar).
    """
    eq = (params.eq_60, params.eq_170, params.eq_400, params.eq_1000,
          params.eq_3000, params.eq_8000)
    active = (params.fx_distortion or params.fx_saturator or params.fx_delay
              or params.fx_reverb or params.fx_formant or params.fx_comp
              or params.fx_chorus or params.fx_phaser or params.fx_flanger
              or params.fx_ring or params.fx_wavefold or params.fx_hysteresis
              or params.fx_vocoder or params.fx_convolution or params.fx_haar
              or params.fx_bitfloor or params.fx_grain_loop
              or params.fx_transport or params.fx_phase_glass
              or params.fx_snapshot or params.fx_bin_shift
              or any(eq))
    if not active:
        return pcm
    sr = params.sample_rate
    ch = params.channels
    seed = params.seed
    x = pcm.astype(np.float32) / 32768.0
    frames = x.reshape(-1, ch) if ch > 1 else x.reshape(-1, 1)

    if any(eq):
        frames = _equalizer(frames, params, sr)
    if params.fx_comp > 0:
        frames = _compressor(frames, params)
    if abs(params.fx_formant) > 0.5:
        frames = _formant_shift(frames, params, sr, row_len)
    if params.fx_phase_glass > 0:
        frames = _phase_glass(frames, params, row_len, seed)
    if params.fx_snapshot > 0:
        frames = _spectral_snapshot(frames, params, row_len, seed)
    if params.fx_bin_shift > 0:
        frames = _bin_shift(frames, params, row_len, sr)
    if params.fx_haar > 0:
        frames = _haar_ladder(frames, params, row_len, seed)
    if params.fx_distortion > 0:
        a = params.fx_distortion / 100.0
        drive = 1.0 + a * 9.0
        driven = np.tanh(frames * drive)
        frames = frames * (1.0 - a) + driven * a
    if params.fx_saturator > 0:
        frames = _saturator(frames, params)
    if params.fx_wavefold > 0:
        frames = _wavefold(frames, params)
    if params.fx_hysteresis > 0:
        frames = _hysteresis(frames, params)
    if params.fx_bitfloor > 0:
        frames = _bitfloor(frames, params, seed)
    if params.fx_transport > 0:
        frames = _uneven_transport(frames, params, sr, row_len, seed)
    if params.fx_grain_loop > 0:
        frames = _grain_loop(frames, params, seed)
    if params.fx_chorus > 0:
        frames = _chorus(frames, params, sr)
    if params.fx_flanger > 0:
        frames = _flanger(frames, params, sr)
    if params.fx_phaser > 0:
        frames = _phaser(frames, params, sr)
    if params.fx_ring > 0:
        frames = _ring_mod(frames, params, sr)
    if params.fx_vocoder > 0:
        frames = _vocoder(frames, params, sr)
    if params.fx_convolution > 0:
        frames = _convolution(frames, params, seed)
    if params.fx_delay > 0:
        frames = _delay_line(frames, params, sr)
    if params.fx_reverb > 0:
        frames = _reverb(frames, params, sr, seed=seed)

    y = frames.reshape(-1)
    np.clip(y, -1.0, 1.0, out=y)
    return np.rint(y * 32767.0).astype(np.int16)


def _row_frames(layout: str, shape: tuple, params: Params) -> int:
    """Длина строки потока в сэмплах одного канала (или 0, если не знаем).

    Нужна построчным эффектам (форманта, фазовое стекло, слепок): они считают
    спектр по строкам, и без правильной длины строки эффект развалил бы кадр
    на горизонтальную гребёнку. Для Morton, чётностей и «блочной» раскладки
    строчной структуры в потоке нет — там возвращается 0, и построчные
    эффекты честно отключаются, вместо того чтобы показывать кашу.
    """
    tag = shape[0] if isinstance(shape[0], str) else "row"
    if tag == "blocks":
        c, side = shape[3], shape[4]
        row_bytes = side * c
    elif tag == "columns":
        row_bytes = shape[1] * shape[3]
    elif tag == "planar":
        row_bytes = shape[2]
    elif tag == "rgb_routes":
        row_bytes = shape[2]
    elif tag in ("morton", "parity"):
        return 0
    else:                      # row, snake, skew — строка читается целиком
        row_bytes = shape[2] * shape[3]
    per_sample = 1 if params.mode == "value" else 2
    denom = params.channels * per_sample
    return row_bytes // denom if denom else 0


def mp3_roundtrip(pcm: np.ndarray, params: Params, tmpdir: Path,
                  pass_no: int, cancel: threading.Event | None,
                  progress=None, stats: dict | None = None,
                  row_frames: int = 0) -> tuple[np.ndarray, list[str]]:
    warnings: list[str] = []
    data = pcm.copy()
    rng = np.random.default_rng(params.seed + pass_no)

    data = apply_audio_fx(data, params, row_frames)

    # Предсказатель — единственный эффект, который работает парой вокруг
    # кодека: перед mp3 уходит ошибка предсказания, после декода она
    # разворачивается обратно. Кодек тратит биты на разность, а не на сам
    # сигнал, поэтому бюджет распределяется по кадру совсем иначе.
    predict = params.fx_predict > 0
    if predict:
        frames = data.astype(np.float32).reshape(-1, params.channels) / 32768.0
        frames = _predict_leak(frames, params, decode=False)
        data = np.rint(np.clip(frames.reshape(-1), -1.0, 1.0)
                       * 32767.0).astype(np.int16)

    if params.noise > 0:
        sigma = params.noise * 256.0
        noisy = data.astype(np.float32) + rng.normal(0.0, sigma, data.shape)
        np.clip(noisy, -32768, INT16_MAX, out=noisy)
        data = np.rint(noisy).astype(np.int16)

    mp3_path = tmpdir / f"pass{pass_no}.mp3"
    pad = _encode(mp3_path, data, params)
    size = mp3_path.stat().st_size
    if stats is not None:
        stats["mp3_bytes"] = stats.get("mp3_bytes", 0) + size
    if progress:
        progress(f"проход {pass_no + 1}: закодировано {size // 1024} КБ")
    if cancel and cancel.is_set():
        raise Cancelled()

    _trim_stream(mp3_path, params.stream_cut)
    _corrupt_stream(mp3_path, params.corrupt, params.seed + pass_no)
    decoded, warn = _decode(mp3_path, params)
    if warn:
        warnings.append(warn)
    if cancel and cancel.is_set():
        raise Cancelled()

    if pad:
        decoded = decoded[: decoded.size - pad] if decoded.size >= pad else decoded[:0]
    decoded, warn = _fit_length(decoded, pcm.size)
    if warn:
        warnings.append(warn)

    if predict:
        frames = decoded.astype(np.float32).reshape(-1, params.channels) / 32768.0
        frames = _predict_leak(frames, params, decode=True)
        decoded = np.rint(np.clip(frames.reshape(-1), -1.0, 1.0)
                          * 32767.0).astype(np.int16)
    return decoded, warnings


def image_to_image(rgb: np.ndarray, params: Params,
                   cancel: threading.Event | None = None,
                   progress=None) -> tuple[np.ndarray, list[str]]:
    """Полный проход: картинка → N MP3-циклов → картинка."""
    return run_pipeline(rgb, params, cancel, progress)[0]


def _corrupt_stream(mp3_path: Path, percent: float, seed: int) -> None:
    """Портит случайные байты сжатого потока — декодер сбивается.

    Не трогаем заголовок файла и первые кадры, иначе ffmpeg может вовсе
    отказаться открывать файл.
    """
    if percent <= 0:
        return
    data = bytearray(mp3_path.read_bytes())
    if len(data) < 4096:
        return
    rng = np.random.default_rng(seed)
    start = 2048
    n = int(len(data) * percent / 100.0)
    if n <= 0:
        return
    pos = rng.integers(start, len(data), size=n)
    for i in pos:
        data[int(i)] = int(rng.integers(0, 256))
    mp3_path.write_bytes(bytes(data))


def _split_channel_bitrates(params: Params) -> tuple[int, int, int]:
    """Три битрейта для R/G/B: разброс задан в процентах от основного.

    Битрейты раскладываются по допустимой таблице, а не просто умножаются:
    при большом разбросе крайние значения упираются в границы набора.
    """
    spread = params.split_spread / 100.0
    table = list(allowed_bitrates(params.sample_rate))
    base = params.bitrate
    idx = min(range(len(table)), key=lambda i: abs(table[i] - base))
    span = len(table) - 1
    # 0% — все три равны, 100% — крайние позиции таблицы
    up = idx + int(round(span * spread * 0.5))
    down = idx - int(round(span * spread * 0.5))
    return (table[min(span, up)], table[idx], table[max(0, down)])


def run_pipeline(rgb: np.ndarray, params: Params,
                 cancel: threading.Event | None = None,
                 progress=None) -> tuple[np.ndarray, list[str], dict]:
    """Картинка → MP3 → картинка. Возвращает результат, предупреждения, метрики."""
    params = params.validated()
    original = rgb
    warnings: list[str] = []
    stats: dict = {"mp3_bytes": 0, "passes": params.passes}

    # --- подготовка цвета до кодека
    work = rgb
    if params.posterize:
        work = posterize(work, params.posterize, params.dither, params.seed)
    if params.crush_bits < 8:
        work = crush_bits(work, params.crush_bits)

    # --- раздельные битрейты каналов
    if params.split_spread > 0 and params.layout in ("interleaved", "planar"):
        work = _encode_per_channel(work, params, cancel, stats,
                                   warnings, progress)

    layout = _pass_layout(params, 0)
    flat, shape = _to_stream(work, params, 0)
    expected = flat.size
    row_frames = _row_frames(layout, shape, params)

    with ffmpeg.make_tempdir() as td:
        tmp = Path(td)
        pcm = bytes_to_pcm(flat, params)
        expected_pcm = pcm.size
        for i in range(params.passes):
            if cancel and cancel.is_set():
                raise Cancelled()
            if progress:
                progress(f"MP3-проход {i + 1} из {params.passes}")
            decoded, warns = mp3_roundtrip(pcm, params, tmp, i, cancel,
                                           progress, stats, row_frames)
            decoded, warn = _fit_length(decoded, expected_pcm)
            if warn:
                warns.append(warn)
            warnings += warns
            pcm = decoded
            # между проходами возвращаемся в 8-битные пиксели — так же, как
            # это происходило бы при сохранении и повторной загрузке
            if i + 1 < params.passes:
                flat = pcm_to_bytes(pcm, expected, params)
                nxt = _pass_layout(params, i + 1)
                if nxt != layout:
                    # смена раскладки между проходами: перестановки до и после
                    # кодека не коммутируют, поэтому «строки → mp3 → столбцы»
                    # даёт не то же самое, что дважды «строки»
                    pixels = from_stream_bytes(flat, layout, shape,
                                               params.block_side,
                                               params.skew_step, _routes(params))
                    flat, shape = to_stream_bytes(pixels, nxt,
                                                  params.block_side,
                                                  params.skew_step,
                                                  _routes(params))
                    layout = nxt
                    expected = flat.size
                    row_frames = _row_frames(layout, shape, params)
                pcm = bytes_to_pcm(flat, params)
                expected_pcm = pcm.size

    out_flat = pcm_to_bytes(pcm, expected, params)
    result = from_stream_bytes(out_flat, layout, shape, params.block_side,
                               params.skew_step, _routes(params)).copy()

    delta = np.abs(result.astype(np.int16) - original.astype(np.int16))
    stats["mean_delta"] = float(delta.mean())
    return result, warnings, stats


def _routes(params: Params) -> tuple[str, str, str]:
    return (params.route_r, params.route_g, params.route_b)


def _pass_layout(params: Params, index: int) -> str:
    """Раскладка на конкретном проходе: нечётные берут альтернативную."""
    alt = params.layout_alt
    if index > 0 and alt and alt in SWAP_LAYOUTS:
        return alt
    return params.layout


def _to_stream(rgb: np.ndarray, params: Params,
               pass_no: int = 0) -> tuple[np.ndarray, tuple]:
    """Раскладка кадра в поток для указанного прохода."""
    layout = _pass_layout(params, pass_no)
    return to_stream_bytes(rgb, layout, params.block_side, params.skew_step,
                           _routes(params))


def _encode_per_channel(rgb: np.ndarray, params: Params,
                        cancel, stats: dict, warnings: list[str],
                        progress) -> np.ndarray:
    """Каждый канал проходит свой mp3 с отдельным битрейтом.

    Так цвет разрушается послойно: синий канал успевает сохранить форму,
    а красный уже рассыпался — получаются цветные «слои».
    """
    rates = _split_channel_bitrates(params)
    h, w, c = rgb.shape
    out = rgb.copy()
    for idx, br in enumerate(rates):
        if cancel and cancel.is_set():
            raise Cancelled()
        plane = np.ascontiguousarray(rgb[..., idx])
        sub = replace(params, bitrate=br, split_spread=0.0, mode="value",
                      layout="interleaved", passes=1)
        sub = sub.validated()
        flat = plane.reshape(-1)
        pcm = bytes_to_pcm(flat, sub)
        with ffmpeg.make_tempdir() as td:
            dec, warns = mp3_roundtrip(pcm, sub, Path(td), idx, cancel,
                                       progress, stats, w)
        dec, _warn = _fit_length(dec, pcm.size)
        warnings.extend(warns)
        out[..., idx] = pcm_to_bytes(dec, flat.size, sub).reshape(h, w)
    return out


# ------------------------------------------------------------------- JPEG ---
@contextlib.contextmanager
def _muted_fd2():
    """Глушит stderr процесса на время попытки с optimize.

    libjpeg при неудачной оценке буфера пишет в stderr «Suspension not
    allowed here» — это не ошибка данных, следующий проход без optimize
    отрабатывает нормально. Сообщение пользователю не нужно.
    """
    with _STDERR_LOCK:
        try:
            saved = os.dup(2)
        except OSError:
            yield
            return
        devnull = os.open(os.devnull, os.O_WRONLY)
        try:
            os.dup2(devnull, 2)
            yield
        finally:
            os.dup2(saved, 2)
            os.close(devnull)
            os.close(saved)


def encode_jpeg(rgb: np.ndarray, params: Params) -> bytes:
    """Кодирует в JPEG с гарантией результата.

    Pillow иногда падает с «broken data stream when writing image file»
    на очень шумных кадрах при optimize=True: внутренняя оценка размера
    буфера не сходится. Это не наша ошибка данных, поэтому пробуем
    optimize, а при отказе кодируем без него — картинка та же.
    """
    img = Image.fromarray(np.ascontiguousarray(rgb))
    base = dict(format="JPEG", quality=params.jpeg_quality,
                subsampling=params.jpeg_subsampling,
                progressive=params.jpeg_progressive)

    def _encode(image: Image.Image) -> bytes:
        for optimize in (True, False):
            buf = io.BytesIO()
            try:
                with _muted_fd2():
                    image.save(buf, optimize=optimize, **base)
                return buf.getvalue()
            except OSError:
                continue
        raise OSError("JPEG-энкодер не смог записать изображение")

    data = _encode(img)
    for _ in range(params.jpeg_passes - 1):
        with Image.open(io.BytesIO(data)) as im:
            data = _encode(im.convert("RGB"))
    return data


def decode_jpeg_rgb(data: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(data)) as im:
        return np.array(im.convert("RGB"), dtype=np.uint8)
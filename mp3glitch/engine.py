"""Ядро: пиксели → PCM → MP3 → PCM → пиксели.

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
from .params import Params, allowed_bitrates, frame_samples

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
def to_stream_bytes(rgb: np.ndarray, layout: str,
                    block_side: float = 6.0) -> tuple[np.ndarray, tuple]:
    """Переводит H×W×3 в плоскую последовательность байт заданным обходом."""
    h, w, c = rgb.shape
    if layout == "planar":
        flat = np.ascontiguousarray(rgb.transpose(2, 0, 1)).reshape(-1)
        return flat, (h, w, c)
    if layout == "columns":
        flat = np.ascontiguousarray(rgb.transpose(1, 0, 2)).reshape(-1)
        return flat, (h, w, c)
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
    return rgb.reshape(-1), (h, w, c)


def from_stream_bytes(flat: np.ndarray, layout: str, shape: tuple) -> np.ndarray:
    if layout == "planar":
        h, w, c = shape
        return flat.reshape(c, h, w).transpose(1, 2, 0)
    if layout == "columns":
        h, w, c = shape
        return flat.reshape(w, h, c).transpose(1, 0, 2)
    if layout == "blocks":
        _, oh, ow, c, side, ph, pw = shape
        tiled = flat.reshape(ph // side, pw // side, side, side, c)
        padded = tiled.transpose(0, 2, 1, 3, 4).reshape(ph, pw, c)
        return padded[:oh, :ow]
    h, w, c = shape
    return flat.reshape(h, w, c)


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


def shift_rows(rgb: np.ndarray, shift: float, block: float = 2.0,
               jitter: float = 0.0, seed: int = 1234) -> np.ndarray:
    """Сдвигает блоки строк по горизонтали, с заворотом внутри строки.

    Значения заданы в процентах, чтобы превью и экспорт выглядели одинаково
    независимо от разрешения: shift и jitter — доля ширины, block — доля
    высоты. Сдвиг на 1 байт проворачивает цвет R→G→B, на 3 возвращает его
    на место, а промежуточные значения дают цветные срывы.
    """
    if not shift and not jitter:
        return rgb
    h, w, c = rgb.shape
    row_bytes = w * c
    block_rows = max(1, int(round(h * block / 100.0)))
    shift_px = int(round(w * shift / 100.0))
    jitter_px = int(round(w * jitter / 100.0))

    nblocks = (h + block_rows - 1) // block_rows
    extra = np.zeros(nblocks, dtype=np.int64)
    if jitter_px:
        rng = np.random.default_rng(seed)
        extra = rng.integers(-jitter_px, jitter_px + 1, size=nblocks) * c

    flat = rgb.reshape(h, row_bytes)
    out = np.empty_like(flat)
    for b in range(nblocks):
        i0 = b * block_rows
        i1 = min(h, i0 + block_rows)
        k = (b * shift_px * c + int(extra[b])) % row_bytes
        if k:
            out[i0:i1] = np.roll(flat[i0:i1], k, axis=1)
        else:
            out[i0:i1] = flat[i0:i1]
    return out.reshape(h, w, c)


# ------------------------------------------------------ геометрия картинки ---
def wave_shift(rgb: np.ndarray, amp: float, freq: float,
               phase: float = 0.0) -> np.ndarray:
    """Синусоидальный сдвиг строк — «поплывшая кассета»."""
    if not amp:
        return rgb
    h, w, c = rgb.shape
    amp_px = w * amp / 100.0
    rows = np.arange(h, dtype=np.float64) / max(1, h)
    offs = (np.sin(rows * freq * 2.0 * np.pi + phase) * amp_px).astype(np.int64) * c
    flat = rgb.reshape(h, w * c)
    cols = (np.arange(w * c, dtype=np.int64)[None, :] - offs[:, None]) % (w * c)
    return flat[np.arange(h)[:, None], cols].reshape(h, w, c)


def chroma_split(rgb: np.ndarray, amount: float) -> np.ndarray:
    """Разводит R и B в противоположные стороны — хроматическая аберрация."""
    if not amount:
        return rgb
    h, w, c = rgb.shape
    dx = int(round(w * abs(amount) / 100.0))
    if not dx:
        return rgb
    dx = min(dx, w - 1)
    sign = 1 if amount > 0 else -1
    out = rgb.copy()
    out[..., 0] = np.roll(rgb[..., 0], dx * sign, axis=1)
    out[..., 2] = np.roll(rgb[..., 2], -dx * sign, axis=1)
    return out


def ghost_trail(rgb: np.ndarray, strength: float, delay: float) -> np.ndarray:
    """Светлый шлейф вправо: несколько ослабленных копий со сдвигом."""
    if not strength:
        return rgb
    h, w, c = rgb.shape
    dx = max(1, int(round(w * delay / 100.0)))
    acc = rgb.astype(np.float32)
    weight = float(strength) / 100.0
    taps = 6
    for i in range(1, taps + 1):
        shifted = np.roll(rgb, dx * i, axis=1).astype(np.float32)
        acc += shifted * (weight / taps) * (1.0 - i / (taps + 2))
    np.clip(acc, 0, 255, out=acc)
    return acc.astype(np.uint8)


def vertical_scan(rgb: np.ndarray, shift_rows_px: int,
                  block: float) -> np.ndarray:
    """Вертикальный сдвиг полос — сбой синхронизации развёртки."""
    if not shift_rows_px:
        return rgb
    h, w, c = rgb.shape
    block_rows = max(1, int(round(h * block / 100.0)))
    out = rgb.copy()
    for b, i0 in enumerate(range(0, h, block_rows)):
        i1 = min(h, i0 + block_rows)
        k = (b * shift_rows_px * c) % (w * c)
        if k:
            out[i0:i1] = np.roll(rgb[i0:i1].reshape(i1 - i0, w * c), k,
                                 axis=1).reshape(i1 - i0, w, c)
    return out


def mosaic(rgb: np.ndarray, side_pct: float, shift_pct: float,
           seed: int = 1234) -> np.ndarray:
    """Плитка: каждый блок получает средний цвет смещённой области.

    Пикселизация сводит блок к одному цвету, а сдвиг выбирает, из какого
    места картинки этот цвет брать. Так границы плиток рвутся и картинка
    рассыпается на квадраты, как в битом видеопотоке.
    """
    if side_pct <= 0:
        return rgb
    h, w, c = rgb.shape
    side = max(2, int(round(w * side_pct / 100.0)))
    rng = np.random.default_rng(seed)
    max_shift = int(round(w * shift_pct / 100.0))
    ny, nx = -(-h // side), -(-w // side)

    out = np.empty_like(rgb)
    for by in range(ny):
        y0, y1 = by * side, min(h, (by + 1) * side)
        for bx in range(nx):
            x0, x1 = bx * side, min(w, (bx + 1) * side)
            k = int(rng.integers(-max_shift, max_shift + 1)) if max_shift else 0
            sx0 = min(max(0, x0 + k), max(0, w - (x1 - x0)))
            sx1 = sx0 + (x1 - x0)
            src = rgb[y0:y1, sx0:sx1]
            if src.size:
                out[y0:y1, x0:x1] = np.rint(
                    src.mean(axis=(0, 1), dtype=np.float32)).astype(np.uint8)
    return out


# ------------------------------------------------------------ цвет и тон ---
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


def solarize(rgb: np.ndarray, amount: float, threshold: float = 50.0) -> np.ndarray:
    """Инвертирует только яркую часть — ядовитые контуры, как на плёнке.

    Настоящая соляризация: пиксели выше порога яркости инвертируются,
    остальные остаются как были. Порог в процентах, amount — сила эффекта.
    """
    if amount <= 0:
        return rgb
    src = rgb.astype(np.float32)
    lum = np.where(src[..., 0:1] * 0.299 + src[..., 1:2] * 0.587
                   + src[..., 2:3] * 0.114 > threshold / 100.0 * 255.0,
                   1.0, 0.0)
    inv = 255.0 - src
    mix = src + (inv - src) * lum * (amount / 100.0)
    np.clip(mix, 0, 255, out=mix)
    return mix.astype(np.uint8)


def invert_mix(rgb: np.ndarray, amount: float) -> np.ndarray:
    if amount <= 0:
        return rgb
    src = rgb.astype(np.float32)
    inv = 255.0 - src
    mix = src + (inv - src) * (amount / 100.0)
    np.clip(mix, 0, 255, out=mix)
    return mix.astype(np.uint8)


def pixel_sort(rgb: np.ndarray, amount: float, threshold: float,
               seed: int = 1234) -> np.ndarray:
    """Сортирует пиксели в строках по яркости — знаменитые «полосы».

    Порог задаёт границу: пиксели ярче порога выстраиваются по порядку
    яркости, остальные остаются на месте. Поэтому полосы получаются только
    на светлых участках, а тёмные сохраняют форму.
    """
    if amount <= 0:
        return rgb
    h, w, c = rgb.shape
    rng = np.random.default_rng(seed)
    lum = rgb.astype(np.float32) @ np.array([0.299, 0.587, 0.114],
                                            dtype=np.float32)
    cut = threshold / 100.0 * 255.0

    flat = rgb.reshape(h, w * c)
    out = flat.copy()
    chosen = rng.random(h) < amount / 100.0

    for y in np.nonzero(chosen)[0]:
        mask = lum[y] > cut
        if not mask.any():
            continue
        idx = np.nonzero(mask)[0]
        order = idx[np.argsort(lum[y, idx], kind="stable")]
        chunk = flat[y].reshape(w, c).copy()
        chunk[idx] = flat[y].reshape(w, c)[order]
        out[y] = chunk.reshape(-1)
    return out.reshape(h, w, c)


def blend_images(a: np.ndarray, b: np.ndarray, alpha: float) -> np.ndarray:
    mix = a.astype(np.float32) * alpha + b.astype(np.float32) * (1.0 - alpha)
    np.rint(mix, out=mix)
    np.clip(mix, 0, 255, out=mix)
    return mix.astype(np.uint8)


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
    for j, dly in enumerate(delays):
        if dly >= n:
            continue
        g = amount * (0.72 ** j) * (7.0 / len(delays))
        wet[dly:] += frames[: n - dly] * g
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


def _pitch_shift(frames: np.ndarray, params: Params,
                 row_len: int = 0) -> np.ndarray:
    """Сдвиг высоты тона: каждая строка потока пересэмплируется по X.

    Для звука питч — это частота; для потока пикселей частота — это то, как
    быстро меняется сигнал вдоль строки. Поэтому сдвиг на полутоны задаёт
    коэффициент 2^(полутона/12), которым строка растягивается или сжимается:
    октава вверх — содержимое строки ужимается вдвое и повторяется дважды,
    октава вниз — растягивается, кадр «зумится» по горизонтали.

    Пиксели читаются как байты, поэтому дробный коэффициент дополнительно
    смешивает соседние значения — цвет начинает «плыть», как у настоящего
    расстроенного сигнала. Длина строки и кадра сохраняется точно: индексы
    берутся по модулю строки, никакого сдвига накопить нельзя.

    row_len — длина строки потока в сэмплах одного канала. Если она не
    известна (крошечный кадр), питч работает по всему сигналу как по одной
    длинной строке.
    """
    ratio = 2.0 ** (params.fx_pitch / 12.0)
    n, ch = frames.shape
    span = row_len if 1 < row_len <= n else n
    rows = n // span
    usable = rows * span
    if rows < 1 or abs(ratio - 1.0) < 1e-6:
        return frames

    body = frames[:usable].reshape(rows, span, ch)

    # позиция источника вдоль строки; по модулю — чтобы не выйти за строку
    idx = (np.arange(span, dtype=np.float64) * ratio) % span
    base = np.floor(idx).astype(np.int64)
    frac = (idx - base).astype(np.float32)[:, None]
    nxt = (base + 1) % span

    out = body[:, base, :] * (1.0 - frac) + body[:, nxt, :] * frac
    result = frames.copy()
    result[:usable] = out.reshape(usable, ch)
    return result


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


def apply_audio_fx(pcm: np.ndarray, params: Params,
                   row_len: int = 0) -> np.ndarray:
    """Цепочка эффектов над PCM до mp3.

    Порядок как в реальной педалборде: EQ → компрессор → питч → дисторшн →
    хорус → ринг → дилей → реверб. Длина всегда сохраняется, чтобы сигнал
    остался выровнен с картинкой. row_len — длина строки пикселей в потоке,
    в сэмплах одного канала: по ней питч растягивает сигнал построчно.
    """
    active = (params.fx_distortion or params.fx_delay or params.fx_reverb
              or params.fx_pitch or params.fx_comp or params.fx_chorus
              or params.fx_ring or any((params.eq_60, params.eq_170,
                                        params.eq_400, params.eq_1000,
                                        params.eq_3000, params.eq_8000)))
    if not active:
        return pcm
    sr = params.sample_rate
    ch = params.channels
    x = pcm.astype(np.float32) / 32768.0
    frames = x.reshape(-1, ch) if ch > 1 else x.reshape(-1, 1)

    if any((params.eq_60, params.eq_170, params.eq_400, params.eq_1000,
            params.eq_3000, params.eq_8000)):
        frames = _equalizer(frames, params, sr)
    if params.fx_comp > 0:
        frames = _compressor(frames, params)
    if abs(params.fx_pitch) > 0.01:
        frames = _pitch_shift(frames, params, row_len)
    if params.fx_distortion > 0:
        a = params.fx_distortion / 100.0
        drive = 1.0 + a * 9.0
        driven = np.tanh(frames * drive)
        frames = frames * (1.0 - a) + driven * a
    if params.fx_chorus > 0:
        frames = _chorus(frames, params, sr)
    if params.fx_ring > 0:
        frames = _ring_mod(frames, params, sr)
    if params.fx_delay > 0:
        frames = _delay_line(frames, params, sr)
    if params.fx_reverb > 0:
        frames = _reverb(frames, params, sr, seed=params.seed)

    y = frames.reshape(-1)
    np.clip(y, -1.0, 1.0, out=y)
    return np.rint(y * 32767.0).astype(np.int16)


def _row_frames(layout: str, shape: tuple, params: Params) -> int:
    """Длина строки потока в сэмплах одного канала (или 0, если не знаем).

    Нужна питчу: он пересэмплирует сигнал построчно, и без правильной длины
    строки эффект развалил бы кадр на горизонтальную гребёнку.
    """
    if layout == "blocks":
        if len(shape) < 7:
            return 0
        _, _oh, _ow, c, side = shape[:5]
        row_bytes = side * c
    elif layout == "columns":
        h, _w, c = shape
        row_bytes = h * c
    elif layout == "planar":
        _h, w, _c = shape
        row_bytes = w
    else:
        _h, w, c = shape
        row_bytes = w * c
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

    if (params.fx_distortion or params.fx_delay or params.fx_reverb
            or params.fx_pitch or params.fx_comp or params.fx_chorus
            or params.fx_ring or params.eq_60 or params.eq_170
            or params.eq_400 or params.eq_1000 or params.eq_3000
            or params.eq_8000):
        data = apply_audio_fx(data, params, row_frames)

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

    flat, shape = to_stream_bytes(work, params.layout, params.block_side)
    expected = flat.size
    row_frames = _row_frames(params.layout, shape, params)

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
                pcm = bytes_to_pcm(flat, params)

    out_flat = pcm_to_bytes(pcm, expected, params)
    result = from_stream_bytes(out_flat, params.layout, shape).copy()

    # --- геометрия после кодека
    if params.shift or params.jitter:
        result = shift_rows(result, params.shift, params.block, params.jitter,
                            params.seed)
    if params.wave_amp:
        result = wave_shift(result, params.wave_amp, params.wave_freq)
    if params.scan:
        result = vertical_scan(result, params.scan, params.scan_block)
    if params.mosaic:
        result = mosaic(result, params.mosaic, params.mosaic_shift, params.seed)
    if params.chroma:
        result = chroma_split(result, params.chroma)
    if params.ghost:
        result = ghost_trail(result, params.ghost, params.ghost_delay)

    # --- цвет после кодека
    if params.sort_amount:
        result = pixel_sort(result, params.sort_amount, params.sort_threshold,
                            params.seed)
    if params.solarize:
        result = solarize(result, params.solarize, params.solarize_at)
    if params.invert:
        result = invert_mix(result, params.invert)
    if params.blend < 1.0:
        result = blend_images(result, original, params.blend)

    delta = np.abs(result.astype(np.int16) - original.astype(np.int16))
    stats["mean_delta"] = float(delta.mean())
    return result, warnings, stats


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

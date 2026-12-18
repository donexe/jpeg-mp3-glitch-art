"""ffmpeg для браузера: вместо бинарника — ffmpeg.wasm в воркере.

При сборке сайта (`make_web.py`) этот файл встаёт на место
`mp3glitch/ffmpeg.py`, поэтому движок не знает, что работает в браузере:
он по-прежнему зовёт `run_bytes(args, data)` и получает байты на выходе.

Мост `glitchFF` объявлен в `worker.js`: он кладёт входной поток в MEMFS
ffmpeg.wasm, синхронно запускает ядро и возвращает код и stderr. Данные
ходят частями (по 8 МБ): одну байтовую строку на сотни мегабайт Pyodide
сконвертировать не может. Файловые аргументы (пути временных mp3)
копируются между файловой системой Python и файловой системой wasm-ядра.
"""
from __future__ import annotations

import base64
import contextlib
import json
import tempfile
from pathlib import Path

# Мост из worker.js лежит на глобальном объекте воркера; `from js import`
# видит только то, что Pyodide успел собрать, поэтому берём его явно.
import js as _js


class FFmpegError(RuntimeError):
    pass


def app_dir() -> Path:
    """Временная папка сессии; нужна `presets.py` (папка пользовательских пресетов)."""
    return Path("/work/presets")


def find_ffmpeg() -> str:
    # ядро уже загружено воркером — путь ему не нужен
    return "ffmpeg.wasm"


def has_mp3lame(exe: str) -> bool:
    # @ffmpeg/core 0.12.10 собран с libmp3lame
    return True


def kill_all() -> None:
    # прервать синхронный вызов wasm-ядра нельзя; превью «последний побеждает»
    # устроено на стороне интерфейса
    pass


@contextlib.contextmanager
def make_tempdir():
    with tempfile.TemporaryDirectory(prefix="mp3glitch_") as td:
        yield td


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


# Предел обмена «Python ↔ JS»: одна base64-строка на 119 МБ (159 млн символов)
# роняет конвертацию в Pyodide (JS RangeError: Invalid array length).
CHUNK = 8 * 1024 * 1024


def _put_file(path: str, data: bytes) -> None:
    """Кладёт файл в MEMFS ffmpeg.wasm частями."""
    _js.glitchFF.beginWrite(path)
    for i in range(0, len(data), CHUNK):
        _js.glitchFF.writePart(_b64(data[i:i + CHUNK]))
    _js.glitchFF.endWrite()


def _read_file(path: str) -> bytes | None:
    """Забирает файл из MEMFS частями; None, если файла нет."""
    total = int(_js.glitchFF.statSize(path))
    if total < 0:
        return None
    out = bytearray()
    off = 0
    while off < total:
        part = bytes(_js.glitchFF.readChunk(path, off, CHUNK))
        if not part:
            break
        out += part
        off += len(part)
    return bytes(out)


def run_bytes(args: list[str], data: bytes | None = None,
              timeout: float | None = None) -> bytes:
    """Запускает ffmpeg.wasm: stdin через pipe:0, файлы через MEMFS."""
    args = [str(a) for a in args]
    paths = [a for a in args if a.startswith("/")]

    # 1. Файлы, которые Python уже подготовил (tempdir с mp3), кладём в MEMFS
    for a in paths:
        p = Path(a)
        if p.is_file():
            _put_file(a, p.read_bytes())
        else:
            _js.glitchFF.mkdirs(str(p.parent))

    if data is not None:
        _put_file("/in.bin", data)

    code, out_size, err = json.loads(
        _js.glitchFF.exec(json.dumps(args), data is not None))

    # 2. Всё, что ядро создало или переписало, возвращаем в файловую систему Python
    for a in paths:
        if _js.glitchFF.changed(a) != "1":
            continue
        got = _read_file(a)
        if got is not None:
            p = Path(a)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(got)

    # stdout ядра (PCM на сотни мегабайт — только для успешных запусков)
    out = b""
    if code == 0 and out_size >= 0:
        out = _read_file("/out.bin") or b""
    _js.glitchFF.remove("/out.bin")

    # 3. Файлы в MEMFS ffmpeg.wasm больше не нужны: это была не его зона
    # хранения, а способ передать данные. Без уборки они копятся в wasm-памяти
    # ядра от запуска к запуску (у Python свой tempdir, он чистится сам).
    for a in paths:
        _js.glitchFF.remove(a)

    if code != 0:
        raise FFmpegError((err or "").strip() or f"ffmpeg.wasm завершился с кодом {code}")
    return out

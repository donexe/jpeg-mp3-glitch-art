"""ffmpeg для браузера: вместо бинарника — ffmpeg.wasm в воркере.

При сборке сайта (`make_web.py`) этот файл встаёт на место
`mp3glitch/ffmpeg.py`, поэтому движок не знает, что работает в браузере:
он по-прежнему зовёт `run_bytes(args, data)` и получает байты на выходе.

Мост `glitchFF` объявлен в `worker.js`: он кладёт входной поток в MEMFS
ffmpeg.wasm, синхронно запускает ядро и возвращает stdout, код и stderr.
Файловые аргументы (пути временных mp3) копируются между файловой
системой Python и файловой системой wasm-ядра.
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


def run_bytes(args: list[str], data: bytes | None = None,
              timeout: float | None = None) -> bytes:
    """Запускает ffmpeg.wasm: stdin через pipe:0, файлы через MEMFS."""
    args = [str(a) for a in args]
    paths = [a for a in args if a.startswith("/")]
    written: dict[str, str] = {}

    # 1. Файлы, которые Python уже подготовил (tempdir с mp3), кладём в MEMFS
    for a in paths:
        p = Path(a)
        if p.is_file():
            b64 = _b64(p.read_bytes())
            _js.glitchFF.writeFile(a, b64)
            written[a] = b64
        else:
            _js.glitchFF.mkdirs(str(p.parent))

    if data is not None:
        _js.glitchFF.setInput(_b64(data))

    code, out_b64, err = json.loads(_js.glitchFF.exec(json.dumps(args), data is not None))

    # 2. Всё, что ядро создало или переписало, возвращаем в файловую систему Python
    for a in paths:
        got = _js.glitchFF.readFile(a)
        if got and got != written.get(a):
            p = Path(a)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(base64.b64decode(got))

    # 3. Файлы в MEMFS ffmpeg.wasm больше не нужны: это была не его зона
    # хранения, а способ передать данные. Без уборки они копятся в wasm-памяти
    # ядра от запуска к запуску (у Python свой tempdir, он чистится сам).
    for a in paths:
        _js.glitchFF.remove(a)

    if code != 0:
        raise FFmpegError((err or "").strip() or f"ffmpeg.wasm завершился с кодом {code}")
    return base64.b64decode(out_b64) if out_b64 else b""

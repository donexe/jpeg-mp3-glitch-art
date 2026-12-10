"""Поиск и вызов ffmpeg.

Приложение не тащит свой бинарник: ищет системный ffmpeg в PATH,
рядом с проектом и в сохранённом конфиге.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

ENV_VAR = "MP3GLITCH_FFMPEG"

_lock = threading.Lock()
_running: dict[int, subprocess.Popen] = {}
_next_id = 0


class FFmpegError(RuntimeError):
    pass


def app_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def config_path() -> Path:
    """Конфиг: %LOCALAPPDATA%\\MP3Glitch на Windows, ~/.config/mp3glitch иначе."""
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home())
        return base / "MP3Glitch" / "config.json"
    base = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    return base / "mp3glitch" / "config.json"


def _read_config() -> dict:
    try:
        return json.loads(config_path().read_text("utf-8"))
    except Exception:
        return {}


def save_ffmpeg_path(path: str) -> None:
    cfg = _read_config()
    cfg["ffmpeg"] = str(path)
    p = config_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(cfg, indent=2), "utf-8")


def _candidates() -> list[Path]:
    out: list[Path] = []
    env = os.environ.get(ENV_VAR)
    if env:
        out.append(Path(env))
    cfg = _read_config().get("ffmpeg")
    if cfg:
        out.append(Path(cfg))
    local = app_dir()
    out += [
        local / "ffmpeg.exe",
        local / "ffmpeg",
        local / "ffmpeg" / "bin" / "ffmpeg.exe",
        local / "ffmpeg" / "bin" / "ffmpeg",
        local / "bin" / "ffmpeg.exe",
        local / "bin" / "ffmpeg",
    ]
    which = shutil.which("ffmpeg")
    if which:
        out.append(Path(which))
    out += [
        Path("/opt/homebrew/bin/ffmpeg"),
        Path("/usr/local/bin/ffmpeg"),
        Path("/usr/bin/ffmpeg"),
        Path(r"C:\Program Files\FFMPEG\bin\ffmpeg.exe"),
        Path(r"C:\ffmpeg\bin\ffmpeg.exe"),
        Path(r"C:\Program Files\ffmpeg\bin\ffmpeg.exe"),
    ]
    return out


def find_ffmpeg() -> str | None:
    for c in _candidates():
        try:
            if c.is_file():
                return str(c)
        except OSError:
            continue
    return None


def has_mp3lame(exe: str) -> bool:
    try:
        r = subprocess.run(
            [exe, "-hide_banner", "-loglevel", "quiet", "-encoders"],
            capture_output=True, timeout=20,
        )
        return b"libmp3lame" in r.stdout + r.stderr
    except Exception:
        return False


def run_bytes(args: list[str], data: bytes | None = None, timeout: float | None = None) -> bytes:
    """Запускает ffmpeg с данными на stdin, возвращает stdout."""
    global _next_id
    exe = find_ffmpeg()
    if not exe:
        raise FFmpegError("ffmpeg не найден")
    cmd = [exe, "-hide_banner", "-loglevel", "error", "-nostdin", *args]
    with _lock:
        jid = _next_id
        _next_id += 1
    proc = subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, shell=False,
    )
    with _lock:
        _running[jid] = proc
    try:
        out, err = proc.communicate(input=data, timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        raise FFmpegError("ffmpeg: таймаут")
    finally:
        with _lock:
            _running.pop(jid, None)
    if proc.returncode != 0:
        msg = (err or b"").decode("utf-8", "replace").strip()
        raise FFmpegError(msg or f"ffmpeg завершился с кодом {proc.returncode}")
    return out


def kill_all() -> None:
    with _lock:
        procs = list(_running.values())
    for p in procs:
        try:
            p.kill()
        except Exception:
            pass


def make_tempdir() -> tempfile.TemporaryDirectory:
    return tempfile.TemporaryDirectory(prefix="mp3glitch_")

"""Собирает портативную сборку: один exe + ffmpeg рядом, всё в zip.

Запуск (из корня проекта):
    python make_release.py              # взять версию из mp3glitch/__init__.py
    python make_release.py 1.2.0        # переопределить версию

Что делает:
  1. Проверяет, что ffmpeg с libmp3lame уже лежит в build/ffmpeg;
     если нет — скачивает готовый статический билд под текущую ОС.
  2. Собирает exe через PyInstaller (onefile, без консоли, со иконкой).
  3. Кладёт рядом ffmpeg, лицензию, README и короткую инструкцию.
  4. Упаковывает всё в dist/JPEG-MP3-Glitch-<версия>-<os>.zip.

Скрипт намеренно не требует ничего, кроме PyInstaller: в CI он же и
используется, поэтому локальная и релизная сборка не расходятся.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BUILD = ROOT / "build"
DIST = ROOT / "dist"
FFDIR = BUILD / "ffmpeg"
APP_NAME = "JPEG-MP3-Glitch"

# Готовые статические сборки ffmpeg под каждую ОС (с libmp3lame внутри).
FFMPEG_URLS = {
    "win": "https://github.com/GyanD/codexffmpeg/releases/download/"
           "7.1/ffmpeg-7.1-essentials_build.zip",
    "linux": "https://johnvansickle.com/ffmpeg/releases/"
             "ffmpeg-release-amd64-static.tar.xz",
    "mac": None,  # на macOS ставится brew-ом, архив не нужен
}


def project_version() -> str:
    text = (ROOT / "mp3glitch" / "__init__.py").read_text(encoding="utf-8")
    match = re.search(r'__version__\s*=\s*"([^"]+)"', text)
    if not match:
        raise SystemExit("не нашёл __version__ в mp3glitch/__init__.py")
    return match.group(1)


def os_tag() -> str:
    return {"Windows": "win", "Linux": "linux",
            "Darwin": "mac"}.get(platform.system(), "linux")


def exe_name() -> str:
    return f"{APP_NAME}.exe" if os_tag() == "win" else APP_NAME


# ------------------------------------------------------------------ ffmpeg ---
def has_mp3lame(exe: Path) -> bool:
    try:
        out = subprocess.run(
            [str(exe), "-hide_banner", "-loglevel", "quiet", "-encoders"],
            capture_output=True, timeout=30,
        )
    except Exception:  # noqa: BLE001
        return False
    return b"libmp3lame" in out.stdout + out.stderr


def local_ffmpeg() -> Path | None:
    """Ищет уже скачанный ffmpeg в build/ffmpeg (с проверкой libmp3lame)."""
    for candidate in FFDIR.rglob("ffmpeg*"):
        if candidate.is_file() and has_mp3lame(candidate):
            return candidate
    return None


def download(url: str, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    print(f"      скачиваю {url}")
    with urllib.request.urlopen(url, timeout=180) as resp, \
            open(target, "wb") as fh:
        shutil.copyfileobj(resp, fh)


def prepare_ffmpeg() -> Path:
    found = local_ffmpeg()
    if found:
        print(f"      ffmpeg уже есть: {found}")
        return found

    tag = os_tag()
    url = FFMPEG_URLS.get(tag)
    if not url:
        raise SystemExit(
            f"для {tag} готовый ffmpeg не качается — положите бинарник в "
            f"{FFDIR} (нужен libmp3lame)")

    FFDIR.mkdir(parents=True, exist_ok=True)
    archive = BUILD / ("ffmpeg.zip" if tag == "win" else "ffmpeg.tar.xz")
    download(url, archive)

    print("      распаковываю")
    if tag == "win":
        with zipfile.ZipFile(archive) as zf:
            for name in zf.namelist():
                if Path(name).name.lower() == "ffmpeg.exe":
                    with zf.open(name) as src, open(FFDIR / "ffmpeg.exe",
                                                    "wb") as dst:
                        shutil.copyfileobj(src, dst)
                    break
    else:
        subprocess.run(["tar", "-xf", str(archive), "-C", str(FFDIR)],
                       check=True)
    archive.unlink(missing_ok=True)

    exe = local_ffmpeg()
    if not exe:
        raise SystemExit("ffmpeg не распаковался или собран без libmp3lame")
    if os_tag() != "win":
        exe.chmod(0o755)
    print(f"      готов: {exe}")
    return exe


# --------------------------------------------------------------- pyinstaller ---
def build_exe(version: str) -> Path:
    icon = ROOT / "assets" / "icon.ico"
    args = [
        sys.executable, "-m", "PyInstaller",
        "--noconfirm", "--clean", "--onefile", "--windowed",
        "--name", APP_NAME,
        "--distpath", str(DIST), "--workpath", str(BUILD / "pyi"),
        "--specpath", str(BUILD),
        "--add-data", f"{ROOT / 'mp3glitch'}{os.pathsep}mp3glitch",
        "--hidden-import", "PIL._tkinter_finder",
        "--exclude-module", "matplotlib",
        "--exclude-module", "pandas",
        "--exclude-module", "scipy",
        "--exclude-module", "pytest",
        str(ROOT / "app.py"),
    ]
    if icon.is_file():
        args[-1:-1] = ["--icon", str(icon)]
    print("      PyInstaller …")
    subprocess.run(args, check=True, cwd=ROOT)
    exe = DIST / exe_name()
    if not exe.is_file():
        raise SystemExit(f"PyInstaller не создал {exe}")
    return exe


# ------------------------------------------------------------------ упаковка ---
README_TXT = """JPEG ↔ MP3 GLITCH {version}
========================

Что это
-------
Запустите {app} — откроется окно. Нажмите «Открыть…», выберите любую
картинку, тыкните пресет слева. Всё считается локально, интернет не нужен.

Установка не требуется: ни Python, ни ffmpeg ставить не надо —
ffmpeg.exe лежит в этой же папке.

Если Windows ругается «неизвестный издатель»
------------------------------------------------
Это обычное предупреждение SmartScreen для программ без платной подписи.
Нажмите «Подробнее» → «Выполнить в любом случае».

Первый запуск может занять 2–3 секунды: программа распаковывается.

Управление
----------
* пресеты слева — готовые рецепты, 42 штуки;
* ползунки — точная настройка, 65 регуляторов; превью пересчитывается, когда
  вы отпускаете ползунок, а не на каждое движение;
* «Порядок» в «Раскладке» — главный регулятор: то же изображение при другом
  обходе кодек видит совсем иначе;
* «Второй проход» — раскладка для второго mp3-цикла (змейка → mp3 → столбцы
  → mp3 даёт не то же, что дважды змейка);
* колесо мыши над ползунком ничего не меняет — оно прокручивает панель;
* «1:1» — посмотреть артефакты в реальном масштабе;
* «Оригинал» — сравнить с исходником;
* «Сохранить JPEG» — экспорт в полном разрешении.

Свои пресеты
------------
Настроили картинку — нажмите «Сохранить пресет», введите название.
Файл .json ляжет в папку presets рядом с этой программой, и пресет сразу
появится списком «Мои пресеты» в левой панели.
«Загрузить пресет» открывает любой .json (в том числе присланный другу),
правый клик по своему пресету — удалить.

Подробности и физика эффектов — в README.md и EFFECTS.md рядом.
Лицензия MIT.
"""


def make_zip(exe: Path, ffmpeg: Path, version: str) -> Path:
    tag = os_tag()
    DIST.mkdir(parents=True, exist_ok=True)
    bundle = BUILD / "bundle"
    if bundle.exists():
        shutil.rmtree(bundle)
    bundle.mkdir(parents=True)

    shutil.copy2(exe, bundle / exe.name)
    target_ff = "ffmpeg.exe" if tag == "win" else "ffmpeg"
    shutil.copy2(ffmpeg, bundle / target_ff)
    if tag != "win":
        (bundle / target_ff).chmod(0o755)

    for name in ("README.md", "EFFECTS.md", "LICENSE"):
        src = ROOT / name
        if src.is_file():
            shutil.copy2(src, bundle / name)

    # папка для пользовательских пресетов рядом с exe — чтобы не искать
    (bundle / "presets").mkdir(parents=True, exist_ok=True)
    (bundle / "presets" / "README.txt").write_text(
        "Сюда сохраняются пресеты из приложения (.json).\n"
        "Кнопки «Сохранить пресет» / «Загрузить пресет» — в левой панели.\n"
        "Пресеты из других источников можно просто положить в эту папку.\n",
        encoding="utf-8")

    (bundle / "КАК-ЗАПУСТИТЬ.txt").write_text(
        README_TXT.format(version=version, app=exe.name), encoding="utf-8")

    zip_name = f"{APP_NAME}-{version}-{tag}.zip"
    out = DIST / zip_name
    out.unlink(missing_ok=True)
    print(f"      пакую {zip_name}")
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for path in sorted(bundle.rglob("*")):
            if path.is_file():
                zf.write(path, path.relative_to(bundle))
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("version", nargs="?", default=None)
    args = parser.parse_args()

    version = args.version or project_version()
    tag = os_tag()
    print("=" * 52)
    print(f" сборка {APP_NAME} {version} ({tag})")
    print("=" * 52)

    print("[1/3] ffmpeg")
    ffmpeg = prepare_ffmpeg()

    print("[2/3] exe")
    exe = build_exe(version)
    print(f"      готов: {exe} ({exe.stat().st_size / 1048576:.1f} МБ)")

    print("[3/3] архив")
    archive = make_zip(exe, ffmpeg, version)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    checksum = archive.with_suffix(archive.suffix + ".sha256")
    checksum.write_text(f"{digest}  {archive.name}\n", encoding="utf-8")

    meta = {"version": version, "os": tag,
            "archive": archive.name,
            "bytes": archive.stat().st_size,
            "sha256": digest}
    (DIST / "release.json").write_text(json.dumps(meta, indent=2),
                                       encoding="utf-8")
    print(f"\nготово: {archive} "
          f"({archive.stat().st_size / 1048576:.1f} МБ)")
    print(f"sha256: {digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
"""Точка входа: запускает GUI из локального .venv или из собранного exe."""
from __future__ import annotations

import sys
from pathlib import Path

# В исходниках модули лежат рядом; в сборке PyInstaller они уже внутри exe,
# и подмешивать путь не нужно (иначе sys.path указывает в никуда).
if not getattr(sys, "frozen", False):
    sys.path.insert(0, str(Path(__file__).resolve().parent))


def _check_runtime() -> str | None:
    try:
        import numpy  # noqa: F401
        import PIL  # noqa: F401
    except ImportError as exc:
        return (
            f"Не хватает зависимости: {exc.name}.\n\n"
            "Запустите setup.bat один раз — он создаст .venv и поставит всё "
            "нужное, после чего приложение будет работать."
        )
    return None


def _show_error(message: str) -> None:
    """Сообщение об ошибке: окно, а в собранной версии ещё и лог рядом."""
    if getattr(sys, "frozen", False):
        try:
            Path(sys.executable).with_name("error.log").write_text(
                message, encoding="utf-8")
        except OSError:
            pass
    print(message, file=sys.stderr)
    try:
        import tkinter as tk
        from tkinter import messagebox
        root = tk.Tk()
        root.withdraw()
        messagebox.showerror("MP3 Glitch", message)
        root.destroy()
    except Exception:  # noqa: BLE001
        pass


def main() -> int:
    problem = _check_runtime()
    if problem:
        _show_error(problem)
        return 1

    try:
        from mp3glitch.gui import main as gui_main
        return gui_main()
    except Exception as exc:  # noqa: BLE001
        _show_error(f"{type(exc).__name__}: {exc}\n\n"
                    "Если это повторяется, пришлите этот текст автору.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

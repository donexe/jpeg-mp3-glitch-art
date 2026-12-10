"""Точка входа: запускает GUI из локального .venv."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def _check_runtime() -> str | None:
    try:
        import numpy  # noqa: F401
        import PIL  # noqa: F401
    except ImportError as exc:
        return (
            f"Не хватает зависимости: {exc.name}.\n\n"
            "Запустите setup.bat один раз — он создаст .venv и поставит всё "
            "нужное, после чего ярлык «MP3 Glitch» будет работать."
        )
    return None


def main() -> int:
    problem = _check_runtime()
    if problem:
        print(problem, file=sys.stderr)
        try:
            import tkinter as tk
            from tkinter import messagebox
            root = tk.Tk()
            root.withdraw()
            messagebox.showerror("MP3 Glitch", problem)
            root.destroy()
        except Exception:
            pass
        return 1

    from mp3glitch.gui import main as gui_main
    return gui_main()


if __name__ == "__main__":
    raise SystemExit(main())

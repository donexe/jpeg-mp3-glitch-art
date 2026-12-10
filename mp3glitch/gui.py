"""GUI: контролируемое ухудшение JPEG через MP3-кодек.

Принципы:
  * фоновая обработка в одном потоке, всегда берётся последняя задача;
  * превью считается на уменьшенной копии, экспорт — на полном размере;
  * все геометрические параметры заданы в процентах, поэтому превью и
    экспорт выглядят одинаково при любом разрешении.
"""
from __future__ import annotations

import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, simpledialog, ttk

import numpy as np
from PIL import Image, ImageTk

from . import engine, ffmpeg, presets
from .params import (LAYOUTS, MODES, PRESETS, SAMPLE_RATES, SUBSAMPLINGS,
                     Params, nearest_bitrate)

PREVIEW_SIDE = 900
DEBOUNCE_MS = 200

BG = "#0f1116"
PANEL = "#171a21"
PANEL_HI = "#20242d"
PANEL_HI2 = "#2a2f3a"
STROKE = "#2b3039"
TEXT = "#e9ecf2"
MUTED = "#8790a0"
DIM = "#5c6575"
ACCENT = "#5b9dff"
ACCENT_HI = "#7cb0ff"
ACCENT_DIM = "#24384f"
WARN = "#ffb454"
ERROR = "#ff6b6b"
POST = "#c58cff"   # метка «после кодека» (пост-обработка)

FONT = "Segoe UI"
FONT_MONO = "Consolas"


def fmt_bytes(n: float) -> str:
    if n <= 0:
        return "—"
    if n < 1024:
        return f"{n:.0f} Б"
    if n < 1024 * 1024:
        return f"{n / 1024:.0f} КБ"
    return f"{n / (1024 * 1024):.1f} МБ"


# ---------------------------------------------------------------- воркер ---
class LatestWorker(threading.Thread):
    """Один поток, который всегда берёт только последнюю задачу."""

    def __init__(self, handle):
        super().__init__(daemon=True)
        self._handle = handle
        self._queue: queue.Queue = queue.Queue()
        self._wake = threading.Event()
        self._stop = False

    def submit(self, job) -> None:
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        self._queue.put(job)
        ffmpeg.kill_all()
        self._wake.set()

    def stop(self) -> None:
        self._stop = True
        ffmpeg.kill_all()
        self._wake.set()

    def run(self) -> None:
        while True:
            self._wake.wait()
            self._wake.clear()
            if self._stop:
                return
            try:
                job = self._queue.get_nowait()
            except queue.Empty:
                continue
            if self._stop:
                return
            self._handle(job)


class PreviewJob:
    def __init__(self, rgb: np.ndarray, params: Params):
        self.rgb = rgb
        self.params = params
        self.cancel = threading.Event()


# --------------------------------------------------------------- ползунок ---
class Slider(tk.Frame):
    """Ползунок с подписью, значением и подсказкой. Рисуется вручную,
    чтобы на Windows не зависеть от нативных тем ttk."""

    def __init__(self, master, label: str, variable: tk.DoubleVar, lo: float,
                 hi: float, step: float, fmt: str = "{:.0f}", hint: str = "",
                 on_change=None):
        super().__init__(master, bg=PANEL)
        self._var = variable
        self._lo, self._hi, self._step, self._fmt = lo, hi, step, fmt
        self._on_change = on_change
        self._dragging = False
        self._enabled = True

        head = tk.Frame(self, bg=PANEL)
        head.pack(fill="x")
        self._label = tk.Label(head, text=label, bg=PANEL, fg=TEXT,
                               font=(FONT, 9), anchor="w")
        self._label.pack(side="left")
        self._value = tk.Label(head, text="", bg=PANEL, fg=ACCENT,
                               font=(FONT_MONO, 9), anchor="e")
        self._value.pack(side="right")

        self._canvas = tk.Canvas(self, height=18, bg=PANEL,
                                 highlightthickness=0, bd=0, cursor="hand2")
        self._canvas.pack(fill="x", pady=(3, 0))
        self._canvas.bind("<Configure>", lambda e: self._draw())
        self._canvas.bind("<Button-1>", self._on_press)
        self._canvas.bind("<B1-Motion>", self._on_drag)
        self._canvas.bind("<ButtonRelease-1>", self._on_release)
        self._canvas.bind("<MouseWheel>", self._on_wheel)

        self._hint_label = None
        if hint:
            self._hint_label = tk.Label(self, text=hint, bg=PANEL, fg=DIM,
                                        font=(FONT, 8), anchor="w",
                                        justify="left", wraplength=300)
            self._hint_label.pack(fill="x", pady=(1, 0))

        self._var.trace_add("write", lambda *_: self._sync())
        self._sync()

    def set_enabled(self, flag: bool) -> None:
        """Приглушает зависимый ползунок, когда его основной эффект выключен."""
        if self._enabled == flag:
            return
        self._enabled = flag
        fg = TEXT if flag else DIM
        self._label.configure(fg=fg)
        self._value.configure(fg=ACCENT if flag else DIM)
        if self._hint_label is not None:
            self._hint_label.configure(fg=DIM if flag else "#3f4653")
        self._draw()
        if not flag:
            self._value.configure(text="—")

    # -------------------------------------------------------------- геометрия
    def _fraction(self) -> float:
        try:
            v = float(self._var.get())
        except (tk.TclError, ValueError):
            return 0.0
        span = self._hi - self._lo
        return 0.0 if span <= 0 else max(0.0, min(1.0, (v - self._lo) / span))

    def _set_from_x(self, x: float) -> None:
        w = max(1, self._canvas.winfo_width())
        pad = 8
        usable = max(1, w - 2 * pad)
        frac = max(0.0, min(1.0, (x - pad) / usable))
        value = self._lo + frac * (self._hi - self._lo)
        value = round(value / self._step) * self._step
        value = max(self._lo, min(self._hi, value))
        if abs(value - float(self._var.get())) > 1e-9:
            self._var.set(value)
        else:
            self._draw()

    def _on_press(self, event) -> None:
        self._dragging = True
        self._set_from_x(event.x)

    def _on_drag(self, event) -> None:
        if self._dragging:
            self._set_from_x(event.x)

    def _on_release(self, event) -> None:
        self._dragging = False
        self._set_from_x(event.x)
        if self._on_change:
            self._on_change()

    def _on_wheel(self, event) -> None:
        delta = self._step * (1 if event.delta > 0 else -1)
        value = max(self._lo, min(self._hi, float(self._var.get()) + delta))
        self._var.set(value)

    def _sync(self) -> None:
        try:
            self._value.configure(text=self._fmt.format(float(self._var.get())))
        except (tk.TclError, ValueError):
            pass
        self._draw()

    def _draw(self) -> None:
        c = self._canvas
        c.delete("all")
        w = max(1, c.winfo_width())
        h = 18
        pad = 8
        y = h // 2
        usable = max(1, w - 2 * pad)
        x = pad + usable * self._fraction()

        track = PANEL_HI2 if self._enabled else "#23272f"
        fill = ACCENT if self._enabled else "#3a4250"
        knob = ACCENT if self._enabled else "#4b5361"

        c.create_line(pad, y, w - pad, y, fill=track, width=3,
                      capstyle="round")
        if x > pad:
            c.create_line(pad, y, x, y, fill=fill, width=3, capstyle="round")
        c.create_oval(x - 6, y - 6, x + 6, y + 6, fill=knob, outline="")
        c.create_oval(x - 2.5, y - 2.5, x + 2.5, y + 2.5, fill="#0d1520",
                      outline="")


# ----------------------------------------------------------------- чипы ---
class Chip(tk.Frame):
    def __init__(self, master, text: str, command):
        super().__init__(master, bg=PANEL)
        self._selected = False
        self._btn = tk.Button(
            self, text=text, command=command, bd=0, relief="flat",
            bg=PANEL_HI, fg=TEXT, activebackground=PANEL_HI2,
            activeforeground=TEXT, font=(FONT, 9), anchor="w", padx=10,
            pady=5, cursor="hand2", highlightthickness=0,
        )
        self._btn.pack(fill="x")
        self._btn.bind("<Enter>", lambda e: self._paint(hover=True))
        self._btn.bind("<Leave>", lambda e: self._paint(hover=False))

    def _paint(self, hover: bool = False) -> None:
        if self._selected:
            bg = ACCENT_DIM
        elif hover:
            bg = PANEL_HI2
        else:
            bg = PANEL_HI
        self._btn.configure(bg=bg)

    def set_selected(self, flag: bool) -> None:
        self._selected = flag
        self._paint()


class ScrollFrame(tk.Frame):
    def __init__(self, master):
        super().__init__(master, bg=PANEL)
        self.canvas = tk.Canvas(self, bg=PANEL, highlightthickness=0, bd=0)
        self.bar = ttk.Scrollbar(self, orient="vertical",
                                 command=self.canvas.yview,
                                 style="Slim.Vertical.TScrollbar")
        self.canvas.pack(side="left", fill="both", expand=True)
        self.bar.pack(side="right", fill="y")
        self.canvas.configure(yscrollcommand=self.bar.set)

        self.body = tk.Frame(self.canvas, bg=PANEL)
        self._win = self.canvas.create_window((0, 0), window=self.body,
                                              anchor="nw")
        self.body.bind("<Configure>", self._on_body)
        self.canvas.bind("<Configure>", self._on_canvas)
        self.canvas.bind("<Enter>", lambda e: self.canvas.bind_all(
            "<MouseWheel>", self._wheel))
        self.canvas.bind("<Leave>", lambda e: self.canvas.unbind_all(
            "<MouseWheel>"))

    def _on_body(self, _e=None) -> None:
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))

    def _on_canvas(self, event) -> None:
        self.canvas.itemconfigure(self._win, width=event.width)

    def _wheel(self, event) -> None:
        if self.body.winfo_height() <= self.canvas.winfo_height():
            return
        self.canvas.yview_scroll(int(-event.delta / 120), "units")


# ------------------------------------------------------------- секции ---
class Section(tk.Frame):
    """Сворачиваемая секция-«ветка дерева»: заголовок с треугольником и тело.

    Клик по заголовку раскрывает/сворачивает содержимое. Так длинная панель
    не вываливает сразу все ползунки, а держит их в аккуратных группах.
    """

    def __init__(self, master, title: str, subtitle: str = "",
                 badge: tuple[str, str] | None = None, open: bool = True):
        super().__init__(master, bg=PANEL)
        self._open = open
        self._title = title

        self.header = tk.Frame(self, bg=PANEL, cursor="hand2")
        self.header.pack(fill="x", padx=12, pady=(12, 4))
        self._arrow = tk.Label(self.header, text="▼", bg=PANEL, fg=ACCENT,
                               font=(FONT, 9), width=2, anchor="w")
        self._arrow.pack(side="left")
        self._name = tk.Label(self.header, text=title.upper(), bg=PANEL,
                              fg=TEXT, font=(FONT, 9, "bold"), anchor="w")
        self._name.pack(side="left")
        if badge:
            text, color = badge
            self._badge = tk.Label(self.header, text=text, bg=PANEL, fg=color,
                                   font=(FONT, 7, "bold"), padx=6, pady=1)
            self._badge.pack(side="left", padx=(8, 0))
        if subtitle:
            tk.Label(self.header, text=subtitle, bg=PANEL, fg=DIM,
                     font=(FONT, 8), anchor="w").pack(side="left", padx=(8, 0))

        self.body = tk.Frame(self, bg=PANEL)
        tk.Frame(self, bg=STROKE, height=1).pack(fill="x", padx=12, pady=(4, 0))

        for w in [self.header, *self.header.winfo_children()]:
            w.bind("<Button-1>", self._toggle)
        self._apply()

    def _toggle(self, _event=None) -> None:
        self.set_open(not self._open)

    def set_open(self, flag: bool) -> None:
        self._open = flag
        self._apply()

    def _apply(self) -> None:
        self._arrow.configure(text="▼" if self._open else "▶")
        if self._open:
            self.body.pack(fill="x", pady=(2, 4))
        else:
            self.body.pack_forget()


# ----------------------------------------------------------------- превью ---
class Preview(tk.Canvas):
    def __init__(self, master):
        super().__init__(master, bg="#0b0d11", highlightthickness=0, bd=0)
        self._photo = None
        self._image: Image.Image | None = None
        self._original: Image.Image | None = None
        self._showing_original = False
        self._zoom = "fit"
        self._placeholder = ""
        self.bind("<Configure>", lambda e: self._redraw())

    def set_placeholder(self, text: str) -> None:
        self._placeholder = text
        self._image = None
        self._original = None
        self._redraw()

    def set_images(self, processed: Image.Image | None,
                   original: Image.Image | None) -> None:
        self._image = processed
        self._original = original
        self._placeholder = ""
        self._redraw()

    def show_original(self, flag: bool) -> None:
        self._showing_original = flag
        self._redraw()

    def set_zoom(self, mode: str) -> None:
        self._zoom = mode
        self._redraw()

    def _redraw(self) -> None:
        cw, ch = max(1, self.winfo_width()), max(1, self.winfo_height())
        self.delete("all")
        self._photo = None

        img = self._original if self._showing_original else self._image
        if img is None:
            if self._placeholder:
                self.create_text(cw // 2, ch // 2, text=self._placeholder,
                                 fill=DIM, font=(FONT, 11), justify="center",
                                 width=max(220, cw - 120))
            return

        iw, ih = img.size
        avail_w, avail_h = cw - 32, ch - 32
        if self._zoom == "100":
            if iw > avail_w or ih > avail_h:
                cx, cy = iw // 2, ih // 2
                half_w, half_h = min(iw, avail_w) // 2, min(ih, avail_h) // 2
                img = img.crop((cx - half_w, cy - half_h,
                                cx + half_w, cy + half_h))
            view = img
        else:
            scale = min(avail_w / iw, avail_h / ih)
            if scale >= 1.0:
                scale = min(scale, 3.0)
            nw = max(1, int(iw * scale))
            nh = max(1, int(ih * scale))
            view = img if (nw, nh) == (iw, ih) else img.resize(
                (nw, nh), Image.LANCZOS if scale < 1 else Image.BILINEAR)

        self._photo = ImageTk.PhotoImage(view)
        vw, vh = view.size
        x, y = (cw - vw) // 2, (ch - vh) // 2
        if self._showing_original:
            self.create_rectangle(x - 2, y - 2, x + vw + 2, y + vh + 2,
                                  outline=WARN)
        self.create_image(x, y, anchor="nw", image=self._photo)


# ------------------------------------------------------------- приложение ---
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("MP3 Glitch — ухудшение JPEG через mp3-кодек")
        self.geometry("1400x900")
        self.minsize(1060, 720)
        self.configure(bg=BG)
        self._setup_style()

        self._path: Path | None = None
        self._full: np.ndarray | None = None
        self._preview: np.ndarray | None = None
        self._preview_original: Image.Image | None = None
        self._processed: np.ndarray | None = None
        self._compare_on = False
        self._suppress = False
        self._debounce_id = None
        self._busy = False
        self._chips: dict[str, Chip] = {}
        self._user_chips: dict[Path, Chip] = {}
        self._slider_refs: dict[str, Slider] = {}

        self._build_vars()
        self._build_ui()
        self.worker = LatestWorker(self._run_job)
        self.worker.start()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        exe = ffmpeg.find_ffmpeg()
        if not exe:
            self._status("ffmpeg не найден — положите ffmpeg.exe рядом "
                         "с app.py или добавьте в PATH", WARN)
        elif not ffmpeg.has_mp3lame(exe):
            self._status("в найденном ffmpeg нет libmp3lame", ERROR)
        else:
            self._status(f"ffmpeg: {exe}")

    def _setup_style(self) -> None:
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure(".", background=BG, foreground=TEXT, font=(FONT, 9))
        style.configure("TFrame", background=BG)
        style.configure("TLabel", background=BG, foreground=TEXT)
        style.configure("Status.TLabel", background=BG, foreground=MUTED,
                        font=(FONT, 9))
        style.configure("TButton", background=PANEL_HI, foreground=TEXT,
                        bordercolor=STROKE, borderwidth=1,
                        focuscolor=PANEL_HI, padding=(12, 6), font=(FONT, 9))
        style.map("TButton",
                  background=[("active", PANEL_HI2), ("pressed", PANEL_HI2)],
                  foreground=[("disabled", DIM)])
        style.configure("Accent.TButton", background=ACCENT,
                        foreground="#08101f", font=(FONT, 9, "bold"),
                        bordercolor=ACCENT, padding=(14, 6))
        style.map("Accent.TButton",
                  background=[("active", ACCENT_HI), ("pressed", ACCENT)],
                  foreground=[("disabled", DIM)],
                  bordercolor=[("disabled", STROKE)])
        style.configure("Preset.TButton", background=PANEL_HI,
                        foreground=TEXT, font=(FONT, 9),
                        bordercolor=STROKE, borderwidth=1,
                        focuscolor=PANEL_HI, padding=(8, 5))
        style.map("Preset.TButton",
                  background=[("active", PANEL_HI2), ("pressed", PANEL_HI2)],
                  foreground=[("disabled", DIM)])
        style.configure("TCombobox", fieldbackground=PANEL_HI,
                        background=PANEL_HI, foreground=TEXT,
                        arrowcolor=TEXT, bordercolor=STROKE,
                        selectbackground=PANEL_HI, selectforeground=TEXT,
                        padding=3)
        style.map("TCombobox",
                  fieldbackground=[("readonly", PANEL_HI)],
                  foreground=[("readonly", TEXT)])
        self.option_add("*TCombobox*Listbox.background", PANEL_HI)
        self.option_add("*TCombobox*Listbox.foreground", TEXT)
        self.option_add("*TCombobox*Listbox.selectBackground", ACCENT_DIM)
        self.option_add("*TCombobox*Listbox.selectForeground", TEXT)
        style.configure("TCheckbutton", background=PANEL, foreground=TEXT,
                        focuscolor=PANEL)
        style.map("TCheckbutton", background=[("active", PANEL)],
                  indicatorcolor=[("selected", ACCENT), ("!selected", PANEL_HI)])
        style.configure("Slim.Vertical.TScrollbar", background=PANEL_HI2,
                        troughcolor=PANEL, bordercolor=PANEL, arrowcolor=MUTED,
                        width=8, arrowsize=8)

    # ---------------------------------------------------------------- vars ---
    def _build_vars(self) -> None:
        p = Params()
        # поток
        self.v_bitrate = tk.DoubleVar(value=p.bitrate)
        self.v_sr = tk.StringVar(value=str(p.sample_rate))
        self.v_channels = tk.StringVar(value="моно")
        self.v_vbr = tk.BooleanVar(value=p.vbr)
        self.v_vbrq = tk.DoubleVar(value=p.vbr_quality)
        self.v_split = tk.DoubleVar(value=p.split_spread)
        # раскладка
        self.v_mode = tk.StringVar(value=MODES[p.mode])
        self.v_layout = tk.StringVar(value=LAYOUTS[p.layout])
        self.v_block_side = tk.DoubleVar(value=p.block_side)
        # до кодека
        self.v_posterize = tk.DoubleVar(value=p.posterize)
        self.v_dither = tk.DoubleVar(value=p.dither)
        self.v_noise = tk.DoubleVar(value=p.noise)
        self.v_gain = tk.DoubleVar(value=round(p.gain * 100))
        # кодек
        self.v_cut = tk.DoubleVar(value=round(p.stream_cut * 100))
        self.v_corrupt = tk.DoubleVar(value=p.corrupt)
        self.v_passes = tk.DoubleVar(value=p.passes)
        # аудио-эффекты до кодека
        self.v_fx_dist = tk.DoubleVar(value=p.fx_distortion)
        self.v_fx_delay = tk.DoubleVar(value=p.fx_delay)
        self.v_fx_delay_time = tk.DoubleVar(value=p.fx_delay_time)
        self.v_fx_delay_fb = tk.DoubleVar(value=p.fx_delay_feedback)
        self.v_fx_reverb = tk.DoubleVar(value=p.fx_reverb)
        self.v_fx_reverb_size = tk.DoubleVar(value=p.fx_reverb_size)
        self.v_fx_pitch = tk.DoubleVar(value=p.fx_pitch)
        self.v_fx_comp = tk.DoubleVar(value=p.fx_comp)
        self.v_fx_comp_thr = tk.DoubleVar(value=p.fx_comp_threshold)
        self.v_fx_chorus = tk.DoubleVar(value=p.fx_chorus)
        self.v_fx_chorus_rate = tk.DoubleVar(value=p.fx_chorus_rate)
        self.v_fx_ring = tk.DoubleVar(value=p.fx_ring)
        self.v_fx_ring_freq = tk.DoubleVar(value=p.fx_ring_freq)
        # эквалайзер, 6 полос (дБ)
        self.v_eq_60 = tk.DoubleVar(value=p.eq_60)
        self.v_eq_170 = tk.DoubleVar(value=p.eq_170)
        self.v_eq_400 = tk.DoubleVar(value=p.eq_400)
        self.v_eq_1000 = tk.DoubleVar(value=p.eq_1000)
        self.v_eq_3000 = tk.DoubleVar(value=p.eq_3000)
        self.v_eq_8000 = tk.DoubleVar(value=p.eq_8000)
        # геометрия
        self.v_shift = tk.DoubleVar(value=p.shift)
        self.v_block = tk.DoubleVar(value=p.block)
        self.v_jitter = tk.DoubleVar(value=p.jitter)
        self.v_wave_amp = tk.DoubleVar(value=p.wave_amp)
        self.v_wave_freq = tk.DoubleVar(value=p.wave_freq)
        self.v_chroma = tk.DoubleVar(value=p.chroma)
        self.v_ghost = tk.DoubleVar(value=p.ghost)
        self.v_ghost_delay = tk.DoubleVar(value=p.ghost_delay)
        self.v_scan = tk.DoubleVar(value=p.scan)
        self.v_scan_block = tk.DoubleVar(value=p.scan_block)
        self.v_mosaic = tk.DoubleVar(value=p.mosaic)
        self.v_mosaic_shift = tk.DoubleVar(value=p.mosaic_shift)
        # цвет
        self.v_sort = tk.DoubleVar(value=p.sort_amount)
        self.v_sort_thr = tk.DoubleVar(value=p.sort_threshold)
        self.v_crush = tk.DoubleVar(value=p.crush_bits)
        self.v_solarize = tk.DoubleVar(value=p.solarize)
        self.v_solarize_at = tk.DoubleVar(value=p.solarize_at)
        self.v_invert = tk.DoubleVar(value=p.invert)
        self.v_blend = tk.DoubleVar(value=round(p.blend * 100))
        self.v_seed = tk.DoubleVar(value=p.seed)
        # jpeg
        self.v_jq = tk.DoubleVar(value=p.jpeg_quality)
        self.v_jpasses = tk.DoubleVar(value=p.jpeg_passes)
        self.v_subsample = tk.StringVar(value=SUBSAMPLINGS[p.jpeg_subsampling])
        self.v_progressive = tk.BooleanVar(value=p.jpeg_progressive)

        self._numeric_vars = (
            self.v_bitrate, self.v_split, self.v_block_side, self.v_posterize,
            self.v_dither, self.v_noise, self.v_gain, self.v_cut,
            self.v_corrupt, self.v_passes, self.v_shift, self.v_block,
            self.v_jitter, self.v_wave_amp, self.v_wave_freq, self.v_chroma,
            self.v_ghost, self.v_ghost_delay, self.v_scan, self.v_scan_block,
            self.v_mosaic, self.v_mosaic_shift, self.v_sort, self.v_sort_thr,
            self.v_crush, self.v_solarize, self.v_solarize_at, self.v_invert,
            self.v_blend, self.v_seed, self.v_jq, self.v_jpasses, self.v_vbrq,
            self.v_fx_dist, self.v_fx_delay, self.v_fx_delay_time,
            self.v_fx_delay_fb, self.v_fx_reverb, self.v_fx_reverb_size,
            self.v_fx_pitch, self.v_fx_comp, self.v_fx_comp_thr,
            self.v_fx_chorus, self.v_fx_chorus_rate, self.v_fx_ring,
            self.v_fx_ring_freq, self.v_eq_60, self.v_eq_170, self.v_eq_400,
            self.v_eq_1000, self.v_eq_3000, self.v_eq_8000,
        )
        for var in self._numeric_vars:
            var.trace_add("write", lambda *_: self._on_param())
        for var in (self.v_vbr, self.v_progressive):
            var.trace_add("write", lambda *_: self._on_toggle())
        for var in (self.v_sr, self.v_channels, self.v_mode, self.v_layout,
                    self.v_subsample):
            var.trace_add("write", lambda *_: self._on_option())

    # ------------------------------------------------------------------ ui ---
    def _build_ui(self) -> None:
        header = tk.Frame(self, bg=PANEL, height=56)
        header.pack(fill="x", side="top")
        header.pack_propagate(False)

        left = tk.Frame(header, bg=PANEL)
        left.pack(side="left", padx=16)
        tk.Label(left, text="MP3 GLITCH", bg=PANEL, fg=TEXT,
                 font=(FONT, 13, "bold")).pack(side="left")
        tk.Label(left, text="  изображение → mp3 → изображение", bg=PANEL,
                 fg=DIM, font=(FONT, 9)).pack(side="left", pady=(2, 0))

        right = tk.Frame(header, bg=PANEL)
        right.pack(side="right", padx=16)
        self.btn_save = ttk.Button(right, text="Сохранить JPEG",
                                   style="Accent.TButton", width=17,
                                   command=self._save, state="disabled")
        self.btn_save.pack(side="right")
        ttk.Button(right, text="Открыть…", width=11,
                   command=self._open).pack(side="right", padx=(0, 10))

        tk.Frame(self, bg=STROKE, height=1).pack(fill="x")

        body = tk.Frame(self, bg=BG)
        body.pack(fill="both", expand=True)

        sidebar = tk.Frame(body, bg=PANEL, width=340)
        sidebar.pack(side="left", fill="y")
        sidebar.pack_propagate(False)
        scroller = ScrollFrame(sidebar)
        scroller.pack(fill="both", expand=True)
        self._build_controls(scroller.body)

        tk.Frame(body, bg=STROKE, width=1).pack(side="left", fill="y")

        stage = tk.Frame(body, bg="#0b0d11")
        stage.pack(side="left", fill="both", expand=True)

        self.preview = Preview(stage)
        self.preview.pack(fill="both", expand=True, padx=14, pady=(14, 8))

        bar = tk.Frame(stage, bg="#0b0d11")
        bar.pack(fill="x", padx=14, pady=(0, 12))

        self.btn_compare = ttk.Button(bar, text="Оригинал", width=12,
                                      command=self._toggle_compare)
        self.btn_compare.pack(side="left")
        ttk.Button(bar, text="Вписать", width=8,
                   command=lambda: self.preview.set_zoom("fit")
                   ).pack(side="left", padx=(8, 0))
        ttk.Button(bar, text="1:1", width=6,
                   command=lambda: self.preview.set_zoom("100")
                   ).pack(side="left", padx=(6, 0))

        self.lbl_info = ttk.Label(bar, text="", style="Status.TLabel")
        self.lbl_info.pack(side="right")

        footer = tk.Frame(self, bg=BG, height=26)
        footer.pack(fill="x", side="bottom")
        footer.pack_propagate(False)
        self.lbl_status = ttk.Label(footer, text="", style="Status.TLabel")
        self.lbl_status.pack(side="left", padx=16)

        self.preview.set_placeholder(
            "Откройте изображение кнопкой «Открыть…»\n\n"
            "Начните с пресета «Срыв строк».")

    def _section(self, parent: tk.Frame, title: str, subtitle: str = "",
                 badge: tuple[str, str] | None = None,
                 open: bool = True) -> Section:
        sec = Section(parent, title, subtitle, badge, open)
        sec.pack(fill="x")
        return sec

    def _slider(self, parent, label, var, lo, hi, step, fmt="{:.0f}",
                hint="", key: str = "") -> Slider:
        s = Slider(parent, label, var, lo, hi, step, fmt, hint,
                   on_change=self._on_param)
        s.pack(fill="x", padx=16, pady=(10, 0))
        if key:
            self._slider_refs[key] = s
        return s

    def _combo(self, parent, label, var, values, width=18) -> ttk.Combobox:
        row = tk.Frame(parent, bg=PANEL)
        row.pack(fill="x", padx=16, pady=(10, 0))
        tk.Label(row, text=label, bg=PANEL, fg=TEXT,
                 font=(FONT, 9)).pack(side="left")
        cb = ttk.Combobox(row, textvariable=var, values=values,
                          width=width, state="readonly")
        cb.pack(side="right")
        return cb

    def _build_controls(self, parent: tk.Frame) -> None:
        sec = self._section(parent, "Пресеты", open=True)
        body = sec.body
        wrap = tk.Frame(body, bg=PANEL)
        wrap.pack(fill="x", padx=16, pady=(2, 0))
        wrap.columnconfigure(0, weight=1, uniform="chip")
        wrap.columnconfigure(1, weight=1, uniform="chip")
        for i, name in enumerate(PRESETS):
            chip = Chip(wrap, name, lambda n=name: self._apply_preset(n))
            chip.grid(row=i // 2, column=i % 2, sticky="ew", padx=(0, 3),
                      pady=1)
            self._chips[name] = chip

        # кнопки работы с пользовательскими пресетами (.json рядом с прогой)
        actions = tk.Frame(body, bg=PANEL)
        actions.pack(fill="x", padx=16, pady=(10, 0))
        actions.columnconfigure(0, weight=1, uniform="act")
        actions.columnconfigure(1, weight=1, uniform="act")
        ttk.Button(actions, text="Сохранить пресет", style="Preset.TButton",
                   command=self._save_preset).grid(row=0, column=0, sticky="ew",
                                                   padx=(0, 3))
        ttk.Button(actions, text="Загрузить пресет", style="Preset.TButton",
                   command=self._load_preset).grid(row=0, column=1, sticky="ew",
                                                   padx=(3, 0))

        # контейнер под список сохранённых пресетов — наполняется заново
        self._user_wrap = tk.Frame(body, bg=PANEL)
        self._user_wrap.pack(fill="x", padx=16, pady=(2, 0))
        self._hint_user = tk.Label(
            body, text="", bg=PANEL, fg=DIM, font=(FONT, 8), justify="left",
            wraplength=296, anchor="w")
        self._refresh_user_presets()

        # ---------- ДО КОДЕКА ----------
        b = self._section(parent, "Поток mp3", subtitle="до кодека",
                          open=True).body
        self._slider(b, "Битрейт, кбит/с", self.v_bitrate, 8, 320, 8,
                     hint="Меньше — сильнее разрушение")
        self._combo(b, "Частота, Гц", self.v_sr,
                    [str(r) for r in SAMPLE_RATES], width=10)
        self._combo(b, "Каналы", self.v_channels, ["моно", "стерео"], width=10)
        self._slider(b, "Разброс битрейтов каналов, %", self.v_split, 0, 100, 1,
                     hint="R, G и B кодируются разными битрейтами — цвет "
                          "разваливается послойно")
        row = tk.Frame(b, bg=PANEL)
        row.pack(fill="x", padx=16, pady=(10, 0))
        tk.Checkbutton(row, text="переменный битрейт (VBR)", variable=self.v_vbr,
                       bg=PANEL, fg=TEXT, selectcolor=PANEL_HI,
                       activebackground=PANEL, activeforeground=TEXT,
                       font=(FONT, 9), bd=0, highlightthickness=0,
                       anchor="w").pack(fill="x")
        self._slider(b, "Качество VBR, 0–9", self.v_vbrq, 0, 9, 1,
                     hint="Работает при VBR: 0 — лучшее качество, 9 — хуже",
                     key="vbrq")

        # эхо и реверб — эффекты «педали» над сигналом ДО mp3
        b = self._section(parent, "Аудио-эффекты", subtitle="до кодека",
                          badge=("ЭКСПЕРИМЕНТ", WARN), open=False).body
        tk.Label(b, text="Сигнал здесь — сами пиксели, поэтому эффекты меняют "
                         "тон и размазывают картинку. Дальше это пережимает "
                         "mp3.", bg=PANEL, fg=DIM, font=(FONT, 8),
                 wraplength=296, justify="left", anchor="w").pack(
                     fill="x", padx=16, pady=(4, 0))
        self._slider(b, "Дисторшн, %", self.v_fx_dist, 0, 100, 1,
                     hint="Драйв и мягкое ограничение сигнала — контраст и цвет",
                     key="fx_dist")
        self._slider(b, "Дилей, %", self.v_fx_delay, 0, 100, 1,
                     hint="Эхо: сигнал повторяется со сдвигом — двойные контуры",
                     key="fx_delay")
        self._slider(b, "Время дилея, мс", self.v_fx_delay_time, 5, 200, 1,
                     key="fx_delay_time")
        self._slider(b, "Повторы дилея, %", self.v_fx_delay_fb, 0, 90, 1,
                     key="fx_delay_fb")
        self._slider(b, "Реверб, %", self.v_fx_reverb, 0, 100, 1,
                     hint="Диффузный хвост отражений — размытие и «стекло»",
                     key="fx_reverb")
        self._slider(b, "Размер реверба, %", self.v_fx_reverb_size, 0, 100, 1,
                     key="fx_reverb_size")

        b = self._section(parent, "Питч и компрессор", subtitle="до кодека",
                          badge=("ЭКСПЕРИМЕНТ", WARN), open=False).body
        tk.Label(b, text="Питч меняет «высоту» сигнала из пикселей — а значит "
                         "масштаб и частоту цветовых переходов.",
                 bg=PANEL, fg=DIM, font=(FONT, 8), wraplength=296,
                 justify="left", anchor="w").pack(fill="x", padx=16, pady=(4, 0))
        self._slider(b, "Питч, полутона", self.v_fx_pitch, -24, 24, 1,
                     hint="±12 — октава. Минус — ниже, плюс — выше",
                     key="fx_pitch")
        self._slider(b, "Компрессия, %", self.v_fx_comp, 0, 100, 1,
                     hint="Прижимает громкое, подтягивает тихое — ровнее тон",
                     key="fx_comp")
        self._slider(b, "Порог компрессора, %", self.v_fx_comp_thr, 0, 100, 1,
                     hint="Ниже порог — сильнее прижимает", key="fx_comp_thr")

        b = self._section(parent, "Эквалайзер", subtitle="6 полос, до кодека",
                          badge=("ЭКСПЕРИМЕНТ", WARN), open=False).body
        tk.Label(b, text="Усиление в дБ на полосе. Плюс — подчёркивает "
                         "частоту, минус — убирает. Крайние полосы сильнее "
                         "всего меняют картинку.",
                 bg=PANEL, fg=DIM, font=(FONT, 8), wraplength=296,
                 justify="left", anchor="w").pack(fill="x", padx=16, pady=(4, 0))
        self._slider(b, "60 Гц", self.v_eq_60, -18, 18, 1, fmt="{:+.0f} дБ")
        self._slider(b, "170 Гц", self.v_eq_170, -18, 18, 1, fmt="{:+.0f} дБ")
        self._slider(b, "400 Гц", self.v_eq_400, -18, 18, 1, fmt="{:+.0f} дБ")
        self._slider(b, "1 кГц", self.v_eq_1000, -18, 18, 1, fmt="{:+.0f} дБ")
        self._slider(b, "3 кГц", self.v_eq_3000, -18, 18, 1, fmt="{:+.0f} дБ")
        self._slider(b, "8 кГц", self.v_eq_8000, -18, 18, 1, fmt="{:+.0f} дБ")

        b = self._section(parent, "Хорус и ринг", subtitle="до кодека",
                          badge=("ЭКСПЕРИМЕНТ", WARN), open=False).body
        tk.Label(b, text="Хорус «удваивает» контуры с плавающей задержкой. "
                         "Ринг-модуляция умножает сигнал на несущую — "
                         "интерференция полосами.",
                 bg=PANEL, fg=DIM, font=(FONT, 8), wraplength=296,
                 justify="left", anchor="w").pack(fill="x", padx=16, pady=(4, 0))
        self._slider(b, "Хорус, %", self.v_fx_chorus, 0, 100, 1,
                     hint="Дрожание и двоение линий", key="fx_chorus")
        self._slider(b, "Скорость хоруса, %", self.v_fx_chorus_rate, 0, 100, 1,
                     key="fx_chorus_rate")
        self._slider(b, "Ринг-модуляция, %", self.v_fx_ring, 0, 100, 1,
                     hint="Металлический тон и цветовые искажения",
                     key="fx_ring")
        self._slider(b, "Несущая, Гц", self.v_fx_ring_freq, 1, 500, 1,
                     hint="Низкие частоты — широкие полосы, высокие — рябь",
                     key="fx_ring_freq")

        b = self._section(parent, "Раскладка пикселей", subtitle="до кодека",
                          open=True).body
        self._combo(b, "Режим", self.v_mode, list(MODES.values()))
        self._combo(b, "Порядок", self.v_layout, list(LAYOUTS.values()))
        self._slider(b, "Сторона плитки, % ширины", self.v_block_side, 1, 30, 1,
                     hint="Работает при порядке «блоками»: артефакты "
                          "локализуются в квадратах")
        tk.Label(b, text="Порядок обхода решает, выживет ли цвет: «по каналам» "
                         "его сохраняет, «RGB подряд» уводит в серый.",
                 bg=PANEL, fg=DIM, font=(FONT, 8), wraplength=296,
                 justify="left", anchor="w").pack(fill="x", padx=16,
                                                  pady=(6, 0))

        b = self._section(parent, "Подготовка сигнала", open=True).body
        self._slider(b, "Постеризация, уровней", self.v_posterize, 0, 8, 1,
                     hint="0 — выкл. Мало уровней — плакат", key="posterize")
        self._slider(b, "Дизеринг, %", self.v_dither, 0, 100, 1,
                     hint="Разбивает ступени постеризации в зерно",
                     key="dither")
        self._slider(b, "Шум перед кодеком", self.v_noise, 0, 40, 1,
                     hint="Кодек тратит биты на зерно, детали уходят")
        self._slider(b, "Амплитуда, %", self.v_gain, 5, 100, 1,
                     hint="Тише сигнал — мягче звон кодека")
        self._slider(b, "Проходов mp3", self.v_passes, 1, 6, 1,
                     hint="Каждый проход наращивает разрушение")

        # ---------- КОДЕК ----------
        b = self._section(parent, "Кодек", subtitle="mp3", open=True).body
        self._slider(b, "Обрезка потока, %", self.v_cut, 0, 90, 1,
                     hint="Ломает синхронизацию декодера — «плашки»")
        self._slider(b, "Повредить байты mp3, %", self.v_corrupt, 0, 10, 0.1,
                     fmt="{:.1f}",
                     hint="Портит случайные байты сжатого потока")

        # ---------- ПОСЛЕ КОДЕКА (пост-обработка) ----------
        b = self._section(parent, "Сдвиг строк", subtitle="после кодека",
                          badge=("ПОСТ", POST), open=True).body
        self._slider(b, "Сдвиг, % ширины", self.v_shift, -40, 40, 0.5,
                     fmt="{:.1f}",
                     hint="9 — диагональные срывы, 2.5 — широкие полосы",
                     key="shift")
        self._slider(b, "Высота блока, % высоты", self.v_block, 0.2, 60, 0.2,
                     fmt="{:.1f}", hint="Больше — полосы шире и реже",
                     key="block")
        self._slider(b, "Разброс, % ширины", self.v_jitter, 0, 30, 0.5,
                     fmt="{:.1f}", hint="Случайный сдвиг каждого блока — «рвань»")

        b = self._section(parent, "Волна и развёртка", subtitle="после кодека",
                          badge=("ПОСТ", POST), open=True).body
        self._slider(b, "Амплитуда волны, %", self.v_wave_amp, 0, 20, 0.5,
                     fmt="{:.1f}", hint="Строки плывут синусоидой",
                     key="wave_amp")
        self._slider(b, "Частота волны", self.v_wave_freq, 0.2, 20, 0.2,
                     fmt="{:.1f}", hint="Сколько волн по высоте", key="wave_freq")
        self._slider(b, "Сдвиг развёртки, строк", self.v_scan, -32, 32, 1,
                     hint="Вертикальный сбой синхронизации", key="scan")
        self._slider(b, "Высота полосы, % высоты", self.v_scan_block, 0.5, 30,
                     0.5, fmt="{:.1f}", key="scan_block")

        b = self._section(parent, "Плитка", subtitle="после кодека",
                          badge=("ПОСТ", POST), open=True).body
        self._slider(b, "Размер плитки, % ширины", self.v_mosaic, 0, 25, 0.5,
                     fmt="{:.1f}",
                     hint="0 — выкл. Каждая плитка берёт цвет со сдвигом",
                     key="mosaic")
        self._slider(b, "Разброс плиток, % ширины", self.v_mosaic_shift, 0, 30,
                     0.5, fmt="{:.1f}", key="mosaic_shift")

        b = self._section(parent, "Цвет", subtitle="после кодека",
                          badge=("ПОСТ", POST), open=True).body
        self._slider(b, "Сортировка пикселей, %", self.v_sort, 0, 100, 1,
                     hint="Полосы вытянутого цвета по строкам", key="sort")
        self._slider(b, "Порог сортировки, %", self.v_sort_thr, 0, 100, 1,
                     hint="Сортируются только пиксели ярче порога",
                     key="sort_thr")
        self._slider(b, "Хрома. аберрация, %", self.v_chroma, -12, 12, 0.5,
                     fmt="{:.1f}", hint="R и B разъезжаются в стороны")
        self._slider(b, "Призрак, %", self.v_ghost, 0, 100, 1,
                     hint="Светлые шлейфы вправо", key="ghost")
        self._slider(b, "Задержка призрака, %", self.v_ghost_delay, 0.5, 15,
                     0.5, fmt="{:.1f}", key="ghost_delay")
        self._slider(b, "Бит на канал", self.v_crush, 1, 8, 1,
                     hint="Меньше — грубее лестница уровней")
        self._slider(b, "Соляризация, %", self.v_solarize, 0, 100, 1,
                     hint="Инверсия ярких участков", key="solarize")
        self._slider(b, "Порог соляризации, %", self.v_solarize_at, 0, 100, 1,
                     key="solarize_at")
        self._slider(b, "Инверсия, %", self.v_invert, 0, 100, 1)

        b = self._section(parent, "Общее", open=True).body
        self._slider(b, "Смешать с исходником, %", self.v_blend, 0, 100, 1,
                     hint="50 — полупрозрачный глитч")
        self._slider(b, "Seed", self.v_seed, 0, 9999, 1,
                     hint="Фиксирует случайный разброс")

        # ---------- ВЫВОД ----------
        b = self._section(parent, "Финальный jpeg", subtitle="вывод",
                          open=True).body
        self._slider(b, "Качество", self.v_jq, 10, 100, 1)
        self._slider(b, "Перекодирований", self.v_jpasses, 1, 6, 1,
                     hint="Свои артефакты поверх mp3")
        self._combo(b, "Цвет", self.v_subsample, list(SUBSAMPLINGS.values()))
        tk.Checkbutton(b, text="прогрессивный JPEG", variable=self.v_progressive,
                       bg=PANEL, fg=TEXT, selectcolor=PANEL_HI,
                       activebackground=PANEL, activeforeground=TEXT,
                       font=(FONT, 9), bd=0, highlightthickness=0,
                       anchor="w").pack(fill="x", padx=16, pady=(10, 0))

        tk.Frame(parent, bg=PANEL, height=20).pack(fill="x")

    # -------------------------------------------------------------- воркер ---
    def _run_job(self, job: PreviewJob) -> None:
        try:
            out, warns, stats = engine.run_pipeline(job.rgb, job.params,
                                                    cancel=job.cancel)
        except engine.Cancelled:
            return
        except ffmpeg.FFmpegError as exc:
            self.after(0, self._on_error, str(exc))
            return
        except Exception as exc:  # noqa: BLE001
            self.after(0, self._on_error, f"{type(exc).__name__}: {exc}")
            return
        if job.cancel.is_set():
            return
        self.after(0, self._on_done, out, warns, stats)

    def _on_error(self, message: str) -> None:
        self._busy = False
        self._status(message[:200], ERROR)

    def _on_done(self, out: np.ndarray, warns: list[str], stats: dict) -> None:
        self._busy = False
        self._processed = out
        self.preview.set_images(Image.fromarray(out), self._preview_original)
        self.btn_save.configure(state="normal")
        self.lbl_info.configure(
            text=f"mp3 {fmt_bytes(stats.get('mp3_bytes', 0))}   ·   "
                 f"Δ {stats.get('mean_delta', 0):.0f}"
        )
        if warns:
            self._status("; ".join(dict.fromkeys(warns))[:180], WARN)
        else:
            self._status("готово")

    # ---------------------------------------------------------- параметры ---
    def _current_params(self) -> Params:
        mode = next(k for k, v in MODES.items() if v == self.v_mode.get())
        layout = next(k for k, v in LAYOUTS.items() if v == self.v_layout.get())
        sub = next(k for k, v in SUBSAMPLINGS.items()
                   if v == self.v_subsample.get())
        return Params(
            sample_rate=int(self.v_sr.get()),
            channels=1 if self.v_channels.get() == "моно" else 2,
            bitrate=int(self.v_bitrate.get()),
            vbr=bool(self.v_vbr.get()),
            vbr_quality=int(self.v_vbrq.get()),
            mode=mode,
            layout=layout,
            block_side=float(self.v_block_side.get()),
            posterize=int(self.v_posterize.get()),
            dither=float(self.v_dither.get()),
            noise=float(self.v_noise.get()),
            gain=float(self.v_gain.get()) / 100.0,
            split_spread=float(self.v_split.get()),
            stream_cut=float(self.v_cut.get()) / 100.0,
            corrupt=float(self.v_corrupt.get()),
            passes=int(self.v_passes.get()),
            fx_distortion=float(self.v_fx_dist.get()),
            fx_delay=float(self.v_fx_delay.get()),
            fx_delay_time=float(self.v_fx_delay_time.get()),
            fx_delay_feedback=float(self.v_fx_delay_fb.get()),
            fx_reverb=float(self.v_fx_reverb.get()),
            fx_reverb_size=float(self.v_fx_reverb_size.get()),
            fx_pitch=float(self.v_fx_pitch.get()),
            fx_comp=float(self.v_fx_comp.get()),
            fx_comp_threshold=float(self.v_fx_comp_thr.get()),
            fx_chorus=float(self.v_fx_chorus.get()),
            fx_chorus_rate=float(self.v_fx_chorus_rate.get()),
            fx_ring=float(self.v_fx_ring.get()),
            fx_ring_freq=float(self.v_fx_ring_freq.get()),
            eq_60=float(self.v_eq_60.get()),
            eq_170=float(self.v_eq_170.get()),
            eq_400=float(self.v_eq_400.get()),
            eq_1000=float(self.v_eq_1000.get()),
            eq_3000=float(self.v_eq_3000.get()),
            eq_8000=float(self.v_eq_8000.get()),
            shift=float(self.v_shift.get()),
            block=float(self.v_block.get()),
            jitter=float(self.v_jitter.get()),
            wave_amp=float(self.v_wave_amp.get()),
            wave_freq=float(self.v_wave_freq.get()),
            chroma=float(self.v_chroma.get()),
            ghost=float(self.v_ghost.get()),
            ghost_delay=float(self.v_ghost_delay.get()),
            scan=int(self.v_scan.get()),
            scan_block=float(self.v_scan_block.get()),
            mosaic=float(self.v_mosaic.get()),
            mosaic_shift=float(self.v_mosaic_shift.get()),
            sort_amount=float(self.v_sort.get()),
            sort_threshold=float(self.v_sort_thr.get()),
            crush_bits=int(self.v_crush.get()),
            solarize=float(self.v_solarize.get()),
            solarize_at=float(self.v_solarize_at.get()),
            invert=float(self.v_invert.get()),
            blend=float(self.v_blend.get()) / 100.0,
            seed=int(self.v_seed.get()),
            jpeg_quality=int(self.v_jq.get()),
            jpeg_subsampling=sub,
            jpeg_passes=int(self.v_jpasses.get()),
            jpeg_progressive=bool(self.v_progressive.get()),
        ).validated()

    def _apply_params(self, p: Params) -> None:
        self._suppress = True
        try:
            self.v_bitrate.set(p.bitrate)
            self.v_sr.set(str(p.sample_rate))
            self.v_channels.set("моно" if p.channels == 1 else "стерео")
            self.v_vbr.set(p.vbr)
            self.v_vbrq.set(p.vbr_quality)
            self.v_split.set(p.split_spread)
            self.v_mode.set(MODES[p.mode])
            self.v_layout.set(LAYOUTS[p.layout])
            self.v_block_side.set(p.block_side)
            self.v_posterize.set(p.posterize)
            self.v_dither.set(p.dither)
            self.v_noise.set(p.noise)
            self.v_gain.set(round(p.gain * 100))
            self.v_cut.set(round(p.stream_cut * 100))
            self.v_corrupt.set(p.corrupt)
            self.v_passes.set(p.passes)
            self.v_fx_dist.set(p.fx_distortion)
            self.v_fx_delay.set(p.fx_delay)
            self.v_fx_delay_time.set(p.fx_delay_time)
            self.v_fx_delay_fb.set(p.fx_delay_feedback)
            self.v_fx_reverb.set(p.fx_reverb)
            self.v_fx_reverb_size.set(p.fx_reverb_size)
            self.v_fx_pitch.set(p.fx_pitch)
            self.v_fx_comp.set(p.fx_comp)
            self.v_fx_comp_thr.set(p.fx_comp_threshold)
            self.v_fx_chorus.set(p.fx_chorus)
            self.v_fx_chorus_rate.set(p.fx_chorus_rate)
            self.v_fx_ring.set(p.fx_ring)
            self.v_fx_ring_freq.set(p.fx_ring_freq)
            self.v_eq_60.set(p.eq_60)
            self.v_eq_170.set(p.eq_170)
            self.v_eq_400.set(p.eq_400)
            self.v_eq_1000.set(p.eq_1000)
            self.v_eq_3000.set(p.eq_3000)
            self.v_eq_8000.set(p.eq_8000)
            self.v_shift.set(p.shift)
            self.v_block.set(p.block)
            self.v_jitter.set(p.jitter)
            self.v_wave_amp.set(p.wave_amp)
            self.v_wave_freq.set(p.wave_freq)
            self.v_chroma.set(p.chroma)
            self.v_ghost.set(p.ghost)
            self.v_ghost_delay.set(p.ghost_delay)
            self.v_scan.set(p.scan)
            self.v_scan_block.set(p.scan_block)
            self.v_mosaic.set(p.mosaic)
            self.v_mosaic_shift.set(p.mosaic_shift)
            self.v_sort.set(p.sort_amount)
            self.v_sort_thr.set(p.sort_threshold)
            self.v_crush.set(p.crush_bits)
            self.v_solarize.set(p.solarize)
            self.v_solarize_at.set(p.solarize_at)
            self.v_invert.set(p.invert)
            self.v_blend.set(round(p.blend * 100))
            self.v_jq.set(p.jpeg_quality)
            self.v_jpasses.set(p.jpeg_passes)
            self.v_subsample.set(SUBSAMPLINGS[p.jpeg_subsampling])
            self.v_progressive.set(p.jpeg_progressive)
        finally:
            self._suppress = False
        self._update_dependencies()

    def _apply_preset(self, name: str) -> None:
        merged = {**Params().to_dict(), **PRESETS[name]}
        self._apply_params(Params(**merged).validated())
        self._select_chip(name)
        self._update_dependencies()
        self._request_preview()

    # ------------------------------------------------ пользовательские пресеты ---
    def _select_chip(self, name: str | None) -> None:
        """Подсвечивает один встроенный пресет (или снимает подсветку со всех)."""
        for n, chip in self._chips.items():
            chip.set_selected(n == name)

    def _refresh_user_presets(self) -> None:
        """Перерисовывает список сохранённых пресетов в боковой панели."""
        for child in self._user_wrap.winfo_children():
            child.destroy()
        self._user_chips.clear()
        self._hint_user.pack_forget()

        items = presets.list_presets()
        if not items:
            self._hint_user.configure(
                text="Свои пресеты появятся здесь. Настройте ползунки и нажмите "
                     "«Сохранить пресет» — файл ляжет в папку presets рядом с "
                     "программой.")
            self._hint_user.pack(fill="x", padx=16, pady=(6, 0))
            return

        self._user_wrap.columnconfigure(0, weight=1, uniform="uchip")
        self._user_wrap.columnconfigure(1, weight=1, uniform="uchip")
        tk.Label(self._user_wrap, text="МОИ ПРЕСЕТЫ", bg=PANEL, fg=MUTED,
                 font=(FONT, 8, "bold"), anchor="w").grid(
                     row=0, column=0, columnspan=2, sticky="ew", pady=(12, 2))
        for i, (name, path) in enumerate(items):
            chip = Chip(self._user_wrap, name,
                        lambda p=path: self._apply_user_preset(p))
            chip.grid(row=1 + i // 2, column=i % 2, sticky="ew",
                      padx=(0, 3), pady=1)
            chip._btn.bind("<Button-3>",
                           lambda e, p=path: self._delete_user_preset(p))
            self._user_chips[path] = chip

    def _clear_user_chips(self) -> None:
        for chip in self._user_chips.values():
            chip.set_selected(False)

    def _save_preset(self) -> None:
        name = simpledialog.askstring(
            "Сохранить пресет",
            "Название пресета:\n\nФайл сохранится в папку «presets» рядом с "
            "программой.",
            initialvalue="Мой пресет", parent=self)
        if name is None:
            return
        name = name.strip()
        if not name:
            messagebox.showwarning("Пустое имя", "Введите название пресета.")
            return

        target = presets.preset_path(name)
        if target.exists() and not messagebox.askyesno(
                "Перезаписать?",
                f"Пресет «{name}» уже существует. Заменить его?", parent=self):
            return
        try:
            path = presets.save_preset(name, self._current_params())
        except OSError as exc:
            messagebox.showerror("Не удалось сохранить", str(exc))
            return
        self._refresh_user_presets()
        self._clear_chips()
        self._clear_user_chips()
        chip = self._user_chips.get(path)
        if chip is not None:
            chip.set_selected(True)
        self._status(f"пресет сохранён: {path.name}")

    def _load_preset(self) -> None:
        folder = presets.presets_dir()
        folder.mkdir(parents=True, exist_ok=True)
        path = filedialog.askopenfilename(
            title="Загрузить пресет", initialdir=str(folder),
            filetypes=[("Пресет mp3glitch", "*.json"), ("Все файлы", "*.*")])
        if not path:
            return
        try:
            params = presets.load_preset(path)
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Не удалось загрузить пресет",
                                 f"{Path(path).name}: {exc}")
            return
        self._apply_params(params)
        self._clear_chips()
        self._clear_user_chips()
        self._update_dependencies()
        self._request_preview()
        self._status(f"пресет загружен: {Path(path).name}")

    def _apply_user_preset(self, path: Path) -> None:
        try:
            params = presets.load_preset(path)
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Не удалось применить пресет",
                                 f"{path.name}: {exc}")
            return
        self._apply_params(params)
        self._clear_chips()
        self._clear_user_chips()
        chip = self._user_chips.get(path)
        if chip is not None:
            chip.set_selected(True)
        self._update_dependencies()
        self._request_preview()

    def _delete_user_preset(self, path: Path) -> None:
        if not messagebox.askyesno(
                "Удалить пресет", f"Удалить «{path.stem}»?\n\n{path}",
                parent=self):
            return
        try:
            path.unlink(missing_ok=True)
        except OSError as exc:
            messagebox.showerror("Не удалось удалить", str(exc))
            return
        self._refresh_user_presets()
        self._status(f"пресет удалён: {path.name}")

    def _update_dependencies(self) -> None:
        """Приглушает подползунки, чей основной эффект сейчас выключен."""
        refs = self._slider_refs
        # для знаковых параметров (shift, scan) важен модуль, а не знак
        pairs = (
            ("dither", lambda: self.v_posterize.get() >= 2),
            ("block", lambda: abs(self.v_shift.get()) > 0.001),
            ("wave_freq", lambda: self.v_wave_amp.get() > 0.001),
            ("scan_block", lambda: abs(self.v_scan.get()) > 0.001),
            ("ghost_delay", lambda: self.v_ghost.get() > 0.001),
            ("mosaic_shift", lambda: self.v_mosaic.get() > 0.001),
            ("sort_thr", lambda: self.v_sort.get() > 0.001),
            ("solarize_at", lambda: self.v_solarize.get() > 0.001),
            ("vbrq", lambda: bool(self.v_vbr.get())),
            ("fx_delay_time", lambda: self.v_fx_delay.get() > 0.001),
            ("fx_delay_fb", lambda: self.v_fx_delay.get() > 0.001),
            ("fx_reverb_size", lambda: self.v_fx_reverb.get() > 0.001),
            ("fx_comp_thr", lambda: self.v_fx_comp.get() > 0.001),
            ("fx_chorus_rate", lambda: self.v_fx_chorus.get() > 0.001),
            ("fx_ring_freq", lambda: self.v_fx_ring.get() > 0.001),
        )
        for key, is_active in pairs:
            slider = refs.get(key)
            if slider is None:
                continue
            slider.set_enabled(bool(is_active()))

    def _on_param(self) -> None:
        if self._suppress:
            return
        self._update_dependencies()
        self._clear_chips()
        self._clear_user_chips()
        self._schedule()

    def _on_option(self) -> None:
        if self._suppress:
            return
        sr = int(self.v_sr.get())
        self._suppress = True
        try:
            self.v_bitrate.set(nearest_bitrate(sr, int(self.v_bitrate.get())))
        finally:
            self._suppress = False
        self._clear_chips()
        self._clear_user_chips()
        self._schedule()

    def _on_toggle(self) -> None:
        """Чекбоксы (VBR, прогрессивный JPEG) тоже пересчитывают превью."""
        if self._suppress:
            return
        self._update_dependencies()
        self._clear_chips()
        self._clear_user_chips()
        self._schedule()

    def _clear_chips(self) -> None:
        for chip in self._chips.values():
            chip.set_selected(False)

    def _schedule(self) -> None:
        if self._preview is None:
            return
        if self._debounce_id is not None:
            self.after_cancel(self._debounce_id)
        self._debounce_id = self.after(DEBOUNCE_MS, self._request_preview)

    def _request_preview(self) -> None:
        self._debounce_id = None
        if self._preview is None:
            return
        job = PreviewJob(self._preview, self._current_params())
        self._busy = True
        self._status("обработка…")
        self.worker.submit(job)

    # ------------------------------------------------------------- действия ---
    def _open(self) -> None:
        path = filedialog.askopenfilename(
            title="Открыть изображение",
            filetypes=[("Изображения",
                        "*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff"),
                       ("Все файлы", "*.*")],
        )
        if not path:
            return
        try:
            full = engine.load_image(path)
            preview = engine.load_image(path, max_side=PREVIEW_SIDE)
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Не удалось открыть", str(exc))
            return
        self._path = Path(path)
        self._full = full
        self._preview = preview
        self._preview_original = Image.fromarray(preview).copy()
        self._processed = None
        h, w = full.shape[:2]
        self.title(f"MP3 Glitch — {self._path.name} ({w}×{h})")
        self.btn_save.configure(state="disabled")
        self.preview.set_images(None, self._preview_original)
        self._compare_on = False
        self.btn_compare.configure(text="Оригинал")
        self._request_preview()

    def _save(self) -> None:
        if self._full is None:
            return
        stem = self._path.stem if self._path else "image"
        path = filedialog.asksaveasfilename(
            title="Сохранить", defaultextension=".jpg",
            initialfile=f"{stem}_mp3glitch.jpg",
            filetypes=[("JPEG", "*.jpg *.jpeg"), ("PNG", "*.png")],
        )
        if not path:
            return
        params = self._current_params()
        self._status("экспорт в полном размере…")
        self.update_idletasks()
        try:
            out, warns, _stats = engine.run_pipeline(self._full, params)
            target = Path(path)
            if target.suffix.lower() == ".png":
                Image.fromarray(out).save(target, optimize=True)
            else:
                target.write_bytes(engine.encode_jpeg(out, params))
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Ошибка экспорта", str(exc))
            self._status("экспорт не удался", ERROR)
            return
        h, w = out.shape[:2]
        note = f" (предупреждений: {len(warns)})" if warns else ""
        self._status(f"сохранено {target.name} · {w}×{h} · "
                     f"{fmt_bytes(target.stat().st_size)}{note}")

    def _toggle_compare(self) -> None:
        self._compare_on = not self._compare_on
        self.preview.show_original(self._compare_on)
        self.btn_compare.configure(
            text="Результат" if self._compare_on else "Оригинал")

    def _status(self, text: str, color: str | None = None) -> None:
        self.lbl_status.configure(text=text)
        if color:
            self.lbl_status.configure(foreground=color)
        else:
            self.lbl_status.configure(foreground=MUTED)

    def _on_close(self) -> None:
        try:
            self.worker.stop()
            ffmpeg.kill_all()
        finally:
            self.destroy()


def main() -> int:
    App().mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
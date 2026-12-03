"""
Icons, from two free sets (see weatherlab/assets/icons/LICENSES.md):

* Weather: Meteocons by Bas Milius (MIT) - animated SVGs, pre-rendered by tools/build_icons.py into a 6 s sprite sheet
  per kind (sun, partly, cloud, rain, storm, wind). `AnimatedIcon` plays the sheet and plays it faster while the mouse
  is over the card it lives on.
* Interface: Lucide (ISC) line icons for buttons and KPI cards, via `ui_icon(name, tint)`.

Pillow images are only created once the Tk root exists and are cached, so a 7-day strip shares one set of frames.
"""
from __future__ import annotations

import json
import random
import tkinter as tk
from pathlib import Path

from PIL import Image, ImageTk

from .theme import mood_from_weather

ASSETS = Path(__file__).resolve().parents[1] / "assets" / "icons"
KIND_FOR_MOOD = {"sunny": "sun", "partly": "partly", "cloudy": "cloud", "rain": "rain", "storm": "storm", "windy": "wind",
                 "fog": "fog", "heat": "heat", "gale": "gale", "flood": "flood", "typhoon": "typhoon", "tornado": "tornado"}
STILL = {"sun": 0, "partly": 0, "cloud": 0, "rain": 20, "storm": 20, "wind": 10, "fog": 0, "heat": 0, "gale": 10,
         "flood": 20, "typhoon": 0, "tornado": 0}                  # frame shown when animations are off
_META = json.loads((ASSETS / "meta.json").read_text())
FPS, N, SRC, COLS = _META["fps"], _META["frames"], _META["size"], _META["cols"]

_sheets: dict = {}
_frames: dict = {}
_ctk: dict = {}


def icon_for(precip: float, humidity: float, wind: float = 0.0, tmax=None) -> str:
    return KIND_FOR_MOOD[mood_from_weather(precip, humidity, wind, tmax)]


def frames(kind: str, size: int) -> list:
    """The animation frames of `kind` as PhotoImages scaled to `size` px (cached)."""
    key = (kind, size)
    if key not in _frames:
        if kind not in _sheets:
            _sheets[kind] = Image.open(ASSETS / "weather" / f"{kind}.png").convert("RGBA")
        sheet, out = _sheets[kind], []
        for i in range(N):
            x, y = (i % COLS) * SRC, (i // COLS) * SRC
            f = sheet.crop((x, y, x + SRC, y + SRC)).resize((size, size), Image.LANCZOS)
            out.append(ImageTk.PhotoImage(f))
        _frames[key] = out
    return _frames[key]


def ui_icon(name: str, tint: str = "ink", size: int = 18):
    """A Lucide line icon as a CTkImage (tint: 'ink', 'white' or 'danger')."""
    import customtkinter as ctk
    key = (name, tint, size)
    if key not in _ctk:
        im = Image.open(ASSETS / "ui" / f"{name}_{tint}.png").convert("RGBA")
        _ctk[key] = ctk.CTkImage(light_image=im, dark_image=im, size=(size, size))
    return _ctk[key]


class AnimatedIcon(tk.Canvas):
    """A weather icon that plays its animation loop; `hover(True)` makes it play ~2.6x faster."""

    def __init__(self, master, ticker, kind="sun", size=52, bg="#f3f7ee"):
        super().__init__(master, width=size, height=size, bg=bg, highlightthickness=0, bd=0)
        self.ticker, self.size, self.kind = ticker, size, kind
        self.t = random.random() * 6.0                   # out of phase, so a row of icons doesn't move in lockstep
        self.boost = 1.0
        self._acc = 0.0
        self._last = -1
        self._img = self.create_image(size / 2, size / 2)
        self.bind("<Destroy>", lambda _e: ticker.remove(self.step))
        ticker.add(self.step)
        self.show(STILL[kind] if not ticker.enabled else 0)

    def set_kind(self, kind: str):
        if kind != self.kind:
            self.kind, self._last = kind, -1
            self.show(int(self.t * FPS) % N if self.ticker.enabled else STILL[kind])

    def hover(self, on: bool):
        self.boost = 2.6 if on else 1.0

    def show(self, i: int):
        if i != self._last:
            self._last = i
            self.itemconfigure(self._img, image=frames(self.kind, self.size)[i])

    def step(self, dt, _now):
        try:
            if not self.winfo_ismapped():
                return
        except tk.TclError:
            return
        if not self.ticker.enabled:
            self.show(STILL[self.kind])
            return
        self.t += dt * self.boost
        self.show(int(self.t * FPS) % N)

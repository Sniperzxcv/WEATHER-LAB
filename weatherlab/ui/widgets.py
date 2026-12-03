"""Fonts, Matplotlib styling and the widgets shared by every tab: Hover tooltips, Card / ChartCard, the
Dialog base class, confirm() and the hover-highlight helper. Colour tokens live in theme.py.
"""
from __future__ import annotations

import math
import tkinter as tk
from tkinter import font as tkfont

import customtkinter as ctk
import matplotlib

matplotlib.use("TkAgg")
import matplotlib.dates as mdates  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from .theme import MC, T  # noqa: E402  (re-exported: every module imports its tokens from here)

__all__ = ["MC", "T"]  # explicit re-export of the tokens

FAM = "TkDefaultFont"


_FONTS: dict = {}


def font(size=12, bold=False):
    """Shared CTkFont instances. Creating a fresh Font per widget leaves garbage whose __del__ makes
    Tcl calls - and if the garbage collector runs on the training thread that stalls it badly."""
    key = (FAM, size, bold)
    if key not in _FONTS:
        _FONTS[key] = ctk.CTkFont(family=FAM, size=size, weight="bold" if bold else "normal")
    return _FONTS[key]


def pick_family() -> str:
    fams = set(tkfont.families())
    for f in ("Inter", "SF Pro Display", "Segoe UI", "Helvetica Neue", "Noto Sans", "Open Sans", "DejaVu Sans"):
        if f in fams:
            return f
    return "TkDefaultFont"


def configure_matplotlib():
    matplotlib.rcParams.update({
        "font.family": [FAM, "DejaVu Sans"], "font.size": 9,
        "figure.facecolor": T["surface"], "axes.facecolor": T["surface"],
        "text.color": T["text"], "axes.labelcolor": T["muted"],
        "legend.frameon": False, "legend.fontsize": 8.5, "legend.labelcolor": T["text"],
        "axes.titlecolor": T["text"], "figure.autolayout": False,
    })


def style_ax(ax, grid=True):
    ax.set_facecolor(T["surface"])
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(T["border"])
    ax.tick_params(colors=T["muted"], labelsize=8.5, length=0)
    if grid:
        ax.grid(axis="y", color=T["grid"], lw=0.8)
    ax.set_axisbelow(True)


def date_axis(ax):
    loc = mdates.AutoDateLocator(minticks=3, maxticks=7)
    ax.xaxis.set_major_locator(loc)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))


def f1(v, unit=""):
    return "–" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.1f}{unit}"


def init_theme():
    """Call once after the Tk root exists: pick the font family and style Matplotlib."""
    global FAM
    FAM = pick_family()
    configure_matplotlib()


def family() -> str:
    return FAM


# --------------------------------------------------------------------------- #
# Reusable widgets
# --------------------------------------------------------------------------- #
class Hover:
    """Crosshair + tooltip following the mouse over a date axis."""

    def __init__(self, card, ax, dates, rows):
        self.ax, self.dates, self.rows = ax, pd.DatetimeIndex(dates), rows
        self.xn = mdates.date2num(self.dates.to_pydatetime())
        self.line = ax.axvline(self.xn[0], color=T["faint"], lw=1, visible=False, zorder=1)
        self.ann = ax.annotate(
            "", xy=(self.xn[0], 0.97), xycoords=("data", "axes fraction"), xytext=(10, 0),
            textcoords="offset points", va="top", ha="left", fontsize=8.5, color=T["text"], zorder=20,
            bbox=dict(boxstyle="round,pad=0.5", fc=T["panel"], ec=T["border"]), visible=False)
        self.canvas = card.canvas
        card._cids += [self.canvas.mpl_connect("motion_notify_event", self.move),
                       self.canvas.mpl_connect("axes_leave_event", self.hide)]

    def hide(self, _e=None):
        if self.ann.get_visible():
            self.ann.set_visible(False)
            self.line.set_visible(False)
            self.canvas.draw_idle()

    def move(self, e):
        if e.inaxes is not self.ax or e.xdata is None:
            return self.hide()
        i = int(np.argmin(np.abs(self.xn - e.xdata)))
        lines = [self.dates[i].strftime("%a %d %b %Y")]
        for label, getter in self.rows:
            t = getter(i)
            if t:
                lines.append(f"{label}: {t}")
        x0, x1 = self.ax.get_xlim()
        right = (self.xn[i] - x0) / (x1 - x0) > 0.55
        self.ann.set_text("\n".join(lines))
        self.ann.xy = (self.xn[i], 0.97)
        self.ann.set_position((-10 if right else 10, 0))
        self.ann.set_ha("right" if right else "left")
        self.line.set_xdata([self.xn[i], self.xn[i]])
        self.ann.set_visible(True)
        self.line.set_visible(True)
        self.canvas.draw_idle()


class Card(ctk.CTkFrame):
    def __init__(self, master, **kw):
        kw.setdefault("fg_color", T["surface"])
        kw.setdefault("corner_radius", 14)
        kw.setdefault("border_width", 1)
        kw.setdefault("border_color", T["border"])
        super().__init__(master, **kw)


class ChartCard(Card):
    def __init__(self, master, title, subtitle="", height=270):
        super().__init__(master)
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(2, weight=1)
        self.title = ctk.CTkLabel(self, text=title, font=font(14, True), text_color=T["text"], anchor="w")
        self.title.grid(row=0, column=0, sticky="ew", padx=18, pady=(14, 0))
        self.sub = ctk.CTkLabel(self, text=subtitle, font=font(11), text_color=T["muted"], anchor="w",
                                justify="left", wraplength=520)
        self.sub.grid(row=1, column=0, sticky="ew", padx=18, pady=(0, 2))
        self.fig = Figure(figsize=(6, height / 100), dpi=100, facecolor=T["surface"], layout="constrained")
        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        w = self.canvas.get_tk_widget()
        w.configure(bg=T["surface"], highlightthickness=0, height=height, width=10)
        w.grid(row=2, column=0, sticky="nsew", padx=8, pady=(0, 8))
        self._cids = []

    def set_text(self, title=None, sub=None):
        if title is not None:
            self.title.configure(text=title)
        if sub is not None:
            self.sub.configure(text=sub)

    def draw(self, fn):
        for c in self._cids:
            self.canvas.mpl_disconnect(c)
        self._cids = []
        self.fig.clear()
        fn(self.fig, self)
        self.canvas.draw_idle()


class Dialog(ctk.CTkToplevel):
    def __init__(self, app, title, width, height):
        super().__init__(app, fg_color=T["panel"])
        self.app = app
        self.title(title)
        self.transient(app)
        self.resizable(False, False)
        app.update_idletasks()
        x = app.winfo_rootx() + (app.winfo_width() - width) // 2
        y = app.winfo_rooty() + max(40, (app.winfo_height() - height) // 3)
        self.geometry(f"{width}x{height}+{x}+{y}")
        self.after(150, self._grab)

    def _grab(self):
        try:
            self.grab_set()
            self.focus_force()
        except tk.TclError:
            pass

    def make_field(self, parent, label, row, col=0, default="", width=None, colspan=1):
        ctk.CTkLabel(parent, text=label, font=font(11), text_color=T["muted"], anchor="w").grid(
            row=row * 2, column=col, columnspan=colspan, sticky="w", padx=(0, 10), pady=(8, 2))
        e = ctk.CTkEntry(parent, height=34, corner_radius=8, fg_color=T["surface"], border_color=T["border"],
                         text_color=T["text"], font=font(12), width=width or 10)
        e.grid(row=row * 2 + 1, column=col, columnspan=colspan, sticky="ew", padx=(0, 10))
        if default not in (None, ""):
            e.insert(0, str(default))
        return e

    def footer(self, parent, ok_text, on_ok, row):
        self.err = ctk.CTkLabel(parent, text="", font=font(11), text_color=T["danger"], anchor="w",
                                wraplength=400, justify="left")
        self.err.grid(row=row, column=0, columnspan=4, sticky="ew", pady=(10, 0))
        bar = ctk.CTkFrame(parent, fg_color="transparent")
        bar.grid(row=row + 1, column=0, columnspan=4, sticky="e", pady=(10, 0))
        ctk.CTkButton(bar, text="Cancel", width=90, height=34, fg_color=T["surface"], hover_color=T["surface2"],
                      border_width=1, border_color=T["border"], text_color=T["text"],
                      command=self.destroy).pack(side="left", padx=(0, 8))
        ctk.CTkButton(bar, text=ok_text, width=110, height=34, fg_color=T["accent"], hover_color=T["accent_dim"],
                      text_color="#ffffff", font=font(12, True), command=on_ok).pack(side="left")

    def fail(self, msg):
        self.err.configure(text=f"⚠  {msg}")


def confirm(app, title, message, ok_text="Delete") -> bool:
    d = Dialog(app, title, 420, 190)
    res = {"ok": False}
    body = ctk.CTkFrame(d, fg_color="transparent")
    body.pack(fill="both", expand=True, padx=24, pady=22)
    ctk.CTkLabel(body, text=title, font=font(15, True), text_color=T["text"], anchor="w").pack(fill="x")
    ctk.CTkLabel(body, text=message, font=font(12), text_color=T["muted"], anchor="w", justify="left",
                 wraplength=370).pack(fill="x", pady=(6, 0))
    bar = ctk.CTkFrame(body, fg_color="transparent")
    bar.pack(side="bottom", anchor="e")

    def go():
        res["ok"] = True
        d.destroy()

    ctk.CTkButton(bar, text="Cancel", width=90, height=34, fg_color=T["surface"], hover_color=T["surface2"],
                  border_width=1, border_color=T["border"], text_color=T["text"],
                  command=d.destroy).pack(side="left", padx=(0, 8))
    ctk.CTkButton(bar, text=ok_text, width=100, height=34, fg_color=T["danger"], hover_color="#8f1d17",
                  text_color="#ffffff", font=font(12, True), command=go).pack(side="left")
    app.wait_window(d)
    return res["ok"]


def hover_card(frame, on_color, off_color, on_change=None):
    """Highlight `frame` while the mouse is anywhere over it or its children (no flicker between them).

    `on_color` may be a callable so it can follow the current mood."""
    def inside():
        x, y = frame.winfo_pointerxy()
        w = frame.winfo_containing(x, y)
        while w is not None:
            if w is frame:
                return True
            w = getattr(w, "master", None)
        return False

    def enter(_e=None):
        frame.configure(fg_color=on_color() if callable(on_color) else on_color)
        if on_change:
            on_change(True)

    def leave(_e=None):
        if not inside():
            frame.configure(fg_color=off_color() if callable(off_color) else off_color)
            if on_change:
                on_change(False)

    stack = [frame]
    while stack:
        w = stack.pop()
        w.bind("<Enter>", enter, add="+")
        w.bind("<Leave>", leave, add="+")
        stack.extend(w.winfo_children())

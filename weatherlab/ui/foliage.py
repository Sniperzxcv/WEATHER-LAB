"""
Leaves: shared leaf geometry, a few drawing helpers and the swaying sidebar branch.

A leaf is a polygon (smoothed by Tk) plus a thin midrib line. The same outline is used by the
falling particles in the weather scene, the brand mark and the branch, so every leaf in the app
is the same species.
"""
from __future__ import annotations

import math
import tkinter as tk

from .motion import clamp, mix

SLENDER = 0.62          # leaf width relative to its length


def _unit_outline(n: int = 8) -> list[tuple[float, float]]:
    """Leaf outline with its base at (0, +0.5) and tip at (0, -0.5): broadest a little below the middle."""
    right = []
    for i in range(n + 1):
        t = i / n
        right.append((0.5 * math.sin(math.pi * t ** 0.85), 0.5 - t))
    left = [(-x, y) for x, y in reversed(right[1:-1])]
    return right + left


UNIT = _unit_outline()
VEIN = [(0.0, 0.46), (0.0, -0.28)]


def leaf_coords(cx: float, cy: float, size: float, rot: float, width_scale: float = 1.0):
    """Flat [x0, y0, x1, y1, ...] for the leaf outline and midrib. rot = 0 points the tip straight up."""
    c, s = math.cos(rot), math.sin(rot)
    k = size * SLENDER * width_scale

    def tf(pts):
        out = []
        for ux, uy in pts:
            lx, ly = ux * k, uy * size
            out += [cx + lx * c - ly * s, cy + lx * s + ly * c]
        return out

    return tf(UNIT), tf(VEIN)


def draw_leaf(canvas: tk.Canvas, cx, cy, size, rot, fill, vein=None, tags=()):
    """Create a leaf on `canvas`; returns (polygon_id, vein_id)."""
    poly, vein_pts = leaf_coords(cx, cy, size, rot)
    p = canvas.create_polygon(poly, fill=fill, outline="", smooth=True, tags=tags)
    v = canvas.create_line(vein_pts, fill=vein or mix(fill, "#000000", 0.22), width=1, capstyle="round", tags=tags)
    return p, v


def move_leaf(canvas: tk.Canvas, ids, cx, cy, size, rot, width_scale=1.0):
    poly, vein = leaf_coords(cx, cy, size, rot, width_scale)
    canvas.coords(ids[0], *poly)
    canvas.coords(ids[1], *vein)


def draw_brand_mark(canvas: tk.Canvas, cx, cy, size, fill, vein, bg=None):
    """Two overlapping leaves - the app's logo mark."""
    draw_leaf(canvas, cx - size * 0.16, cy + size * 0.04, size, -0.55, mix(fill, "#ffffff", 0.18), vein)
    draw_leaf(canvas, cx + size * 0.14, cy, size * 1.05, 0.5, fill, vein)


class Branch(tk.Canvas):
    """A leafy sprig that sways in the (mood-dependent) wind and flutters when the mouse brushes it."""

    def __init__(self, master, theme, ticker, width=264, height=118, bg="#ffffff", n_leaves=9):
        super().__init__(master, width=width, height=height, bg=bg, highlightthickness=0, bd=0)
        self.theme, self.ticker, self.W, self.H = theme, ticker, width, height
        self.leaves = []
        self._colors_dirty = True
        self._phase = 0.0
        self._skip = 1                                      # so the very first step() call draws
        self._first = True
        # stem: a quadratic bezier from the bottom-left corner sweeping up and to the right
        p0, p1, p2 = (-6, height + 4), (width * 0.45, height * 0.95), (width + 4, height * 0.22)
        self.stem_pts = []
        for i in range(25):
            t = i / 24
            self.stem_pts.append(((1 - t) ** 2 * p0[0] + 2 * (1 - t) * t * p1[0] + t * t * p2[0],
                                  (1 - t) ** 2 * p0[1] + 2 * (1 - t) * t * p1[1] + t * t * p2[1]))
        self.stem = self.create_line(self.stem_pts, width=3, smooth=True, capstyle="round")
        for i in range(n_leaves):
            u = 0.08 + 0.9 * i / (n_leaves - 1)
            idx = min(int(u * 24), 23)
            (x0, y0), (x1, y1) = self.stem_pts[idx], self.stem_pts[idx + 1]
            tangent = math.atan2(x1 - x0, -(y1 - y0))             # 0 = straight up, clockwise positive
            side = 1 if i % 2 == 0 else -1
            size = 34 - 11 * u
            leaf = dict(x=x0, y=y0, base=tangent + side * 1.0, size=size, a=0.0, av=0.0, ci=i % 4, ph=i * 0.9)
            leaf["ids"] = draw_leaf(self, 0, 0, size, 0, "#5fae45")
            self.leaves.append(leaf)
        self.bind("<Motion>", self._brush)
        self.bind("<Destroy>", lambda _e: ticker.remove(self.step))
        theme.add_listener(self._on_theme)
        ticker.add(self.step)
        self.step(0.0, 0.0)

    def _on_theme(self, _pal, _final):
        self._colors_dirty = True

    def _brush(self, e):
        for lf in self.leaves:
            d = math.hypot(e.x - lf["x"], e.y - lf["y"])
            if d < 46:
                lf["av"] += (1 - d / 46) * (0.9 if e.x >= lf["x"] else -0.9)

    def step(self, dt, now):
        animate = self.ticker.enabled
        self._skip += 1
        if animate and self._skip % 2:                      # ~15 fps is plenty for a gentle sway
            return
        if not animate and not (self._colors_dirty or self._first):
            return                                          # reduced motion: draw one still pose
        self._first = False
        pal = self.theme.cur
        wind = pal["wind"]
        self._phase += dt * (1.0 + 2.2 * wind) if animate else 0.0
        if self._colors_dirty:
            self._colors_dirty = False
            self.configure(bg=pal["sidebar"])
            self.itemconfigure(self.stem, fill=mix(pal["leaf2"], "#000000", 0.35))
            for lf in self.leaves:
                fill = pal[f"leaf{lf['ci']}"]
                self.itemconfigure(lf["ids"][0], fill=fill)
                self.itemconfigure(lf["ids"][1], fill=mix(fill, "#000000", 0.25))
        h = max(dt * 2, 1e-3)
        for lf in self.leaves:
            lf["av"] += (-18 * lf["a"] - 3.2 * lf["av"]) * h              # spring back to rest
            lf["a"] = clamp(lf["a"] + lf["av"] * h, -0.9, 0.9)
            sway = math.sin(self._phase * 1.6 + lf["ph"]) * (0.05 + 0.12 * wind)
            ang = lf["base"] + sway + lf["a"]
            half = lf["size"] * 0.5                       # the leaf grows out of the stem, not through it
            move_leaf(self, lf["ids"], lf["x"] + math.sin(ang) * half, lf["y"] - math.cos(ang) * half,
                      lf["size"], ang)

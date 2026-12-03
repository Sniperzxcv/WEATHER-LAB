"""
Animation toolkit: colour maths, easing, one shared frame loop (Ticker) and small tween helpers.

Everything animated in the app (the weather scene, the swaying branch, the day icons, count-up
numbers, palette transitions, toasts) hangs off a single Ticker, so there is exactly one `after`
loop, it never runs faster than ~30 fps, and "Animations: off" is a single switch.
"""
from __future__ import annotations

import math
import time
import traceback


# --------------------------------------------------------------------------- #
# Colour + number helpers
# --------------------------------------------------------------------------- #
def hex_to_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def rgb_to_hex(rgb) -> str:
    return "#%02x%02x%02x" % tuple(max(0, min(255, int(round(c)))) for c in rgb)


def mix(a: str, b: str, t: float) -> str:
    """Linear blend of two hex colours (t=0 -> a, t=1 -> b)."""
    t = max(0.0, min(1.0, t))
    ra, rb = hex_to_rgb(a), hex_to_rgb(b)
    return rgb_to_hex(x + (y - x) * t for x, y in zip(ra, rb))


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return lo if v < lo else hi if v > hi else v


def ease_in_out(t: float) -> float:
    t = clamp(t)
    return t * t * (3 - 2 * t)


def ease_out(t: float) -> float:
    t = clamp(t)
    return 1 - (1 - t) ** 3


def luminance(h: str) -> float:
    def ch(c):
        c /= 255
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b = (ch(c) for c in hex_to_rgb(h))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(a: str, b: str) -> float:
    """WCAG contrast ratio between two hex colours."""
    la, lb = sorted((luminance(a), luminance(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


# --------------------------------------------------------------------------- #
# Ticker: the single animation loop
# --------------------------------------------------------------------------- #
class Ticker:
    """Calls every registered `fn(dt, now)` about `fps` times a second on the Tk main loop.

    `enabled = False` is the reduced-motion switch: scenes draw one still frame and tweens jump
    straight to their end state."""

    def __init__(self, root, fps: int = 30):
        self.root, self.interval = root, 1.0 / fps
        self.fns: list = []
        self.enabled = True
        self._last = time.perf_counter()
        self._job = None
        self.frame = 0

    def add(self, fn):
        if fn not in self.fns:
            self.fns.append(fn)
        return fn

    def remove(self, fn):
        if fn in self.fns:
            self.fns.remove(fn)

    def start(self):
        if self._job is None:
            self._last = time.perf_counter()
            self._job = self.root.after(15, self._tick)

    def stop(self):
        if self._job is not None:
            try:
                self.root.after_cancel(self._job)
            except Exception:  # noqa: BLE001
                pass
            self._job = None

    def _tick(self):
        t0 = time.perf_counter()
        dt = min(t0 - self._last, 0.1)          # clamp so a stall doesn't teleport everything
        self._last = t0
        self.frame += 1
        for fn in list(self.fns):
            try:
                fn(dt, t0)
            except Exception:  # noqa: BLE001 - one broken animation must not stop the others
                traceback.print_exc()
                self.remove(fn)
        spent = time.perf_counter() - t0
        try:
            self._job = self.root.after(max(1, int((self.interval - spent) * 1000)), self._tick)
        except Exception:  # noqa: BLE001 - window destroyed
            self._job = None


class Tween:
    """Runs `update(e)` with e eased from 0 to 1 over `duration` seconds, then `done()`."""

    def __init__(self, ticker: Ticker, duration: float, update, done=None, ease=ease_in_out, delay=0.0):
        self.ticker, self.duration, self.update_fn, self.done_fn = ticker, duration, update, done
        self.ease, self.t, self.delay, self.finished = ease, -delay, False, False
        if not ticker.enabled or duration <= 0:
            self.finish()
        else:
            ticker.add(self._step)

    def _step(self, dt, _now):
        self.t += dt
        if self.t < 0:
            return
        if self.t >= self.duration:
            self.finish()
        else:
            self.update_fn(self.ease(self.t / self.duration))

    def finish(self):
        """Jump to the end state (also used when cancelling, so nothing is left half-applied)."""
        if self.finished:
            return
        self.finished = True
        self.ticker.remove(self._step)
        self.update_fn(1.0)
        if self.done_fn:
            self.done_fn()

    def cancel(self):
        self.finished = True
        self.ticker.remove(self._step)


def count_to(ticker: Ticker, label, target: float, fmt, duration: float = 0.8):
    """Animate a CTkLabel's number from its previous value to `target` (counts up from 0 first time)."""
    start = getattr(label, "_wl_value", 0.0)
    old = getattr(label, "_wl_tween", None)
    if old is not None:
        old.cancel()
    label._wl_value = target
    if abs(target - start) < 1e-9:
        label.configure(text=fmt(target))
        return
    label._wl_tween = Tween(ticker, duration, lambda e: label.configure(text=fmt(lerp(start, target, e))),
                            ease=ease_out)


def wave(t: float, period: float, phase: float = 0.0) -> float:
    return math.sin(2 * math.pi * (t / period) + phase)

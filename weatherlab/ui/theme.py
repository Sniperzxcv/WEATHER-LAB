"""
The light, leafy design system - and the weather moods that re-tint it.

* STATIC tokens never change (white cards, dark-green ink, status colours).
* Each MOOD (sunny, partly, cloudy, rain, storm, windy) defines the *dynamic* tokens - page and sidebar
  tint, accent colour - plus the scene settings (sky, sun, cloud cover, rain, wind, leaf colours).
* `Theme.apply(mood)` crossfades from one mood to the next. Widgets are re-coloured live: the first
  time a mood changes the Theme finds every widget currently showing a dynamic colour and remembers
  which token it was, so each animation frame only touches those few widgets.

`T` is the one shared token dict; modules read `T["accent"]` when they build widgets, and it always
holds the *target* mood, so anything built mid-transition already has its final colour.
"""
from __future__ import annotations

import time

import customtkinter as ctk

from ..constants import RAIN_LIKELY
from .motion import Tween, lerp, mix

# --------------------------------------------------------------------------- #
# Tokens
# --------------------------------------------------------------------------- #
STATIC = dict(
    surface="#ffffff", surface2="#f3f7ee", panel="#fbfdf8", border="#dbe5d3", grid="#e8eee4",
    text="#1b2a20", muted="#415248", faint="#4e5f55", obs="#4a5750",
    danger="#b3261e", danger_soft="#fde7e5", warn="#7a5300", warn_soft="#fff0cf",
    ok="#17623c", ok_soft="#dcf2e4",
)
DYN = ("bg", "sidebar", "accent", "accent_dim", "accent_soft")

MC = {  # model colours follow the entity, never its rank (validated for a white surface)
    "Ridge": "#257de0", "Random Forest": "#f47230", "Gradient Boosting": "#00b894", "LightGBM": "#c2185b",
    "Ensemble": "#008a17", "Persistence": "#666666",
}

MOOD_ORDER = ["sunny", "partly", "cloudy", "fog", "heat", "windy", "gale", "rain", "storm", "flood", "typhoon", "tornado"]
MOOD_LABELS = {"sunny": "Sunny", "partly": "Partly", "cloudy": "Cloudy", "fog": "Fog", "heat": "Heat", "windy": "Windy",
               "gale": "Gale", "rain": "Rain", "storm": "Storm", "flood": "Flood", "typhoon": "Typhoon", "tornado": "Tornado"}
MOOD_GROUPS = (("sunny", "partly", "cloudy", "fog", "heat"),                       # the two rows of mood chips
               ("windy", "gale", "rain", "storm", "flood", "typhoon", "tornado"))
MOOD_TEXT = {
    "sunny": "Clear and sunny", "partly": "Partly cloudy", "cloudy": "Overcast skies", "fog": "Fog and mist",
    "heat": "Extreme heat", "windy": "Breezy and bright", "gale": "Gale-force winds", "rain": "Rain likely",
    "storm": "Stormy outlook", "flood": "Flood risk", "typhoon": "Typhoon conditions", "tornado": "Tornado warning",
}
SEVERE = {"gale", "storm", "flood", "typhoon", "tornado", "heat"}        # moods that deserve a warning tone


def _mood(bg, sidebar, accent, dim, soft, sky_top, sky_bot, sun, cloud, shade, rain, leaves,
          sun_a, cover, dark, rain_i, wind, bolt, **extra):
    """One mood. `extra` sets the special scene layers (all default to 0 = off): fog, heat, streak (wind streaks),
    spiral (typhoon), funnel (tornado), flood (water level) and the water colour."""
    d = dict(bg=bg, sidebar=sidebar, accent=accent, accent_dim=dim, accent_soft=soft, sky_top=sky_top,
             sky_bot=sky_bot, sun=sun, cloud=cloud, cloud_shade=shade, rain_col=rain,
             sun_a=sun_a, cover=cover, dark=dark, rain=rain_i, wind=wind, bolt=bolt,
             fog=0.0, heat=0.0, streak=0.0, spiral=0.0, funnel=0.0, flood=0.0, water="#7f9a8a")
    d.update(extra)
    for i, c in enumerate(leaves):
        d[f"leaf{i}"] = c
    return d


MOODS = {
    "sunny": _mood("#f6f9e8", "#ecf4d8", "#38792a", "#2a5f1f", "#dcedc2", "#74c6ee", "#f1f8d8", "#ffc933",
                   "#ffffff", "#dbe9f2", "#6aa7c9", ("#5fae45", "#8cc63f", "#3a8a36", "#b7d65a"),
                   1.0, 0.12, 0.0, 0.0, 0.22, 0.0),
    "partly": _mood("#f0f6ea", "#e3eedb", "#2c7f55", "#216143", "#d3ebdc", "#8cc8e8", "#e7f2e4", "#ffd152",
                    "#ffffff", "#d5e3ec", "#6aa7c9", ("#4fa65a", "#7cc058", "#2f8450", "#a8d46a"),
                    0.8, 0.55, 0.05, 0.0, 0.30, 0.0),
    "cloudy": _mood("#eff2ef", "#e2e8e3", "#436f60", "#335548", "#d6e4dd", "#a9b9c4", "#e3eae7", "#e8e0b0",
                    "#f1f4f4", "#c7d1d6", "#7aa0b8", ("#6a9a73", "#8fb48a", "#4c7f64", "#b4c88a"),
                    0.1, 1.0, 0.12, 0.0, 0.30, 0.0),
    "fog": _mood("#eef0f1", "#e2e6e9", "#566a7a", "#41535f", "#dde4e9", "#c5cdd2", "#e9edef", "#f2ead0",
                 "#f3f5f6", "#d3dadd", "#9fb2bf", ("#7f9a88", "#9db39d", "#68877a", "#b7c6a4"),
                 0.1, 0.6, 0.0, 0.0, 0.08, 0.0, fog=1.0),
    "heat": _mood("#fbf3e6", "#f7e9d3", "#a8410b", "#873208", "#fbdcc0", "#ff9d57", "#ffe5a6", "#ffb703",
                  "#fff3dc", "#f6d9b0", "#e0b070", ("#c4a23a", "#d9892b", "#9c8b2c", "#e6bc4c"),
                  1.0, 0.06, 0.0, 0.0, 0.12, 0.0, heat=1.0),
    "rain": _mood("#e8f0f2", "#d9e7ea", "#1f6f73", "#17575a", "#c9e3e5", "#869fb0", "#cfe0e4", "#cfd8dc",
                  "#d9e1e6", "#a9b8c2", "#4a86ad", ("#2f7d5f", "#4a9a78", "#1f6a52", "#78b08a"),
                  0.0, 1.0, 0.5, 0.7, 0.40, 0.0),
    "storm": _mood("#e6e9f0", "#d7dce8", "#47599a", "#374679", "#d4daee", "#6b7a92", "#b9c4d3", "#b8c0cc",
                   "#aab4c2", "#7b8799", "#e3f0ff", ("#2a6b52", "#3f8566", "#1d5646", "#6b9e7c"),
                   0.0, 1.0, 0.9, 1.0, 0.85, 1.0),
    "windy": _mood("#eef7ef", "#dff0e3", "#25806a", "#1c6352", "#cdeee2", "#80d0d6", "#e6f6dc", "#ffd45a",
                   "#ffffff", "#d6ecee", "#6ab0c9", ("#4cb050", "#8bd04c", "#e3a13a", "#c8dc5a"),
                   0.75, 0.45, 0.0, 0.0, 1.0, 0.0, streak=0.35),
    "gale": _mood("#e8f0f5", "#d8e6ee", "#1f6a94", "#175070", "#cfe4f0", "#6f9bb8", "#d4e4ec", "#ffe08a",
                  "#eef3f6", "#b6c8d4", "#86b4cc", ("#3f9a56", "#7fc24a", "#d98b2f", "#b9d04a"),
                  0.1, 0.9, 0.3, 0.1, 2.0, 0.0, streak=1.0),
    "flood": _mood("#edeee4", "#e0e3d3", "#855410", "#684009", "#f0e1c4", "#8c999e", "#cdd2c4", "#d8d2b0",
                   "#cfd5d6", "#a3afb2", "#6f93a6", ("#5f8a4a", "#7a9a4a", "#4a7a40", "#9aa85a"),
                   0.0, 1.0, 0.55, 0.85, 0.35, 0.0, flood=1.0, water="#b09c68"),
    "typhoon": _mood("#e9e6ee", "#dbd6e4", "#7a2c70", "#5f2057", "#e8d2e4", "#4f566e", "#a4abbe", "#b0b6c4",
                     "#9aa3b4", "#6c7589", "#d7e6f4", ("#2a6050", "#3d7a62", "#1d4e42", "#5f9478"),
                     0.0, 1.0, 1.0, 1.0, 2.0, 0.6, spiral=1.0, streak=0.5),
    "tornado": _mood("#eceee0", "#dee2cb", "#665710", "#4c410a", "#e7e3b9", "#68735a", "#c1c698", "#bfc39a",
                     "#a9b08c", "#7b8466", "#a8b890", ("#6d7f3a", "#8e9a3f", "#5a6b34", "#a8a24a"),
                     0.0, 1.0, 0.9, 0.2, 2.0, 0.0, funnel=1.0, water="#7a6a4a"),
}

T: dict = {**STATIC, **{k: MOODS["sunny"][k] for k in DYN}}


def mood_from_weather(precip: float, humidity: float, wind: float, tmax: float | None = None) -> str:
    """Map a day's rainfall (mm), humidity (%), max wind (km/h) and, if known, maximum temperature (C) to a mood.

    A tornado can't be read from daily weather data, so it is never chosen automatically - only from the mood chips."""
    if wind >= 80 and precip >= 20:
        return "typhoon"
    if precip >= 60 or (precip >= 45 and humidity >= 92):
        return "flood"
    if precip >= 15 or (precip >= 8 and wind >= 35):
        return "storm"
    if wind >= 55:
        return "gale"
    if precip >= 4 or (precip >= 2.5 and humidity >= 85):
        return "rain"
    if wind >= 32:
        return "windy"
    if tmax is not None and tmax >= 35 and precip < 1.2:
        return "heat"
    if humidity >= 94 and wind < 12 and precip < 1.2:
        return "fog"
    if precip >= 1.2 or humidity >= 88:
        return "cloudy"
    if humidity >= 78:
        return "partly"
    return "sunny"


def effective_precip(precip: float, chance: float | None = None) -> float:
    """Rainfall (mm) to pick the icon / mood with. The forecast amount is an average over wet and dry outcomes, so on a
    day that is more likely wet than dry (chance of rain >= RAIN_LIKELY) it can look like 'cloudy' even though the
    honest message is 'rain'. Such a day counts as at least a plain rainy 4 mm."""
    if chance is not None and chance >= RAIN_LIKELY:
        return max(precip, 4.0)
    return precip


def _blend(a, b, t):
    if isinstance(a, str):
        return mix(a, b, t)
    return lerp(a, b, t)


# --------------------------------------------------------------------------- #
# Theme: animated mood changes
# --------------------------------------------------------------------------- #
_COLOR_OPTS = ("fg_color", "text_color", "border_color", "hover_color", "button_color", "button_hover_color",
               "progress_color", "selected_color", "selected_hover_color", "unselected_color",
               "unselected_hover_color", "bg")


class Theme:
    DURATION = 0.9

    def __init__(self, ticker, mood: str = "sunny"):
        self.ticker = ticker
        self.root = None
        self.mood = mood
        self.cur = dict(MOODS[mood])            # what is on screen right now (interpolated)
        self.target = dict(MOODS[mood])
        self._applied = {k: self.cur[k] for k in DYN}
        self._bindings: dict = {}               # widget path -> (widget, {option: token})
        self.hidden = None                      # optional fn(widget_path) -> True for widgets nobody can see right now
        self._last: dict = {}                   # token -> colour last pushed to its widgets
        self._tween = None
        self._scrollers: list = []              # CTkScrollableFrames: their inner canvas needs a nudge to follow
        self._last_push = 0.0
        self._listeners: list = []
        T.update({k: self.cur[k] for k in DYN})

    # -- public ------------------------------------------------------------------------- #
    def attach(self, root):
        self.root = root

    def add_listener(self, fn):
        """fn(palette, final) - called on every animation frame and once more with final=True."""
        self._listeners.append(fn)

    def apply(self, mood: str, animate: bool = True):
        if mood not in MOODS:
            raise ValueError(f"unknown mood {mood!r}")
        if mood == self.mood and self._tween is None:
            return
        self._finish()
        self._collect()
        old, new = dict(self.cur), dict(MOODS[mood])
        self.mood, self.target = mood, new
        T.update({k: new[k] for k in DYN})       # widgets built from now on get the final colours
        dur = self.DURATION if (animate and self.ticker.enabled) else 0
        self._tween = Tween(self.ticker, dur, lambda e: self._frame(old, new, e), done=self._done)
        if self._tween.finished:                 # zero duration (animations off): Tween already finished inside its constructor
            self._tween = None

    # -- internals ---------------------------------------------------------------------- #
    def _finish(self):
        if self._tween is not None:
            tw, self._tween = self._tween, None
            tw.finish()

    def _frame(self, old, new, e):
        self.cur = {k: _blend(old[k], new[k], e) for k in new}
        now = time.perf_counter()
        if now - self._last_push >= 1 / 12:          # re-tinting widgets is the costly part: ~12 fps still reads as smooth
            self._last_push = now
            self._push_changed(final=False)
        for fn in list(self._listeners):
            fn(self.cur, False)

    def _done(self):
        self._tween = None
        self.cur = dict(self.target)
        self._push_changed(final=True)
        self._applied = {k: self.cur[k] for k in DYN}
        for fn in list(self._listeners):
            fn(self.cur, True)

    def _push_changed(self, final: bool):
        """Send the tokens that moved since the last push to the widgets showing them - one configure() per widget."""
        changed = {}
        for tok in DYN:
            col = self.cur[tok]
            if final or self._last.get(tok) != col:
                self._last[tok] = col
                changed[tok] = col
        if not changed:
            return
        hidden = None if final or self.hidden is None else self.hidden
        dead = []
        for key, (w, opts) in self._bindings.items():
            kw = {opt: changed[tok] for opt, tok in opts.items() if tok in changed}
            if not kw:
                continue
            try:
                if hidden is not None and hidden(key):      # tabs nobody can see are caught up when the animation ends
                    continue
                w.configure(**kw)
            except Exception:  # noqa: BLE001 - widget was destroyed
                dead.append(key)
        for key in dead:
            self._bindings.pop(key, None)
        if "bg" in changed or "sidebar" in changed:
            for sf in self._scrollers:
                try:                                # re-derives the frame's own tk background from its parent colour
                    sf.configure(fg_color="transparent")
                except Exception:  # noqa: BLE001
                    pass

    def _collect(self):
        """Find every live widget option currently showing a dynamic colour and bind it to its token."""
        if self.root is None:
            return
        # A transition is never running here (apply() finishes it first), so every widget shows the settled
        # palette in self._applied and the bindings can be rebuilt from scratch - no stale entries.
        rev = {v.lower(): k for k, v in self._applied.items()}
        self._bindings = {}
        self._scrollers = []
        stack = [self.root]
        while stack:
            w = stack.pop()
            if isinstance(w, ctk.CTkScrollableFrame):
                self._scrollers.append(w)
            try:
                stack.extend(w.winfo_children())
            except Exception:  # noqa: BLE001
                continue
            for opt in _COLOR_OPTS:
                try:
                    v = w.cget(opt)
                except Exception:  # noqa: BLE001 - widget doesn't have this option
                    continue
                if isinstance(v, str) and v.lower() in rev:
                    self._bindings.setdefault(str(w), (w, {}))[1][opt] = rev[v.lower()]

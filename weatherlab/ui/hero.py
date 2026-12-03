"""Hero banner: the animated weather scene with the location title, tomorrow's temperature, wind /
humidity / local time / moon, the data badge and the Refresh button laid over it - plus the logic that decides which
mood (and therefore which colour theme) the whole app is in.

Mood = the weather. The mood always follows the forecast for tomorrow (or the last observed day
while the models are still training). The left panel also shows wind, humidity, the location's
local time and the moon phase (which side is lit).
"""
from __future__ import annotations

import datetime as dt

import customtkinter as ctk
import pandas as pd

import weatherlab as wc

from .icons import KIND_FOR_MOOD, ui_icon
from .theme import MOOD_TEXT, SEVERE, effective_precip, mood_from_weather
from .astro import describe_humidity, describe_wind, local_now, moon_info
from .scene import WeatherScene
from .widgets import T, font


def _num(row, key, default=0.0):
    try:
        v = float(row[key])
    except (KeyError, TypeError, ValueError):
        return default
    return default if pd.isna(v) else v


class MoodMixin:
    """Builds the hero; the weather mood is always derived from the forecast."""

    def _build_hero(self, parent):
        sc = self.scene = WeatherScene(parent, self.theme, self.ticker, height=224)
        sc.grid(row=0, column=0, sticky="ew")
        # the title / subtitle live on the canvas but are driven like labels
        self.h_title, self.h_sub = sc.title_label, sc.sub_label

        panel = T["panel"]            # embedded widgets sit on the white info panels, so their corners match
        self.refresh_btn = ctk.CTkButton(
            sc, text=" Refresh", image=ui_icon("refresh-cw", "white", 16), compound="left", width=108, height=32, corner_radius=9, bg_color=panel, fg_color=T["accent"],
            hover_color=T["accent_dim"], text_color="#ffffff", font=font(12, True), command=self.refresh_data)
        sc.add_window(self.refresh_btn, lambda W, H: (W - 30, 39), "e")

        self.badge = ctk.CTkLabel(sc, text="", font=font(11, True), corner_radius=8, height=28, padx=10, bg_color=panel,
                                  fg_color="transparent", text_color=T["text"])
        sc.add_window(self.badge, lambda W, H: (W - 144, 39), "e")
        self.badge_kind = None
        self._tz_tried = set()
        self._tick_clock()

    def _tick_clock(self):
        """Refresh the local time + moon now, then again every 20 s."""
        self.update_clock()
        self.after(20000, self._tick_clock)

    def update_clock(self):
        """Local time at the selected location (from its time zone) and the moon phase."""
        loc = self.current_loc() if getattr(self, "loc_id", None) else None
        if loc is None:
            self.scene.set_time("–", "")
            self.scene.set_moon(None, True, "–", "")
            return
        lid, lat, lon = loc["id"], float(loc["lat"]), float(loc["lon"])
        if not loc.get("timezone") and (lid, lat, lon) not in self._tz_tried:
            self._tz_tried.add((lid, lat, lon))       # one background lookup per place per session

            def saved(tz, lid=lid):
                if tz:
                    self.store.set_timezone(lid, tz)
                    self.update_clock()
            self.run_bg(lambda: wc.fetch_timezone(lat, lon), saved, lambda _e: None)
        now = local_now(float(loc["lon"]), tz=loc.get("timezone", ""), country=loc.get("country", ""))
        self.scene.set_time(f"{now:%H:%M}", f"{now:%a %d %b}")
        m = moon_info(dt.datetime.now(dt.timezone.utc), float(loc["lat"]))
        self.scene.set_moon(m["phase"], m["lit_on_right"], m["name"], f"{m['lit'] * 100:.0f}% lit · {m['side']}")

    # -- mood ------------------------------------------------------------------------------ #
    def auto_mood(self) -> str:
        """Mood for tomorrow's forecast; the last observation while there is no forecast yet."""
        a = self.analysis
        if a is not None:
            row = a.forecasts[self.shown_model()].iloc[0]
        elif not self.raw.empty:
            row = self.raw.iloc[-1]
        else:
            return "sunny"
        tmax = _num(row, "temp_max", float("nan"))
        chance = _num(row, "rain_prob", float("nan"))
        precip = effective_precip(_num(row, "precip"), None if chance != chance else chance)
        return mood_from_weather(precip, _num(row, "humidity", 60.0), _num(row, "wind"),
                                 None if tmax != tmax else tmax)

    def refresh_hero(self):
        """Re-derive the mood and the headline numbers; the Theme animates the change."""
        mood = self.auto_mood()
        self.theme.apply(mood)
        a = self.analysis
        if a is not None:
            m = self.shown_model()
            t = a.forecasts[m]["temp_mean"].iloc[0]
            temp, label = f"{t:.0f}°", f"tomorrow · {m}"
        elif not self.raw.empty:
            t = self.raw["temp_mean"].iloc[-1]
            temp, label = (f"{t:.0f}°" if pd.notna(t) else "–"), "last observed"
        else:
            temp, label = "", ""
        cond = ("⚠ " if mood in SEVERE else "") + MOOD_TEXT[mood]
        self.scene.set_icon(KIND_FOR_MOOD[mood])
        self.scene.set_info(cond=cond, temp=temp, temp_label=label)
        self._refresh_stats()
        self.update_clock()

    def _refresh_stats(self):
        """Wind and humidity for the same day the headline temperature describes."""
        a = self.analysis
        if a is not None:
            row = a.forecasts[self.shown_model()].iloc[0]
        elif not self.raw.empty:
            row = self.raw.iloc[-1]
        else:
            self.scene.set_wind("–", "")
            self.scene.set_humidity("–", "")
            return
        wind, hum = _num(row, "wind", float("nan")), _num(row, "humidity", float("nan"))
        self.scene.set_wind(*(("–", "") if wind != wind else (f"{wind:.0f} km/h", describe_wind(wind))))
        self.scene.set_humidity(*(("–", "") if hum != hum else (f"{hum:.0f}%", describe_humidity(hum))))

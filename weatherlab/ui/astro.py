"""Small astronomy / wording helpers for the hero banner: moon phase, local time, wind + humidity wording.

Stdlib only, no network: the moon phase comes from the mean synodic month (accurate to well under
a day, plenty for a phase icon) and the local time from the location's time zone.
"""
from __future__ import annotations

import datetime as dt
import math

SYNODIC = 29.530588853                                         # days between new moons
_NEW_MOON = dt.datetime(2000, 1, 6, 18, 14, tzinfo=dt.timezone.utc)   # a reference new moon

_NAMES = [(0.0, "New moon"), (0.03, "Waxing crescent"), (0.22, "First quarter"), (0.28, "Waxing gibbous"),
          (0.47, "Full moon"), (0.53, "Waning gibbous"), (0.72, "Last quarter"), (0.78, "Waning crescent"),
          (0.97, "New moon")]


def moon_info(when: dt.datetime, lat: float = 45.0) -> dict:
    """Phase of the moon at `when` (UTC) as seen from latitude `lat`.

    phase         0..1 through the cycle (0 = new, 0.5 = full)
    lit           illuminated fraction 0..1
    lit_on_right  which side of the disc is lit as seen from `lat` (a waxing moon is lit on its right in the
                  northern hemisphere and on its left in the southern one; waning is the other way round)
    side          "right side" / "left side" / "both sides" / "dark" for the label
    """
    if when.tzinfo is None:
        when = when.replace(tzinfo=dt.timezone.utc)
    age = ((when - _NEW_MOON).total_seconds() / 86400.0) % SYNODIC
    phase = age / SYNODIC
    lit = (1 - math.cos(2 * math.pi * phase)) / 2
    waxing = phase < 0.5
    on_right = waxing if lat >= 0 else not waxing
    name = next(n for lo, n in reversed(_NAMES) if phase >= lo)
    if lit < 0.02:
        side = "dark"
    elif lit > 0.98:
        side = "both sides"
    else:
        side = "right side" if on_right else "left side"
    return {"phase": phase, "lit": lit, "lit_on_right": on_right, "name": name, "side": side, "age_days": age}


def moon_polygon(phase: float, lit_on_right: bool, r: float, cx: float = 0.0, cy: float = 0.0, n: int = 24) -> list[float]:
    """Flat point list of the lit part of the moon disc (empty at new moon), centred on (cx, cy).

    The outer edge is the lit limb; the inner edge is the terminator, an ellipse half-width r*cos(2*pi*phase)."""
    k = math.cos(2 * math.pi * phase)
    s = 1.0 if lit_on_right else -1.0
    if (1 - k) / 2 < 0.01:
        return []
    pts = []
    for i in range(n + 1):                                    # limb, top -> bottom
        th = math.pi * i / n
        pts += [cx + s * r * math.sin(th), cy - r * math.cos(th)]
    for i in range(n + 1):                                    # terminator, bottom -> top
        th = math.pi - math.pi * i / n
        pts += [cx + s * r * k * math.sin(th), cy - r * math.cos(th)]
    return pts


# single-zone countries, used only until the real zone has been fetched from Open-Meteo
COUNTRY_TZ = {"philippines": "Asia/Manila", "japan": "Asia/Tokyo", "south korea": "Asia/Seoul", "singapore": "Asia/Singapore",
              "thailand": "Asia/Bangkok", "vietnam": "Asia/Ho_Chi_Minh", "india": "Asia/Kolkata", "united kingdom": "Europe/London",
              "ireland": "Europe/Dublin", "taiwan": "Asia/Taipei", "malaysia": "Asia/Kuala_Lumpur", "new zealand": "Pacific/Auckland"}


def local_now(lon: float, now: dt.datetime | None = None, tz: str = "", country: str = "") -> dt.datetime:
    """Local clock time (naive) for a place.

    Uses its IANA zone (`tz`, e.g. "Asia/Manila", which handles daylight saving), else a single-zone country's zone,
    else the whole-hour offset nearest its longitude - only a rough guess, which is why the zone is fetched."""
    now = now or dt.datetime.now(dt.timezone.utc)
    zone = tz or COUNTRY_TZ.get((country or "").strip().lower(), "")
    if zone:
        try:
            from zoneinfo import ZoneInfo
            return now.astimezone(ZoneInfo(zone)).replace(tzinfo=None)
        except Exception:  # noqa: BLE001 - unknown zone name or no tz database on this machine
            pass
    return (now + dt.timedelta(hours=round(lon / 15.0))).replace(tzinfo=None)


def describe_wind(kmh: float) -> str:
    """Beaufort-style wording for a daily maximum wind speed in km/h."""
    for limit, text in [(2, "Calm"), (12, "Light air"), (20, "Light breeze"), (29, "Gentle breeze"), (39, "Moderate breeze"),
                        (50, "Fresh breeze"), (62, "Strong breeze"), (75, "Near gale"), (89, "Gale"), (103, "Strong gale"),
                        (118, "Storm")]:
        if kmh < limit:
            return text
    return "Violent storm"


def describe_humidity(pct: float) -> str:
    return "Dry" if pct < 30 else "Comfortable" if pct < 60 else "Humid" if pct < 80 else "Very humid"

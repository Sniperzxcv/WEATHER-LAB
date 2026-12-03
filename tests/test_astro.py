"""Moon phase, local time and wording helpers (no GUI):  python -m pytest tests/test_astro.py  or  python tests/test_astro.py"""
import datetime as dt
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import importlib.util  # noqa: E402

spec = importlib.util.spec_from_file_location("astro", Path(__file__).resolve().parents[1] / "weatherlab" / "ui" / "astro.py")
astro = importlib.util.module_from_spec(spec)
spec.loader.exec_module(astro)
UTC = dt.timezone.utc


def test_known_phases():
    full = astro.moon_info(dt.datetime(2026, 12, 24, 1, 28, tzinfo=UTC))
    new = astro.moon_info(dt.datetime(2026, 12, 9, 23, 52, tzinfo=UTC))
    assert full["name"] == "Full moon" and full["lit"] > 0.99
    assert new["name"] == "New moon" and new["lit"] < 0.01 and new["side"] == "dark"


def test_side_flips_with_hemisphere_and_waxing():
    waxing = dt.datetime(2026, 12, 17, tzinfo=UTC)
    assert astro.moon_info(waxing, 50)["lit_on_right"] is True
    assert astro.moon_info(waxing, -35)["lit_on_right"] is False
    waning = dt.datetime(2026, 12, 3, tzinfo=UTC)
    assert astro.moon_info(waning, 50)["side"] == "left side"
    assert astro.moon_info(waning, -35)["side"] == "right side"


def test_polygon():
    assert astro.moon_polygon(0.0, True, 10) == []
    half = astro.moon_polygon(0.25, True, 10)
    xs = half[0::2]
    assert min(xs) >= -1e-9 and max(xs) <= 10 + 1e-9          # first quarter: only the right half is lit
    left = astro.moon_polygon(0.75, False, 10)[0::2]
    assert max(left) <= 1e-9


def test_local_time_and_words():
    now = dt.datetime(2026, 12, 3, 12, 0, tzinfo=UTC)
    assert astro.local_now(0.0, now).hour == 12
    assert astro.local_now(90.0, now).hour == 18
    assert astro.local_now(-120.0, now).hour == 4
    assert astro.local_now(123.7, now).hour == 20                              # Tangub by longitude: whole hours only
    assert astro.local_now(123.7, now, tz="Asia/Manila").hour == 20
    assert astro.local_now(123.7, now, tz="Asia/Manila").minute == 0           # exactly Manila time, not UTC+8:15
    assert astro.local_now(123.7, now, country="Philippines").minute == 0
    assert astro.local_now(0.0, now, tz="Not/AZone").hour == 12                # bad zone falls back
    assert astro.describe_wind(5) == "Light air" and astro.describe_wind(100) == "Strong gale"
    assert astro.describe_humidity(20) == "Dry" and astro.describe_humidity(90) == "Very humid"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)

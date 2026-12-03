"""
Multi-year history + incremental refresh (no GUI, no network - Open-Meteo is replaced by a fake):

    python tests/test_history.py

Checks: the first refresh pulls the whole window in one-year requests, a second refresh downloads only the tail and
rewrites nothing, a revised value is picked up (and stamped), a hole is refilled, manual edits survive, old databases
are migrated, the SQLite file runs in WAL mode, and the offline fallbacks.
"""
import datetime as dt
import math
import sqlite3
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from weatherlab import HISTORY_DAYS, Store  # noqa: E402
from weatherlab import data as D  # noqa: E402

FAILS = []


def check(label, cond):
    print(("PASS " if cond else "FAIL ") + label, flush=True)
    if not cond:
        FAILS.append(label)


class FakeOpenMeteo:
    """Stands in for D._get_json: a smooth deterministic series, optionally with 'revised' days."""

    def __init__(self):
        self.calls = []
        self.revised = {}

    def value(self, day: dt.date, api_key: str) -> float:
        base = {"temperature_2m_max": 31, "temperature_2m_min": 23, "temperature_2m_mean": 27,
                "relative_humidity_2m_mean": 78, "precipitation_sum": 3, "wind_speed_10m_max": 18,
                "pressure_msl_mean": 1010}[api_key]
        v = base + 2.0 * math.sin(day.toordinal() / 9.0)
        return round(v + self.revised.get(day.isoformat(), 0.0), 2)

    def __call__(self, url, params, tries=3):
        self.calls.append(url)
        if "archive" in url:
            a, b = dt.date.fromisoformat(params["start_date"]), dt.date.fromisoformat(params["end_date"])
        else:
            today = dt.date.today()
            a, b = today - dt.timedelta(days=params["past_days"]), today
        days = [a + dt.timedelta(days=i) for i in range((b - a).days + 1)]
        out = {"time": [d.isoformat() for d in days]}
        for key in D._OM_DAILY:
            out[key] = [self.value(d, key) for d in days]
        return {"daily": out}

    def archive_calls(self):
        return sum("archive" in u for u in self.calls)


def run():
    tmp = Path(tempfile.mkdtemp())
    s = Store(tmp / "h.db")
    lid = s.list_locations()[0]["id"]
    fake = FakeOpenMeteo()
    D._get_json = fake

    # --- first refresh: whole window, one-year requests -------------------------------------------------- #
    r = D.refresh_location(s, lid)
    first, last, n = s.coverage(lid, "api")
    yesterday = dt.date.today() - dt.timedelta(days=1)
    check("first refresh is source=api", r["source"] == "api" and r["error"] is None)
    check(f"first refresh stores the full window ({n} rows)", n == HISTORY_DAYS and last == yesterday.isoformat())
    check("window was fetched in several one-year requests", fake.archive_calls() >= 4)
    rd = s.list_readings(lid)
    check("every row is stamped with updated_at", rd["updated_at"].notna().all())
    check("no demo rows mixed in", set(rd["source"]) == {"api"})

    # --- second refresh: tail only, nothing rewritten ---------------------------------------------------- #
    stamps = dict(zip(rd["date"], rd["updated_at"]))
    fake.calls.clear()
    time.sleep(1.1)
    r2 = D.refresh_location(s, lid)
    check("second refresh downloads only the tail (1 archive request)", fake.archive_calls() == 1)
    check(f"second refresh checks ~{D.REFETCH_DAYS + 8} days, not {HISTORY_DAYS}", r2["rows"] < 40)
    check("identical data is not rewritten (changed == 0)", r2["changed"] == 0)
    rd2 = s.list_readings(lid)
    check("updated_at untouched for unchanged rows", dict(zip(rd2["date"], rd2["updated_at"])) == stamps)

    # --- a revised value is picked up and stamped --------------------------------------------------------- #
    day = (yesterday - dt.timedelta(days=3)).isoformat()
    fake.revised[day] = 1.5
    time.sleep(1.1)
    r3 = D.refresh_location(s, lid)
    row = s.list_readings(lid, day, day).iloc[0]
    old = stamps[day]
    check("revised value is saved", abs(row["temp_mean"] - fake.value(dt.date.fromisoformat(day), "temperature_2m_mean")) < 1e-6)
    check("only the revised row counts as changed", r3["changed"] == 7 or r3["changed"] == 1)   # one row, all 7 variables moved
    check("updated_at moved for the revised row", row["updated_at"] > old)

    # --- manual edits survive ---------------------------------------------------------------------------- #
    mday = (yesterday - dt.timedelta(days=5)).isoformat()
    mid = int(s.list_readings(lid, mday, mday).iloc[0]["id"])
    s.update_reading(mid, mday, {"temp_max": 44, "temp_min": 30})
    fake.revised[mday] = 5.0
    D.refresh_location(s, lid)
    check("manual edit is not overwritten by a refresh", s.list_readings(lid, mday, mday).iloc[0]["temp_max"] == 44)

    # --- a hole in the tail is refilled -------------------------------------------------------------------- #
    with sqlite3.connect(s.path) as c:
        c.execute("DELETE FROM readings WHERE location_id=? AND date>? AND source='api'",
                  (lid, (yesterday - dt.timedelta(days=30)).isoformat()))
    _, last2, _ = s.coverage(lid, "api")
    check("setup: tail removed", last2 < yesterday.isoformat())
    fake.calls.clear()
    D.refresh_location(s, lid)
    _, last3, n3 = s.coverage(lid, "api")
    check("hole refilled up to yesterday", last3 == yesterday.isoformat() and n3 >= HISTORY_DAYS - 1)
    check("refilling needs one archive request", fake.archive_calls() == 1)

    # --- short history (e.g. an old 1-year database) is topped up backwards ---------------------------------- #
    with sqlite3.connect(s.path) as c:
        c.execute("DELETE FROM readings WHERE location_id=? AND date<?", (lid, (yesterday - dt.timedelta(days=364)).isoformat()))
    start = D.plan_refresh(s, lid, HISTORY_DAYS)
    check("plan_refresh asks for the whole window when stored history is short", (dt.date.today() - start).days == HISTORY_DAYS)
    D.refresh_location(s, lid)
    check("back-filled to the full window", s.coverage(lid, "api")[2] >= HISTORY_DAYS - 1)

    # --- progress callback --------------------------------------------------------------------------------- #
    seen = []
    D.fetch_history(8.4, 124.6, 800, progress=lambda f, m: seen.append((f, m)))
    check("progress reports increasing fractions", len(seen) >= 3 and all(a[0] <= b[0] for a, b in zip(seen, seen[1:])))

    # --- WAL + migration of a database from before change tracking ------------------------------------------- #
    with sqlite3.connect(s.path) as c:
        check("database runs in WAL mode", c.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal")
    old_db = tmp / "old.db"
    with sqlite3.connect(old_db) as c:
        c.executescript("""
            CREATE TABLE locations(id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL UNIQUE COLLATE NOCASE,
                country TEXT NOT NULL DEFAULT '', lat REAL NOT NULL, lon REAL NOT NULL, notes TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);
            CREATE TABLE readings(id INTEGER PRIMARY KEY AUTOINCREMENT, location_id INTEGER NOT NULL REFERENCES locations(id)
                ON DELETE CASCADE, date TEXT NOT NULL, temp_max REAL, temp_min REAL, temp_mean REAL, humidity REAL,
                precip REAL, wind REAL, pressure REAL, source TEXT NOT NULL DEFAULT 'manual', note TEXT NOT NULL DEFAULT '',
                UNIQUE(location_id, date));
            INSERT INTO locations(name,lat,lon) VALUES('Old',1,2);
            INSERT INTO readings(location_id,date,temp_max,temp_min,temp_mean,source) VALUES(1,'2024-01-01',30,24,27,'api');""")
    so = Store(old_db, seed=False)
    ro = so.list_readings(1)
    check("old database is migrated and keeps its data", len(ro) == 1 and ro.iloc[0]["temp_max"] == 30 and "updated_at" in ro.columns)

    # --- offline behaviour --------------------------------------------------------------------------------------- #
    def offline(url, params, tries=3):
        raise ConnectionError("no network")
    D._get_json = offline
    s2 = Store(tmp / "off.db")
    lid2 = s2.list_locations()[0]["id"]
    r4 = D.refresh_location(s2, lid2)
    check("offline + empty -> demo data for the whole window", r4["source"] == "synthetic" and s2.coverage(lid2)[2] == HISTORY_DAYS)
    r5 = D.refresh_location(s, lid)
    check("offline + existing data -> keeps it and says so", r5["source"] == "none" and s.coverage(lid, "api")[2] >= HISTORY_DAYS - 1)

    print("\nFAILED:" if FAILS else "\nALL PASSED", FAILS or "")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    run()

"""
Data layer: validation, the SQLite store (full CRUD) and the weather sources.

* validate_reading / parse_date   input checking shared by the GUI and CSV import
* Store                           locations + daily readings, upsert that protects manual edits
* geocode / fetch_history         Open-Meteo (free, no API key)
* synthetic_history               clearly-flagged offline demo data
* refresh_location                pull fresh history, falling back to demo data when offline
(the forecast log lives in tracking.py, in the same database)
"""
from __future__ import annotations

import datetime as dt
import math
import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

from .constants import HISTORY_DAYS, LABELS, UNITS, VARS

# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #
_RANGES = {
    "temp_max": (-90, 60), "temp_min": (-90, 60), "temp_mean": (-90, 60),
    "humidity": (0, 100), "precip": (0, 2000), "wind": (0, 500), "pressure": (850, 1100),
}


def parse_date(value) -> str:
    """Return ISO date string or raise ValueError."""
    if isinstance(value, (dt.date, dt.datetime, pd.Timestamp)):
        return pd.Timestamp(value).strftime("%Y-%m-%d")
    try:
        return pd.Timestamp(str(value).strip()).strftime("%Y-%m-%d")
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"'{value}' is not a valid date (use YYYY-MM-DD)") from exc


def validate_reading(values: dict) -> dict:
    """Coerce/validate a reading dict. Fills temp_mean from max/min if omitted."""
    out = {}
    for k in VARS:
        v = values.get(k)
        if v is None or (isinstance(v, str) and not v.strip()) or (isinstance(v, float) and math.isnan(v)):
            out[k] = None
            continue
        try:
            f = float(v)
        except (TypeError, ValueError):
            raise ValueError(f"{LABELS[k]} must be a number") from None
        lo, hi = _RANGES[k]
        if not lo <= f <= hi:
            raise ValueError(f"{LABELS[k]} must be between {lo} and {hi} {UNITS[k]}")
        out[k] = f
    if out["temp_mean"] is None and out["temp_max"] is not None and out["temp_min"] is not None:
        out["temp_mean"] = round((out["temp_max"] + out["temp_min"]) / 2, 2)
    if out["temp_max"] is not None and out["temp_min"] is not None and out["temp_max"] < out["temp_min"]:
        raise ValueError("High temp cannot be lower than low temp")
    if all(out[k] is None for k in VARS):
        raise ValueError("Enter at least one measurement")
    return out


# --------------------------------------------------------------------------- #
# Store: SQLite + CRUD
# --------------------------------------------------------------------------- #
DEFAULT_DB = Path(os.environ.get("WEATHERLAB_DB", Path.home() / ".weather_lab" / "weather.db"))

_SCHEMA = """
CREATE TABLE IF NOT EXISTS locations(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE COLLATE NOCASE,
    country TEXT NOT NULL DEFAULT '',
    lat REAL NOT NULL,
    lon REAL NOT NULL,
    notes TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    timezone TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS readings(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    location_id INTEGER NOT NULL REFERENCES locations(id) ON DELETE CASCADE,
    date TEXT NOT NULL,
    temp_max REAL, temp_min REAL, temp_mean REAL,
    humidity REAL, precip REAL, wind REAL, pressure REAL,
    source TEXT NOT NULL DEFAULT 'manual',
    note TEXT NOT NULL DEFAULT '',
    updated_at TEXT,
    UNIQUE(location_id, date)
);
CREATE INDEX IF NOT EXISTS idx_readings_loc_date ON readings(location_id, date);
CREATE TABLE IF NOT EXISTS forecasts(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    location_id INTEGER NOT NULL REFERENCES locations(id) ON DELETE CASCADE,
    model TEXT NOT NULL,
    issued_on TEXT NOT NULL,          -- the last day of data the forecast was made from
    target_date TEXT NOT NULL,        -- the day it is about
    horizon INTEGER NOT NULL,
    var TEXT NOT NULL,
    value REAL, lo REAL, hi REAL,     -- prediction and its 80% band
    created_at TEXT NOT NULL,
    UNIQUE(location_id, model, issued_on, target_date, var)
);
CREATE INDEX IF NOT EXISTS idx_forecasts_loc_target ON forecasts(location_id, var, target_date);
"""

SEED_LOCATIONS = [
    ("Cagayan de Oro", "Philippines", 8.4542, 124.6319, "Home base"),
    ("Manila", "Philippines", 14.5995, 120.9842, ""),
    ("Vancouver", "Canada", 49.2827, -123.1207, ""),
]


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


class Store:
    """Thin SQLite wrapper. Opens a short-lived connection per call, so it is safe to
    use from GUI worker threads."""

    def __init__(self, path: str | os.PathLike | None = None, seed: bool = True):
        self.path = Path(path) if path else DEFAULT_DB
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.executescript(_SCHEMA)
            if "updated_at" not in {r["name"] for r in c.execute("PRAGMA table_info(readings)")}:
                c.execute("ALTER TABLE readings ADD COLUMN updated_at TEXT")      # databases made before change-tracking
            if "timezone" not in {r["name"] for r in c.execute("PRAGMA table_info(locations)")}:
                c.execute("ALTER TABLE locations ADD COLUMN timezone TEXT NOT NULL DEFAULT ''")   # IANA zone, filled on refresh
            if seed and c.execute("SELECT COUNT(*) FROM locations").fetchone()[0] == 0:
                c.executemany(
                    "INSERT INTO locations(name,country,lat,lon,notes) VALUES(?,?,?,?,?)", SEED_LOCATIONS)

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(self.path, timeout=15)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA journal_mode = WAL")        # readers (the UI) never block the writer (a refresh)
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    # ----------------------------- locations ------------------------------- #
    def list_locations(self) -> list[dict]:
        with self._conn() as c:
            rows = c.execute(
                """SELECT l.*, COUNT(r.id) AS n_readings, MIN(r.date) AS first_date, MAX(r.date) AS last_date
                   FROM locations l LEFT JOIN readings r ON r.location_id = l.id
                   GROUP BY l.id ORDER BY l.name COLLATE NOCASE""").fetchall()
        return [dict(r) for r in rows]

    def get_location(self, loc_id: int) -> dict | None:
        with self._conn() as c:
            r = c.execute("SELECT * FROM locations WHERE id=?", (loc_id,)).fetchone()
        return dict(r) if r else None

    @staticmethod
    def _check_location(name, lat, lon):
        name = (name or "").strip()
        if not name:
            raise ValueError("Name is required")
        try:
            lat, lon = float(lat), float(lon)
        except (TypeError, ValueError):
            raise ValueError("Latitude and longitude must be numbers") from None
        if not -90 <= lat <= 90:
            raise ValueError("Latitude must be between -90 and 90")
        if not -180 <= lon <= 180:
            raise ValueError("Longitude must be between -180 and 180")
        return name, lat, lon

    def add_location(self, name, lat, lon, country="", notes="") -> int:
        name, lat, lon = self._check_location(name, lat, lon)
        try:
            with self._conn() as c:
                cur = c.execute("INSERT INTO locations(name,country,lat,lon,notes) VALUES(?,?,?,?,?)",
                                (name, country.strip(), lat, lon, notes.strip()))
                return cur.lastrowid
        except sqlite3.IntegrityError:
            raise ValueError(f"A location named '{name}' already exists") from None

    def update_location(self, loc_id, name, lat, lon, country="", notes="") -> None:
        name, lat, lon = self._check_location(name, lat, lon)
        try:
            with self._conn() as c:
                c.execute("UPDATE locations SET name=?,country=?,lat=?,lon=?,notes=?,timezone='' WHERE id=?",   # zone is re-detected
                          (name, country.strip(), lat, lon, notes.strip(), loc_id))
        except sqlite3.IntegrityError:
            raise ValueError(f"A location named '{name}' already exists") from None

    def set_timezone(self, loc_id, tz: str) -> None:
        with self._conn() as c:
            c.execute("UPDATE locations SET timezone=? WHERE id=?", (tz or "", loc_id))

    def delete_location(self, loc_id) -> None:
        with self._conn() as c:
            c.execute("DELETE FROM locations WHERE id=?", (loc_id,))

    # ------------------------------ readings ------------------------------- #
    def list_readings(self, loc_id, start=None, end=None, source=None) -> pd.DataFrame:
        q, args = "SELECT * FROM readings WHERE location_id=?", [loc_id]
        if start:
            q += " AND date>=?"; args.append(parse_date(start))
        if end:
            q += " AND date<=?"; args.append(parse_date(end))
        if source:
            q += " AND source=?"; args.append(source)
        q += " ORDER BY date"
        with self._conn() as c:
            rows = c.execute(q, args).fetchall()
        cols = ["id", "location_id", "date", *VARS, "source", "note", "updated_at"]
        return pd.DataFrame([dict(r) for r in rows], columns=cols)

    def get_reading(self, reading_id) -> dict | None:
        with self._conn() as c:
            r = c.execute("SELECT * FROM readings WHERE id=?", (reading_id,)).fetchone()
        return dict(r) if r else None

    def add_reading(self, loc_id, date, values: dict, note="") -> int:
        date = parse_date(date)
        vals = validate_reading(values)
        try:
            with self._conn() as c:
                cur = c.execute(
                    f"INSERT INTO readings(location_id,date,{','.join(VARS)},source,note,updated_at) "
                    f"VALUES(?,?,{','.join('?' * len(VARS))},'manual',?,?)",
                    (loc_id, date, *[vals[k] for k in VARS], note.strip(), _now()))
                return cur.lastrowid
        except sqlite3.IntegrityError:
            raise ValueError(f"A reading for {date} already exists - edit it instead") from None

    def update_reading(self, reading_id, date, values: dict, note="") -> None:
        date = parse_date(date)
        vals = validate_reading(values)
        sets = ",".join(f"{k}=?" for k in VARS)
        try:
            with self._conn() as c:
                c.execute(f"UPDATE readings SET date=?,{sets},source='manual',note=?,updated_at=? WHERE id=?",
                          (date, *[vals[k] for k in VARS], note.strip(), _now(), reading_id))
        except sqlite3.IntegrityError:
            raise ValueError(f"Another reading already uses {date}") from None

    def delete_readings(self, ids) -> int:
        ids = list(ids)
        if not ids:
            return 0
        with self._conn() as c:
            cur = c.execute(f"DELETE FROM readings WHERE id IN ({','.join('?' * len(ids))})", ids)
            return cur.rowcount

    def clear_source(self, loc_id, source) -> int:
        with self._conn() as c:
            return c.execute("DELETE FROM readings WHERE location_id=? AND source=?", (loc_id, source)).rowcount

    def coverage(self, loc_id, source=None) -> tuple[str | None, str | None, int]:
        """(first date, last date, row count) of a location's readings, optionally of one source only."""
        q, args = "SELECT MIN(date), MAX(date), COUNT(*) FROM readings WHERE location_id=?", [loc_id]
        if source:
            q += " AND source=?"; args.append(source)
        with self._conn() as c:
            a, b, n = c.execute(q, args).fetchone()
        return a, b, int(n)

    def upsert_readings(self, loc_id, frame: pd.DataFrame, source: str) -> int:
        """Bulk insert/update; returns how many rows were new or actually changed (an identical row is left alone,
        so `updated_at` records when a value really moved). Rows edited by hand (source='manual') are never overwritten."""
        if frame is None or frame.empty:
            return 0
        recs = []
        for _, r in frame.iterrows():
            vals = [None if pd.isna(r.get(k)) else float(r.get(k)) for k in VARS]
            recs.append((loc_id, parse_date(r["date"]), *vals, source, _now()))
        cols = ",".join(VARS)
        sets = ",".join(f"{k}=excluded.{k}" for k in VARS)
        differs = " OR ".join(f"readings.{k} IS NOT excluded.{k}" for k in VARS)
        with self._conn() as c:
            before = c.total_changes
            c.executemany(
                f"INSERT INTO readings(location_id,date,{cols},source,updated_at) VALUES(?,?,{','.join('?' * len(VARS))},?,?) "
                f"ON CONFLICT(location_id,date) DO UPDATE SET {sets},source=excluded.source,updated_at=excluded.updated_at "
                f"WHERE readings.source != 'manual' AND ({differs} OR readings.source != excluded.source)", recs)
            return c.total_changes - before

    # ------------------------------ import/export -------------------------- #
    def export_csv(self, loc_id, path) -> int:
        df = self.list_readings(loc_id).drop(columns=["id", "location_id"])
        df.to_csv(path, index=False)
        return len(df)

    def import_csv(self, loc_id, path) -> tuple[int, int]:
        """Import rows from CSV (needs a 'date' column plus any measurement columns).
        Returns (imported, skipped). Imported rows are marked manual."""
        df = pd.read_csv(path)
        df.columns = [str(c).strip().lower() for c in df.columns]
        if "date" not in df.columns:
            raise ValueError("CSV needs a 'date' column")
        ok = bad = 0
        for _, r in df.iterrows():
            try:
                vals = {k: (r[k] if k in df.columns else None) for k in VARS}
                vals = {k: (None if pd.isna(v) else v) for k, v in vals.items()}
                date = parse_date(r["date"])
                exists = self.list_readings(loc_id, date, date)
                if exists.empty:
                    self.add_reading(loc_id, date, vals, note="csv import")
                else:
                    self.update_reading(int(exists.iloc[0]["id"]), date, vals, note="csv import")
                ok += 1
            except ValueError:
                bad += 1
        return ok, bad


# --------------------------------------------------------------------------- #
# Data sources
# --------------------------------------------------------------------------- #
_OM_DAILY = {
    "temperature_2m_max": "temp_max", "temperature_2m_min": "temp_min", "temperature_2m_mean": "temp_mean",
    "relative_humidity_2m_mean": "humidity", "precipitation_sum": "precip",
    "wind_speed_10m_max": "wind", "pressure_msl_mean": "pressure",
}


def geocode(query: str, count: int = 6) -> list[dict]:
    import requests
    r = requests.get("https://geocoding-api.open-meteo.com/v1/search",
                     params={"name": query, "count": count, "language": "en"}, timeout=10)
    r.raise_for_status()
    return [{"name": x["name"], "country": x.get("country", ""), "admin1": x.get("admin1", ""),
             "lat": x["latitude"], "lon": x["longitude"]} for x in r.json().get("results", [])]


def _om_frame(js: dict) -> pd.DataFrame:
    d = js["daily"]
    df = pd.DataFrame({"date": d["time"]})
    for api, col in _OM_DAILY.items():
        df[col] = pd.to_numeric(pd.Series(d.get(api, [None] * len(df))), errors="coerce")
    return df


def _get_json(url: str, params: dict, tries: int = 3) -> dict:
    """GET with a short back-off: a multi-year refresh makes several calls and one hiccup shouldn't sink it."""
    import time

    import requests
    last = None
    for i in range(tries):
        try:
            r = requests.get(url, params=params, timeout=30)
            if r.status_code == 429 or r.status_code >= 500:
                raise requests.HTTPError(f"HTTP {r.status_code}")
            r.raise_for_status()
            return r.json()
        except (requests.RequestException, ValueError) as exc:
            last = exc
            if i < tries - 1:
                time.sleep(1.5 * (i + 1))
    raise last


def fetch_history(lat: float, lon: float, days: int = HISTORY_DAYS, start: dt.date | None = None,
                  progress=None) -> pd.DataFrame:
    """Daily history ending yesterday from Open-Meteo: ERA5 archive in one-year requests (multi-year pulls stay
    small and a failure loses one year, not everything) plus the forecast API's recent days for the last week.

    `start` (a date) overrides `days`, which is how an incremental refresh asks for just the new tail.
    `progress(fraction, message)` is optional."""
    today = dt.date.today()
    end = today - dt.timedelta(days=1)
    start = start or end - dt.timedelta(days=days - 1)
    arch_end = min(end, today - dt.timedelta(days=8))  # ERA5 archive lags a few days
    daily = ",".join(_OM_DAILY)
    spans, cur = [], start
    while cur <= arch_end:
        nxt = min(cur + dt.timedelta(days=365), arch_end)
        spans.append((cur, nxt))
        cur = nxt + dt.timedelta(days=1)
    parts = []
    for i, (a, b) in enumerate(spans):
        if progress:
            progress(i / (len(spans) + 1), f"Downloading {a:%b %Y} – {b:%b %Y}…")
        js = _get_json("https://archive-api.open-meteo.com/v1/archive", {
            "latitude": lat, "longitude": lon, "start_date": a.isoformat(), "end_date": b.isoformat(),
            "daily": daily, "timezone": "auto"})
        parts.append(_om_frame(js))
    if progress:
        progress(len(spans) / (len(spans) + 1), "Downloading the latest days…")
    js = _get_json("https://api.open-meteo.com/v1/forecast", {
        "latitude": lat, "longitude": lon, "daily": daily, "past_days": 10, "forecast_days": 1, "timezone": "auto"})
    recent = _om_frame(js)
    tz = js.get("timezone", "")
    recent = recent[(recent["date"] > arch_end.isoformat()) & (recent["date"] <= end.isoformat())
                    & (recent["date"] >= start.isoformat())]
    parts.append(recent)
    df = pd.concat(parts).drop_duplicates("date", keep="first").sort_values("date").reset_index(drop=True)
    if df.empty or df[VARS].isna().all(axis=None):
        raise RuntimeError("Open-Meteo returned no data")
    df.attrs["timezone"] = tz
    return df


def fetch_timezone(lat: float, lon: float) -> str:
    """The IANA time zone of a point (e.g. 'Asia/Manila') from Open-Meteo; '' if unknown."""
    js = _get_json("https://api.open-meteo.com/v1/forecast", {
        "latitude": lat, "longitude": lon, "daily": "temperature_2m_max", "forecast_days": 1, "timezone": "auto"})
    return js.get("timezone", "") or ""


def synthetic_history(lat: float, lon: float, days: int = 365) -> pd.DataFrame:
    """Plausible, deterministic demo weather (seasonal cycle + autocorrelated noise + rain spells).
    Used only when the network is unreachable; rows are tagged source='synthetic'."""
    rng = np.random.default_rng(int(abs(lat) * 1000 + abs(lon) * 10) % (2 ** 31))
    end = dt.date.today() - dt.timedelta(days=1)
    dates = pd.date_range(end=end, periods=days)
    doy = dates.day_of_year.to_numpy()
    n = len(dates)
    mean_t = 27.5 - 0.42 * max(abs(lat) - 10, 0)
    amp = min(0.17 * abs(lat), 11) + 0.8
    peak = 200 if lat >= 0 else 20
    seasonal = mean_t + amp * np.cos(2 * np.pi * (doy - peak) / 365.25)

    def ar1(phi, sd):
        x = np.zeros(n)
        for i in range(1, n):
            x[i] = phi * x[i - 1] + rng.normal(0, sd)
        return x

    pres_anom = ar1(0.86, 2.4)
    temp_anom = ar1(0.72, 1.5)
    wet = np.zeros(n, dtype=bool)
    base = 0.30 + 0.12 * np.sin(2 * np.pi * (doy - 150) / 365.25)
    for i in range(1, n):
        p = base[i] + 0.22 * wet[i - 1] - 0.045 * (pres_anom[i] - pres_anom[i - 1] * 0.5)
        wet[i] = rng.random() < np.clip(p, 0.03, 0.92)
    precip = np.where(wet, rng.gamma(0.9, 8.0, n), 0.0)
    tmean = seasonal + temp_anom - 1.6 * wet
    dtr = np.clip(7.0 - 2.5 * wet + rng.normal(0, 0.9, n), 2.5, 14)
    humidity = np.clip(70 + 11 * wet - 1.3 * temp_anom - 0.8 * pres_anom + ar1(0.6, 3.0), 28, 100)
    wind = np.clip(14 + 7 * wet + ar1(0.5, 3.2), 3, 70)
    pressure = 1012.5 + pres_anom - 2.5 * wet
    return pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"),
        "temp_max": tmean + dtr * 0.55, "temp_min": tmean - dtr * 0.45, "temp_mean": tmean,
        "humidity": humidity, "precip": precip, "wind": wind, "pressure": pressure}).round(2)


REFETCH_DAYS = 14      # an incremental refresh re-reads this much of the tail: the newest days get revised later


def plan_refresh(store: Store, loc_id: int, days: int, today: dt.date | None = None) -> dt.date:
    """Where a refresh should start. Full window the first time (or when the stored history is shorter than
    wanted, e.g. a database from before multi-year history); afterwards only the tail since the last live row."""
    today = today or dt.date.today()
    want = today - dt.timedelta(days=days)
    first, last, n = store.coverage(loc_id, "api")
    if n == 0 or first is None or dt.date.fromisoformat(first) > want + dt.timedelta(days=REFETCH_DAYS):
        return want
    return max(want, dt.date.fromisoformat(last) - dt.timedelta(days=REFETCH_DAYS))


def refresh_location(store: Store, loc_id: int, days: int = HISTORY_DAYS, progress=None) -> dict:
    """Bring a location's history up to date. The first refresh downloads `days` of history; later ones fetch only
    the new tail (plus a short overlap), and only rows whose values changed are rewritten. Falls back to demo data
    only if the location has no data at all and the network is unreachable. Returns a status dict:
    source ('api' | 'synthetic' | 'none'), rows (days downloaded), changed (rows new or revised), error."""
    loc = store.get_location(loc_id)
    if not loc:
        raise ValueError("Location not found")
    try:
        start = plan_refresh(store, loc_id, days)
        df = fetch_history(loc["lat"], loc["lon"], days, start=start, progress=progress)
    except Exception as exc:  # noqa: BLE001 - network, JSON, HTTP, anything
        have = store.list_readings(loc_id)
        if have.empty:
            demo = synthetic_history(loc["lat"], loc["lon"], days)
            n = store.upsert_readings(loc_id, demo, "synthetic")
            return {"source": "synthetic", "rows": n, "changed": n, "error": str(exc)}
        return {"source": "none", "rows": 0, "changed": 0, "error": str(exc)}
    store.clear_source(loc_id, "synthetic")
    if df.attrs.get("timezone"):
        store.set_timezone(loc_id, df.attrs["timezone"])
    changed = store.upsert_readings(loc_id, df, "api")
    return {"source": "api", "rows": len(df), "changed": changed, "error": None}

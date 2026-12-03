"""
Forecast log and live track record.

Every time the models are retrained on real data, the forecasts they make are written to the `forecasts` table (one row
per model, forecast day and variable, with the 80% band). Later, when the real weather for those days arrives, they are
scored against it. This is the honest test of the system: the back-test on the Models tab replays the past, but this
is "what did we say, and what then happened".

* log_forecasts(store, loc_id, analysis)   save the forecasts of an Analysis (re-running on the same day replaces them);
                                            the chance of a wet day goes in as the pseudo-variable "rain_prob"
* track_record(store, loc_id)               score everything that can be scored so far -> TrackRecord

Only real readings count as the truth (demo data is never scored), and the persistence baseline - "the weather stays
as it was on the day the forecast was made" - is scored on exactly the same days, so the comparison is fair.
The chance of rain is scored with the Brier score against "the usual wet-day share of the readings known at the time".
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .constants import ALL_MODELS, HORIZON, RAIN_MM, VARS
from .data import Store, _now

SCORE_VAR = "temp_mean"
RAIN_VAR = "rain_prob"      # logged next to the real variables: value = chance (0..1) that the day is wet (>= RAIN_MM)
BASELINE = "Persistence"


def _f(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return None if np.isnan(x) else x


def log_forecasts(store: Store, loc_id: int, analysis) -> int:
    """Save the forecasts of `analysis` (every model, every day, every variable). Returns rows written.

    A forecast is identified by (model, day it was made, day it is for, variable); logging again on the same day
    overwrites it, so retraining twice in a day doesn't count twice."""
    hist = analysis.history
    last = hist.index[-1]
    issued, stamp, recs = last.strftime("%Y-%m-%d"), _now(), []
    for model, fc in analysis.forecasts.items():
        for ts, row in fc.iterrows():
            h = (ts - last).days
            for v in (*VARS, RAIN_VAR):
                if v not in row.index:
                    continue
                recs.append((loc_id, model, issued, ts.strftime("%Y-%m-%d"), h, v, _f(row[v]),
                             _f(row.get(f"{v}_lo")), _f(row.get(f"{v}_hi")), stamp))
    with store._conn() as c:  # noqa: SLF001 - same package
        c.executemany(
            "INSERT INTO forecasts(location_id,model,issued_on,target_date,horizon,var,value,lo,hi,created_at) "
            "VALUES(?,?,?,?,?,?,?,?,?,?) "
            "ON CONFLICT(location_id,model,issued_on,target_date,var) DO UPDATE SET "
            "horizon=excluded.horizon,value=excluded.value,lo=excluded.lo,hi=excluded.hi,created_at=excluded.created_at",
            recs)
    return len(recs)


@dataclass
class TrackRecord:
    table: pd.DataFrame = field(default_factory=pd.DataFrame)   # mean abs error: rows Persistence + models, cols 1..7 + "All"
    counts: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))   # forecasts scored per horizon
    skill: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))    # % error cut vs persistence (models)
    coverage: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))  # share of days inside the 80% band
    rain_n: int = 0                   # wet-day forecasts already scored
    rain_brier: float = float("nan")  # Brier score of the chance of rain (lower is better) ...
    rain_brier_clim: float = float("nan")   # ... and of always saying the usual wet-day share
    rain_skill: float = float("nan")  # % better than that baseline
    rain_accuracy: float = float("nan")     # share of days where "50% or more" matched what happened
    n_issued: int = 0                 # forecast runs logged (one per day the models were trained)
    n_scored: int = 0                 # distinct (made on, for day) pairs already compared with reality
    first_issued: str | None = None
    next_score: str | None = None     # the first forecast day that real data has not reached yet


def _rain_scores(store: Store, loc_id: int) -> dict:
    """Score the logged wet-day probabilities. The probability is the same for every model, so each (made on, for day)
    pair counts once. The baseline is the share of wet days among the real readings up to the day it was made."""
    with store._conn() as c:  # noqa: SLF001
        fc = pd.read_sql_query("SELECT issued_on, target_date, value AS p FROM forecasts WHERE location_id=? AND var=?",
                               c, params=(loc_id, RAIN_VAR))
        act = pd.read_sql_query("SELECT date, precip FROM readings WHERE location_id=? AND source != 'synthetic' "
                                "AND precip IS NOT NULL ORDER BY date", c, params=(loc_id,))
    if fc.empty or act.empty:
        return {}
    fc = fc.drop_duplicates(["issued_on", "target_date"])
    wet = pd.Series((act["precip"] >= RAIN_MM).astype(float).to_numpy(), index=act["date"].to_numpy())
    wet = wet[~wet.index.duplicated()]
    usual = wet.expanding().mean()
    usual = usual.reindex(usual.index.union(fc["issued_on"].unique())).ffill()
    fc["y"] = fc["target_date"].map(wet)
    fc["usual"] = fc["issued_on"].map(usual)
    fc = fc.dropna(subset=["y", "p", "usual"])
    if fc.empty:
        return {}
    brier, base = float(((fc["p"] - fc["y"]) ** 2).mean()), float(((fc["usual"] - fc["y"]) ** 2).mean())
    return dict(rain_n=len(fc), rain_brier=brier, rain_brier_clim=base,
                rain_skill=(1 - brier / base) * 100 if base > 0 else float("nan"),
                rain_accuracy=float(((fc["p"] >= 0.5) == (fc["y"] > 0.5)).mean()))


def track_record(store: Store, loc_id: int, var: str = SCORE_VAR) -> TrackRecord:
    """Compare logged forecasts of `var` with the real readings that arrived since."""
    if var not in VARS:
        raise ValueError(f"unknown variable {var!r}")
    with store._conn() as c:  # noqa: SLF001
        fc = pd.read_sql_query(
            "SELECT model, issued_on, target_date, horizon, value, lo, hi FROM forecasts WHERE location_id=? AND var=?",
            c, params=(loc_id, var))
        act = pd.read_sql_query(
            f"SELECT date, {var} AS actual FROM readings WHERE location_id=? AND source != 'synthetic' AND {var} IS NOT NULL",
            c, params=(loc_id,))
    if fc.empty:
        return TrackRecord()
    actual = act.drop_duplicates("date").set_index("date")["actual"]
    fc["actual"] = fc["target_date"].map(actual)
    fc["origin"] = fc["issued_on"].map(actual)           # what persistence would have said
    latest = actual.index.max() if len(actual) else ""
    pending = fc[fc["actual"].isna() & (fc["target_date"] > latest)]
    out = TrackRecord(n_issued=int(fc["issued_on"].nunique()), first_issued=str(fc["issued_on"].min()),
                      next_score=str(pending["target_date"].min()) if len(pending) else None)
    for k, v in _rain_scores(store, loc_id).items():
        setattr(out, k, v)
    sc = fc.dropna(subset=["actual", "origin", "value"]).copy()
    if sc.empty:
        return out
    sc["ae"] = (sc["value"] - sc["actual"]).abs()
    cols = [*range(1, HORIZON + 1), "All"]
    models = [m for m in ALL_MODELS if m in set(sc["model"])] + sorted(set(sc["model"]) - set(ALL_MODELS))
    by_h = sc.groupby(["model", "horizon"])["ae"].mean().unstack().reindex(columns=range(1, HORIZON + 1))
    table = by_h.reindex(models)
    table["All"] = sc.groupby("model")["ae"].mean().reindex(models)
    pairs = sc.drop_duplicates(["issued_on", "target_date"])      # persistence is model-independent
    pers = (pairs["origin"] - pairs["actual"]).abs()
    base = pd.Series({**pairs.assign(p=pers).groupby("horizon")["p"].mean().to_dict(), "All": float(pers.mean())})
    out.table = pd.concat([pd.DataFrame([base.reindex(cols)], index=[BASELINE]), table.reindex(columns=cols)])
    out.skill = (1 - table["All"] / base["All"]) * 100 if base["All"] > 0 else pd.Series(np.nan, index=models)
    band = sc.dropna(subset=["lo", "hi"])
    out.coverage = ((band["actual"] >= band["lo"]) & (band["actual"] <= band["hi"])).groupby(band["model"]).mean().reindex(models)
    out.counts = pairs.groupby("horizon")["issued_on"].count().reindex(range(1, HORIZON + 1)).fillna(0).astype(int)
    out.n_scored = len(pairs)
    return out

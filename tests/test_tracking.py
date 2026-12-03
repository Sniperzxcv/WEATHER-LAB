"""
Forecast log + live track record (no GUI, no network):   python tests/test_tracking.py

Uses hand-made forecasts with known errors so every number can be checked exactly, plus one run of the real
models to confirm they log and score end to end.
"""
import datetime as dt
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from weatherlab import ALL_MODELS, HORIZON, VARS, Store, analyze, log_forecasts, synthetic_history, track_record  # noqa: E402

FAILS = []


def check(label, cond):
    print(("PASS " if cond else "FAIL ") + label, flush=True)
    if not cond:
        FAILS.append(label)


def fake_analysis(last: pd.Timestamp, errors: dict, base: float = 20.0, band: float = 1.0):
    """An Analysis stand-in: every model forecasts base+error for all variables, with a +-band 'interval'."""
    idx = pd.date_range(last + pd.Timedelta(days=1), periods=HORIZON)
    hist = pd.DataFrame({v: 1.0 for v in VARS}, index=pd.date_range(end=last, periods=30))
    fcs = {}
    for m, e in errors.items():
        f = pd.DataFrame({v: base + e for v in VARS}, index=idx)
        for v in VARS:
            f[f"{v}_lo"], f[f"{v}_hi"] = f[v] - band, f[v] + band
        fcs[m] = f
    return types.SimpleNamespace(history=hist, forecasts=fcs)


def run():
    tmp = Path(tempfile.mkdtemp())
    s = Store(tmp / "t.db")
    lid = s.list_locations()[0]["id"]
    today = pd.Timestamp(dt.date.today())

    # nothing logged yet
    tr = track_record(s, lid)
    check("empty log -> empty record", tr.n_issued == 0 and tr.n_scored == 0 and tr.table.empty)

    # --- forecasts made 3 days ago, truth known for the 3 days since ------------------------------------------ #
    made = today - pd.Timedelta(days=4)                       # last observed day when the forecast was made
    truth = {made + pd.Timedelta(days=i): 20.0 + i for i in range(0, 4)}   # observed made, +1, +2, +3 (rising 1°C/day)
    s.upsert_readings(lid, pd.DataFrame({"date": [d.strftime("%Y-%m-%d") for d in truth],
                                         "temp_mean": list(truth.values())}), "api")
    errors = {"Ridge": 0.0, "Random Forest": 2.0, "Gradient Boosting": -1.0, "Ensemble": 0.5}
    n = log_forecasts(s, lid, fake_analysis(made, errors, base=20.0))
    check(f"rows logged = models x days x variables ({n})", n == len(errors) * HORIZON * len(VARS))
    check("logging again replaces, never duplicates", log_forecasts(s, lid, fake_analysis(made, errors)) == n and
          s.coverage(lid)[2] == 4 and len(s.list_readings(lid)) == 4)
    with s._conn() as c:
        check("log holds exactly one copy", c.execute("SELECT COUNT(*) FROM forecasts").fetchone()[0] == n)

    tr = track_record(s, lid)
    # forecast for day +h is 20 + e (flat); truth for day +h is 20 + h  ->  error = e - h
    check("3 of 7 forecast days have been scored", tr.n_scored == 3 and list(tr.counts[:3]) == [1, 1, 1] and tr.counts[4] == 0)
    exp_ridge = {1: 1.0, 2: 2.0, 3: 3.0}
    check("Ridge error per horizon is exact", all(abs(tr.table.loc["Ridge", h] - e) < 1e-9 for h, e in exp_ridge.items()))
    check("Random Forest (+2) error is exact", abs(tr.table.loc["Random Forest", 1] - 1.0) < 1e-9 and abs(tr.table.loc["Random Forest", 3] - 1.0) < 1e-9)
    check("overall MAE is the mean of the scored days", abs(tr.table.loc["Ridge", "All"] - 2.0) < 1e-9)
    # persistence says "stays at 20": error = h  -> 1,2,3
    check("persistence baseline scored on the same days", abs(tr.table.loc["Persistence", 2] - 2.0) < 1e-9 and abs(tr.table.loc["Persistence", "All"] - 2.0) < 1e-9)
    check("skill = error cut vs persistence", abs(tr.skill["Ridge"] - 0.0) < 1e-9 and tr.skill["Random Forest"] > 0)
    # band is +-1: Ridge errors 1,2,3 -> only day 1 inside (|e|<=1); RF errors -1,0,1 -> all inside
    check("80% band hit-rate", abs(tr.coverage["Ridge"] - 1 / 3) < 1e-9 and abs(tr.coverage["Random Forest"] - 1.0) < 1e-9)
    check("next forecast day to be scored is known", tr.next_score == (made + pd.Timedelta(days=4)).strftime("%Y-%m-%d"))
    check("one run logged", tr.n_issued == 1 and tr.first_issued == made.strftime("%Y-%m-%d"))

    # --- a second run made later is added, then real data for its days arrives --------------------------------- #
    made2 = today - pd.Timedelta(days=2)
    log_forecasts(s, lid, fake_analysis(made2, {m: 0.0 for m in errors}, base=22.0))
    s.upsert_readings(lid, pd.DataFrame({"date": [(today - pd.Timedelta(days=1)).strftime("%Y-%m-%d")], "temp_mean": [21.0]}), "api")
    tr2 = track_record(s, lid)
    check("second run adds to the record", tr2.n_issued == 2 and tr2.n_scored > tr.n_scored)

    # --- demo data is never used as the truth ------------------------------------------------------------------ #
    s2 = Store(tmp / "demo.db")
    lid2 = s2.list_locations()[0]["id"]
    demo = synthetic_history(8, 124, 40)
    s2.upsert_readings(lid2, demo, "synthetic")
    last = pd.Timestamp(demo["date"].iloc[-10])
    log_forecasts(s2, lid2, fake_analysis(last, errors))
    t3 = track_record(s2, lid2)
    check("demo readings are not scored", t3.n_scored == 0 and t3.n_issued == 1)

    # --- deleting a location removes its log ----------------------------------------------------------------- #
    s.delete_location(lid)
    with s._conn() as c:
        check("deleting a location deletes its forecasts", c.execute("SELECT COUNT(*) FROM forecasts").fetchone()[0] == 0)

    # --- bad variable name -------------------------------------------------------------------------------------- #
    try:
        track_record(s, lid, "temp_mean; DROP TABLE readings")
        check("unknown variable rejected", False)
    except ValueError:
        check("unknown variable rejected", True)

    # --- real models, end to end ------------------------------------------------------------------------------- #
    s3 = Store(tmp / "real.db")
    lid3 = s3.list_locations()[0]["id"]
    full = synthetic_history(8, 124, 230)
    s3.upsert_readings(lid3, full, "api")                      # pretend these are real observations
    res = analyze(full.iloc[:-5].copy())                       # models only see up to 5 days ago
    log_forecasts(s3, lid3, res)
    rec = track_record(s3, lid3)
    check("real models: 5 days of the 7-day forecast are scored", rec.n_scored == 5)
    check("real models: every model has a score and a band hit-rate",
          all(m in rec.table.index and np.isfinite(rec.table.loc[m, "All"]) and 0 <= rec.coverage[m] <= 1 for m in ALL_MODELS))
    print("   live MAE (°C):", rec.table["All"].round(2).to_dict())

    print("\nFAILED:" if FAILS else "\nALL PASSED", FAILS or "")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    run()

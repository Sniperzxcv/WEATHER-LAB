"""
Calibrated 80% ranges and the chance of rain (no GUI, no network):   python tests/test_calibration.py

Part 1 checks the building blocks with exactly known answers (conformal quantile, Platt scaling, range limits).
Part 2 runs the real pipeline on demo data and checks that the ranges hold ~80% of unseen days and that the forecast
frames are physically sane. Part 3 builds weather whose noise is much larger in half the year and checks that the new
ranges are right in *both* seasons while the old fixed ones are too wide in one and too narrow in the other.
Part 4 makes rain predictable and checks the probability beats "the usual share" and is honest. Part 5 covers the
edge cases (a single split, a place where it never rains). Part 6 logs and scores the chance of rain with exact numbers.
"""
import datetime as dt
import sys
import tempfile
import types
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from weatherlab import ALL_MODELS, BAND, HORIZON, ONE_SIDED, RAIN_MM, VARS, Store, analyze, build_insights, log_forecasts, synthetic_history, track_record  # noqa: E402
from weatherlab import forecasting as F  # noqa: E402

FAILS = []


def check(label, cond):
    print(("PASS " if cond else "FAIL ") + label, flush=True)
    if not cond:
        FAILS.append(label)


def noisy_seasons(raw: pd.DataFrame, sd: float = 4.0, seed: int = 5) -> pd.DataFrame:
    """Demo weather whose temperature noise is `sd` degrees in May-Oct and none in Nov-Apr: a spread that depends on
    the time of year, which the models can see (they get the season as an input)."""
    r = raw.copy()
    month = pd.to_datetime(r["date"]).dt.month
    noise = np.random.default_rng(seed).normal(0, 1, len(r)) * np.where((month >= 5) & (month <= 10), sd, 0.0)
    for c in ("temp_max", "temp_min", "temp_mean"):
        r[c] = r[c] + noise
    return r


def part1_building_blocks():
    print("\n-- building blocks")
    check("conformal quantile: 10 scores, 80% -> the 9th smallest", F._conformal_q(np.arange(1.0, 11.0)) == 9.0)
    check("conformal quantile: tiny samples never index past the end", F._conformal_q(np.array([5.0])) == 5.0 and F._conformal_q(np.array([])) == 0.0)
    check("conformal quantile ignores NaN", F._conformal_q(np.array([np.nan, 1.0, 2.0, 3.0, 4.0])) == 4.0)
    rng = np.random.default_rng(0)
    q = F._conformal_q(rng.normal(size=500))
    fresh = rng.normal(size=100_000)
    check(f"conformal: a fresh sample lands under the cut-off ~{BAND:.0%} of the time ({np.mean(fresh <= q):.3f})", abs(np.mean(fresh <= q) - BAND) < 0.025)

    lo, hi = F._limit_band("humidity", np.array([-5.0, 90.0]), np.array([104.0, 110.0]), np.array([50.0, 95.0]))
    check("humidity range stays within 0-100", lo.min() >= 0 and hi.max() <= 100)
    lo, hi = F._limit_band("precip", np.array([-2.0]), np.array([1.0]), np.array([3.0]))
    check("rain range is never below 0 and always contains the forecast", lo[0] == 0 and hi[0] == 3.0)
    lo, hi = F._edges("precip", np.array([2.0, 0.1]), np.array([0.0, 0.0]), np.array([1.0, 4.0]))
    check("rain edges: 0 up to the quantile amount, stretched to the forecast", list(lo) == [0, 0] and list(hi) == [2.0, 4.0])
    lo, hi = F._edges("temp_mean", np.array([20.0]), np.array([-1.5]), np.array([2.5]))
    check("other edges are offsets around the point forecast", lo[0] == 18.5 and hi[0] == 22.5)

    rng = np.random.default_rng(1)
    raw = rng.uniform(0.05, 0.95, 4000)
    wet = rng.random(4000) < (raw * 0.5 + 0.25)             # a model that is wildly over-confident: says 5-95%, truth is 25-75%
    pl = F._Platt(raw, wet)
    check("Platt scaling pulls over-confident probabilities back to the truth",
          abs(pl(np.array([0.9]))[0] - 0.7) < 0.06 and abs(pl(np.array([0.1]))[0] - 0.3) < 0.06 and pl.lr is not None)
    check("Platt scaling is the identity with one class or too few days",
          np.allclose(F._Platt(raw[:100], np.zeros(100))(np.array([0.3])), 0.3) and np.allclose(F._Platt(raw[:20], wet[:20])(np.array([0.3])), 0.3))
    X = pd.DataFrame(rng.normal(size=(200, 4)))
    check("rain model for a place that is never wet says ~0 instead of crashing", np.allclose(F._Rain().fit(X, pd.Series(np.zeros(200))).predict(X), 0.0))


def part2_pipeline():
    print("\n-- real pipeline on 3 years of demo data")
    raw = synthetic_history(8.4542, 124.6319, 365 * 3)
    a = analyze(raw)
    cal, rain = a.calibration, a.rain
    check("analysis carries a calibration and a rain report", cal is not None and rain is not None)
    ok = True
    for m in ALL_MODELS:
        fc = a.forecasts[m]
        for v in VARS:
            lo, hi, pt = fc[f"{v}_lo"], fc[f"{v}_hi"], fc[v]
            ok &= bool(((lo <= pt + 1e-9) & (pt <= hi + 1e-9)).all()) and bool(np.isfinite(lo).all() and np.isfinite(hi).all())
        ok &= bool((fc["precip_lo"] == 0).all() and (fc["wind_lo"] >= 0).all() and fc["humidity_lo"].min() >= 0 and fc["humidity_hi"].max() <= 100)
        ok &= bool(fc["rain_prob"].between(0, 1).all()) and len(fc) == HORIZON
    check("every model: lo <= forecast <= hi, finite, within physical limits, chance of rain in 0..1", ok)
    check("the chance of rain is one number per day, shared by all models",
          all(np.allclose(a.forecasts[m]["rain_prob"], a.forecasts["Ensemble"]["rain_prob"]) for m in ALL_MODELS))

    new, old = cal.coverage, cal.coverage_old
    check(f"coverage target is {BAND:.0%}", cal.target == BAND)
    check("calibrated ranges hold 80% +-4 points on unseen days, every model and variable",
          bool(((new - BAND).abs() <= 0.04).all(axis=None)))
    check(f"... including rainfall (old fixed range over-covered at {old.loc['Ridge', 'precip']:.0%}, now {new.loc['Ridge', 'precip']:.0%})",
          abs(new.loc["Ridge", "precip"] - BAND) <= 0.04 and old.loc["Ridge", "precip"] > BAND + 0.07)
    check("rain range is narrower than the old symmetric one at the same honesty", cal.width.loc["Ridge", "precip"] < cal.width_old.loc["Ridge", "precip"])
    worst = float(((cal.width / cal.width_old - 1)[[v for v in VARS if v not in ONE_SIDED]]).max(axis=None))
    check(f"on homoscedastic demo data the other ranges are about as wide as before (worst {worst * 100:+.1f}%)", worst < 0.08)

    check("rain report: probabilities are honest on average", abs(rain.reliability["predicted"].mul(rain.reliability["n"]).sum() / rain.n - rain.base_rate) < 0.03)
    check("rain Brier is not worse than 'wet if wet today'", rain.brier < rain.brier_persist)
    check("rain report covers every horizon", list(rain.by_horizon.index) == list(range(1, HORIZON + 1)))
    ins = dict(build_insights(a.history, a.forecasts[a.best]))
    txt = " ".join(d for k, d in ins.items() if "rain" in k.lower())
    check("insights quote the chance of rain", "wet days" in txt and "%" in txt)
    fc = a.forecasts[a.best].drop(columns=["rain_prob"])
    check("insights still work for a forecast frame without a rain chance", len(build_insights(a.history, fc)) == 5)


def lofo_by_season(df: pd.DataFrame, h: int = 1):
    """Leave-one-fold-out coverage of the new and the old range for mean temperature, split by season."""
    edges = F.fold_edges(len(df))
    z = NormalDist().inv_cdf(0.5 + BAND / 2)
    rows = []
    for k in range(len(edges) - 1):
        idx, _cur, hp, unc = F._backtest_fold(df, edges[k], edges[k + 1], h, True, ("Ridge",))
        y = df["temp_mean"].shift(-h).loc[idx].to_numpy()
        p = hp["Ridge"]["temp_mean"].to_numpy()
        lo0, hi0 = F._edges("temp_mean", p, unc["qlo"]["temp_mean"].to_numpy(), unc["qhi"]["temp_mean"].to_numpy())
        rows.append(pd.DataFrame(dict(g=k, y=y, p=p, lo0=lo0, hi0=hi0, noisy=((idx + pd.Timedelta(days=h)).month >= 5) & ((idx + pd.Timedelta(days=h)).month <= 10))))
    d = pd.concat(rows, ignore_index=True)
    d["score"] = np.maximum(d["lo0"] - d["y"], d["y"] - d["hi0"])
    d["new"] = False
    d["old"] = False
    for g in d["g"].unique():
        te, tr = d["g"] == g, d["g"] != g
        q = F._conformal_q(d.loc[tr, "score"].to_numpy())
        d.loc[te, "new"] = (d.loc[te, "y"] >= d.loc[te, "lo0"] - q) & (d.loc[te, "y"] <= d.loc[te, "hi0"] + q)
        hw = z * np.sqrt(np.mean((d.loc[tr, "p"] - d.loc[tr, "y"]) ** 2))
        d.loc[te, "old"] = (d.loc[te, "y"] - d.loc[te, "p"]).abs() <= hw
    return d.groupby("noisy")[["new", "old"]].mean().astype(float), d["noisy"].value_counts()


def part3_heteroscedastic():
    print("\n-- temperature noise that depends on the season")
    raw = noisy_seasons(synthetic_history(8.4542, 124.6319, 365 * 3))
    cov, n = lofo_by_season(F.prepare(raw))
    print("   coverage by season (False = quiet Nov-Apr, True = noisy May-Oct):\n" + cov.round(3).to_string(), "\n   days:", n.to_dict())
    check("both seasons are present in the test periods with enough days", bool((n > 60).all()) and len(n) == 2)
    dev_new, dev_old = (cov["new"] - BAND).abs().max(), (cov["old"] - BAND).abs().max()
    check(f"old fixed range is miscalibrated by season (too wide when quiet {cov.loc[False, 'old']:.0%}, too narrow when noisy {cov.loc[True, 'old']:.0%})",
          cov.loc[False, "old"] > 0.9 and cov.loc[True, "old"] < 0.72)
    check(f"new range is right in both seasons ({cov.loc[False, 'new']:.0%} quiet, {cov.loc[True, 'new']:.0%} noisy)", dev_new < 0.08)
    check("... and far closer to the target than the old range", dev_new < dev_old / 2)
    a = analyze(raw)
    c = a.calibration
    check(f"interval score of mean temperature beats the old range ({c.score.loc['Ridge', 'temp_mean']:.2f} vs {c.score_old.loc['Ridge', 'temp_mean']:.2f})",
          c.score.loc["Ridge", "temp_mean"] < c.score_old.loc["Ridge", "temp_mean"])
    check("pooled coverage is still ~80%", abs(c.coverage.loc["Ridge", "temp_mean"] - BAND) < 0.04)


def part4_predictable_rain():
    print("\n-- rain that can be predicted")
    raw = synthetic_history(8.4542, 124.6319, 600).copy()
    hum = raw["humidity"].to_numpy()
    thr = np.quantile(hum, 0.7)
    wet_next = np.r_[False, hum[:-1] >= thr]                 # tomorrow is wet exactly when today is very humid
    raw["precip"] = np.where(wet_next, 6.0, 0.0)
    a = analyze(raw)
    r = a.rain
    h1 = r.by_horizon.loc[1]
    check(f"day-ahead Brier ({h1['brier']:.3f}) is less than half of 'always the usual share' ({h1['clim']:.3f})", h1["brier"] < 0.5 * h1["clim"])
    check(f"overall skill over the usual share is clearly positive ({r.skill:+.0f}%)", r.skill > 15)
    big = r.reliability[r.reliability["n"] >= 100]
    gap = float((big["predicted"] - big["observed"]).abs().mul(big["n"]).sum() / big["n"].sum())
    check(f"probabilities are honest: stated vs observed frequency differ by {gap:.3f} on average", gap < 0.08)
    p = a.forecasts["Ensemble"]["rain_prob"]
    last_hum = float(a.history["humidity"].iloc[-1])
    check(f"tomorrow's chance follows the cause (humidity today {last_hum:.0f} vs wet threshold {thr:.0f} -> {p.iloc[0]:.2f})",
          (p.iloc[0] > 0.7) if last_hum >= thr else (p.iloc[0] < 0.3))
    check(f"right on {r.accuracy:.0%} of days at the 50% line, better than 'wet if wet today' ({1 - r.brier_persist:.0%})",
          r.accuracy > 1 - r.brier_persist)


def part5_edge_cases():
    print("\n-- edge cases")
    raw = synthetic_history(8.4542, 124.6319, 150)
    a = analyze(raw)
    check("short history: one split, calibrated on one half and checked on the other", a.n_folds == 1 and a.calibration is not None and a.calibration.n > 15)
    check(f"... coverage is plausible, not exact, on so few days ({a.calibration.coverage.loc['Ridge', 'temp_mean']:.0%})",
          0.5 <= a.calibration.coverage.loc["Ridge", "temp_mean"] <= 1.0)
    check("... and everything is finite and ordered", all(np.isfinite(a.forecasts[m][[f"{v}_lo" for v in VARS] + [f"{v}_hi" for v in VARS] + ["rain_prob"]]).all(axis=None) for m in ALL_MODELS))
    dry = raw.copy()
    dry["precip"] = 0.0
    b = analyze(dry)
    fc = b.forecasts["Ensemble"]
    check("a place where it never rains: chance ~0, no negative or missing rain range, rain range covers everything",
          bool((fc["rain_prob"] < 0.05).all() and (fc["precip_hi"] >= 0).all() and (fc["precip_lo"] == 0).all())
          and b.calibration.coverage.loc["Ensemble", "precip"] == 1.0)
    check("... and the rain report does not crash or invent skill", b.rain.brier < 0.01 and np.isfinite(b.rain.brier_clim))
    wet = raw.copy()
    wet["precip"] = 8.0
    c = analyze(wet)
    check("a place where it always rains: chance ~1", bool((c.forecasts["Ensemble"]["rain_prob"] > 0.9).all()))


def fake_analysis(last: pd.Timestamp, probs: list, models=("Ridge", "Ensemble")):
    idx = pd.date_range(last + pd.Timedelta(days=1), periods=HORIZON)
    hist = pd.DataFrame({v: 1.0 for v in VARS}, index=pd.date_range(end=last, periods=30))
    fcs = {}
    for m in models:
        f = pd.DataFrame({v: 20.0 for v in VARS}, index=idx)
        for v in VARS:
            f[f"{v}_lo"], f[f"{v}_hi"] = f[v] - 1, f[v] + 1
        f["rain_prob"] = probs + [0.5] * (HORIZON - len(probs))
        fcs[m] = f
    return types.SimpleNamespace(history=hist, forecasts=fcs)


def part6_tracking():
    print("\n-- logging and scoring the chance of rain")
    s = Store(Path(tempfile.mkdtemp()) / "t.db")
    lid = s.list_locations()[0]["id"]
    made = pd.Timestamp(dt.date.today()) - pd.Timedelta(days=4)
    days = [made + pd.Timedelta(days=i) for i in range(-3, 4)]
    # 4 readings up to the day the forecast was made (2 wet of 4 -> "usual" 50%), then 3 days of what happened
    precip = [5.0, 0.0, 0.2, 3.0, 5.0, 0.0, 2.0]          # wet = >= 1 mm: 1, 0, 0, 1 | 1, 0, 1
    s.upsert_readings(lid, pd.DataFrame({"date": [d.strftime("%Y-%m-%d") for d in days], "precip": precip, "temp_mean": 25.0}), "api")
    probs = [0.8, 0.3, 0.6]
    n = log_forecasts(s, lid, fake_analysis(made, probs))
    check(f"the chance of rain is logged next to the variables ({n} rows)", n == 2 * HORIZON * (len(VARS) + 1))
    with s._conn() as c:
        got = c.execute("SELECT COUNT(*) FROM forecasts WHERE var='rain_prob'").fetchone()[0]
    check("... once per model and day", got == 2 * HORIZON)
    check("logging again replaces, never duplicates", log_forecasts(s, lid, fake_analysis(made, probs)) == n)
    tr = track_record(s, lid)
    # Brier: ((.8-1)^2 + (.3-0)^2 + (.6-1)^2)/3 ; usual share 0.5 -> ((.5-1)^2 + (.5-0)^2 + (.5-1)^2)/3 = 0.25
    exp = ((0.2 ** 2) + (0.3 ** 2) + (0.4 ** 2)) / 3
    check("3 forecast days scored once each, not once per model", tr.rain_n == 3)
    check(f"Brier score is exact ({tr.rain_brier:.5f} vs {exp:.5f})", abs(tr.rain_brier - exp) < 1e-9)
    check("baseline is the wet-day share known on the day it was made", abs(tr.rain_brier_clim - 0.25) < 1e-9)
    check(f"skill = Brier cut vs baseline ({tr.rain_skill:.1f}%)", abs(tr.rain_skill - (1 - exp / 0.25) * 100) < 1e-6)
    check("accuracy at the 50% line", tr.rain_accuracy == 1.0)

    s2 = Store(Path(tempfile.mkdtemp()) / "t2.db")
    lid2 = s2.list_locations()[0]["id"]
    s2.upsert_readings(lid2, pd.DataFrame({"date": [d.strftime("%Y-%m-%d") for d in days], "precip": precip, "temp_mean": 25.0}), "synthetic")
    log_forecasts(s2, lid2, fake_analysis(made, probs))
    check("demo data is never scored", track_record(s2, lid2).rain_n == 0)
    check("nothing logged -> nothing scored", track_record(Store(Path(tempfile.mkdtemp()) / "t3.db"), 1).rain_n == 0)


if __name__ == "__main__":
    part1_building_blocks()
    part2_pipeline()
    part3_heteroscedastic()
    part4_predictable_rain()
    part5_edge_cases()
    part6_tracking()
    print("\nFAILS:", FAILS or "none")
    sys.exit(1 if FAILS else 0)

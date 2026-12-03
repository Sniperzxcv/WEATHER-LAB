"""
Seasonal-normal (climatology) features, no GUI:   python tests/test_features.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from weatherlab import LABELS, VARS, Climatology, analyze, make_features, synthetic_history  # noqa: E402

FAILS = []


def check(label, cond):
    print(("PASS " if cond else "FAIL ") + label, flush=True)
    if not cond:
        FAILS.append(label)


def seasonal_frame(days, seed=3, noise=0.8):
    """A known annual cycle (peak mid-year, amplitude 4) plus AR(1) noise, in every variable."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2022-01-01", periods=days)
    t = 2 * np.pi * idx.day_of_year.to_numpy() / 365.25
    truth = 4 * np.sin(t - 1.2) + 0.8 * np.cos(2 * t)
    e = np.zeros(days)
    for i in range(1, days):
        e[i] = 0.7 * e[i - 1] + rng.normal(0, noise)
    df = pd.DataFrame({v: 20 + truth + e + i for i, v in enumerate(VARS)}, index=idx)
    return df, truth


def run():
    # --- the curve ------------------------------------------------------------------------------------- #
    df, truth = seasonal_frame(3 * 365)
    c = Climatology.fit(df)
    fit = c.at(df.index)["temp_mean"].to_numpy() - 20 - VARS.index("temp_mean")
    check("recovers a known seasonal cycle (RMSE < 0.35 on 3 years)", np.sqrt(np.mean((fit - truth) ** 2)) < 0.35)
    fut = pd.date_range(df.index[-1] + pd.Timedelta(days=1), periods=400)
    ft = c.at(fut)["temp_mean"].to_numpy() - 20 - VARS.index("temp_mean")
    t = 2 * np.pi * fut.day_of_year.to_numpy() / 365.25
    check("extrapolates the cycle into the future", np.sqrt(np.mean((ft - (4 * np.sin(t - 1.2) + 0.8 * np.cos(2 * t))) ** 2)) < 0.4)
    short, _ = seasonal_frame(200)
    cs = Climatology.fit(short)
    check("under ~10 months: just the mean (no invented seasonal shape)", cs.k == 0 and cs.at(short.index)["temp_mean"].nunique() == 1)
    check("climatology is a plain object (picklable for worker processes)", __import__("pickle").loads(__import__("pickle").dumps(c)).k == c.k)

    # --- the features ------------------------------------------------------------------------------------ #
    X = make_features(df, 3)
    X0 = make_features(df, 3, False)
    new = [col for col in X.columns if col not in X0.columns]
    check("3 new features per variable", len(new) == 3 * len(VARS) and all(col.split("|")[1] in ("anomaly", "anomaly 7d", "season shift") for col in new))
    check("clim=False reproduces the original feature set", X0.shape[1] == X.shape[1] - 3 * len(VARS))
    check("anomalies average ~0 on the data the normal was fitted to", abs(X["temp_mean|anomaly"].mean()) < 0.05)
    exp = c.at(df.index + pd.Timedelta(days=3))["temp_mean"].to_numpy() - c.at(df.index)["temp_mean"].to_numpy()
    check("season shift = normal(t+h) - normal(t), exactly", np.allclose(make_features(df, 3, c)["temp_mean|season shift"].to_numpy(), exp))
    check("season shift grows with the horizon", make_features(df, 7, c)["temp_mean|season shift"].abs().mean() > make_features(df, 1, c)["temp_mean|season shift"].abs().mean())

    # --- causality: a feature row only uses the past (with the normal held fixed) ------------------------------ #
    t0 = 500
    other = df.copy()
    other.iloc[t0 + 1:] = other.iloc[t0 + 1:] * 5 - 30
    a, b = make_features(df, 2, c).iloc[t0], make_features(other, 2, c).iloc[t0]
    check("row t does not change when the future changes", np.allclose(a.to_numpy(float), b.to_numpy(float), equal_nan=True))

    # --- end to end ----------------------------------------------------------------------------------------- #
    raw = synthetic_history(8.45, 124.63, 300)
    res = analyze(raw)
    off = analyze(raw, climatology=False)
    check("analyze records which feature set was used", res.climatology and not off.climatology)
    okg = set(LABELS.values()) | {"Season"}
    check("importances are still grouped by variable", set(res.importances.index) <= okg and set(off.importances.index) <= okg)
    check("both runs produce a complete 7-day forecast", len(res.forecasts[res.best]) == 7 and len(off.forecasts[off.best]) == 7)
    check("the feature set matters (results differ)", not np.allclose(res.scores.to_numpy(float), off.scores.to_numpy(float)))
    print("   Avg MAE with / without seasonal-normal features:")
    print("  ", {m: (round(res.scores.loc[m, "Avg MAE"], 3), round(off.scores.loc[m, "Avg MAE"], 3)) for m in res.scores.index})

    print("\nFAILED:" if FAILS else "\nALL PASSED", FAILS or "")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    run()

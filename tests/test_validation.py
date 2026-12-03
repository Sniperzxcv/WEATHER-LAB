"""
Walk-forward validation (no GUI, no network):   python tests/test_validation.py

* the folds tile the test period exactly, and short histories fall back to a single split
* no leakage: changing the weather *after* a fold's training cut-off cannot change that fold's first forecast
* the pooled numbers match an independent recomputation, and per-fold numbers are consistent with them
* the "better than baseline" rule needs the majority of folds, not one lucky stretch
* the serial fallback (no multiprocessing) gives the same answer as the parallel run
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import weatherlab.forecasting as F  # noqa: E402
from weatherlab import MODEL_NAMES, VARS, analyze, prepare, synthetic_history  # noqa: E402

FAILS = []


def check(label, cond):
    print(("PASS " if cond else "FAIL ") + label, flush=True)
    if not cond:
        FAILS.append(label)


def run():
    # --- fold geometry ------------------------------------------------------------------------------------- #
    check("short history (150 days) -> one 78/22 split", F.fold_edges(150) == [117, 150])
    check("199 days is still one split, 200 days is walk-forward", len(F.fold_edges(199)) == 2 and len(F.fold_edges(200)) == 5)
    e = F.fold_edges(365)
    check("365 days -> 4 folds starting at 60%", len(e) == 5 and e[0] == 219 and e[-1] == 365 and all(b > a for a, b in zip(e, e[1:])))
    check("every fold has at least 30 test days", min(b - a for a, b in zip(e, e[1:])) >= 30)
    e5 = F.fold_edges(1825)
    check("5 years -> folds of ~half a year", e5[0] == 1095 and all(170 <= b - a <= 190 for a, b in zip(e5, e5[1:])))

    # --- no leakage ----------------------------------------------------------------------------------------- #
    df = prepare(synthetic_history(8.45, 124.63, 300))
    cut, stop, h = 200, 240, 2
    seen = []
    real_fit = F._fit_h
    F._fit_h = lambda kind, d, hh, n_jobs=-1, clim=None: (seen.append(d.index[-1]), real_fit(kind, d, hh, n_jobs, clim))[1]
    try:
        idx, cur, hp, _ = F._backtest_fold(df, cut, stop, h)
    finally:
        F._fit_h = real_fit
    check("training stops on the first origin's day", set(seen) == {df.index[cut - 1]} and idx[0] == df.index[cut - 1])
    check("origins run to the day before the next fold", idx[-1] == df.index[stop - 2] and len(idx) == stop - cut)
    future = df.copy()
    future.iloc[cut:] = future.iloc[cut:] * 3 + 50                         # a very different future
    idx2, _, hp2, _ = F._backtest_fold(future, cut, stop, h)
    same = all(np.allclose(hp[k].iloc[0].to_numpy(), hp2[k].iloc[0].to_numpy(), equal_nan=True) for k in hp)
    check("changing the future does not change the fold's first forecast (seasonal normal included)", same)
    check("(sanity) later forecasts in the fold do react to the new data",
          not np.allclose(hp["Ridge"].iloc[-1].to_numpy(), hp2["Ridge"].iloc[-1].to_numpy()))

    # --- pooled numbers are what an independent calculation says --------------------------------------------- #
    raw = synthetic_history(8.45, 124.63, 300)
    a = analyze(raw)
    d = a.history
    edges = F.fold_edges(len(d))
    check("4 folds on 300 days", a.n_folds == 4 and len(a.fold_ranges) == 4 and list(a.fold_mae.index) == [1, 2, 3, 4])
    check("test origins = everything after the first cut", a.n_origins == len(d) - edges[0])
    check("1-day holdout is consecutive days with no gaps or repeats", (a.holdout.index.to_series().diff().dropna() == pd.Timedelta(days=1)).all())
    check("fold ranges tile the test period",
          all(a.fold_ranges[k + 1][0] == a.fold_ranges[k][1] + pd.Timedelta(days=1) for k in range(3)) and a.fold_ranges[0][0] == a.holdout_start)
    t = d["temp_mean"]
    pers = (t.shift(-1) - t).iloc[edges[0] - 1:len(d) - 1].abs().mean()
    check("persistence MAE(1d) matches an independent recomputation", abs(a.mae["Persistence"].loc[1, "temp_mean"] - pers) < 1e-9)
    hold_err = (a.holdout["actual"] - a.holdout["Ridge"]).abs().mean()
    check("Ridge 1-day MAE equals the error of its pooled holdout predictions", abs(a.mae["Ridge"].loc[1, "temp_mean"] - hold_err) < 1e-9)
    check("per-fold errors are finite and positive", np.isfinite(a.fold_mae.to_numpy()).all() and (a.fold_mae > 0).all().all())
    lo, hi = a.fold_mae.min().min(), a.fold_mae.max().max()
    check("pooled average error lies within the range of the per-fold errors",
          all(a.fold_mae[m].min() - 1e-9 <= a.scores.loc[m, "Avg MAE"] <= a.fold_mae[m].max() + 1e-9 for m in ["Persistence", *MODEL_NAMES]) and lo > 0 and hi < 50)
    short = analyze(synthetic_history(8.45, 124.63, 150))
    check("150 days: single fold, still a full result", short.n_folds == 1 and len(short.fold_ranges) == 1 and short.n_origins > 20)

    # --- the baseline rule ---------------------------------------------------------------------------------------- #
    check("rule: better overall and in half the folds -> counts", F.beats_baseline(5, [10, -3, -2, 8]))
    check("rule: one lucky fold is not enough", not F.beats_baseline(5, [30, -3, -2, -1]))
    check("rule: negative overall never counts", not F.beats_baseline(-1, [5, 5, 5, 5]))
    check("rule: single fold falls back to the overall skill", F.beats_baseline(2, [2]) and not F.beats_baseline(-2, [-2]))

    # --- serial fallback gives the same numbers --------------------------------------------------------------------- #
    real = F.Parallel

    def broken(*args, **kw):
        raise RuntimeError("no multiprocessing here")
    F.Parallel = broken
    try:
        b = analyze(raw)
    finally:
        F.Parallel = real
    check("serial fallback: same scores", np.allclose(a.scores.to_numpy(float), b.scores.to_numpy(float)))
    check("serial fallback: same forecast", all(np.allclose(a.forecasts[m][VARS].to_numpy(), b.forecasts[m][VARS].to_numpy()) for m in a.forecasts))

    print("\nFAILED:" if FAILS else "\nALL PASSED", FAILS or "")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    run()

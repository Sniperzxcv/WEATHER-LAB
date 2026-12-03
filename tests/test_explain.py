"""
Optional LightGBM + "why this forecast" explanations (no GUI):   python tests/test_explain.py

The explanation is only worth showing if it is exact, so the tests check that the pieces add up to the model's own
prediction - for the linear model, for LightGBM (TreeSHAP) and end to end through analyze() - and that the app still
works, with Ridge as the explainer, when LightGBM isn't installed.
"""
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import weatherlab.forecasting as F  # noqa: E402
from weatherlab import ALL_MODELS, DIRECT_VARS, ENSEMBLE, LABELS, MODEL_NAMES, VARS, analyze, prepare, synthetic_history  # noqa: E402
from weatherlab.constants import EXPLAINER  # noqa: E402

FAILS = []


def check(label, cond):
    print(("PASS " if cond else "FAIL ") + label, flush=True)
    if not cond:
        FAILS.append(label)


def exact(kind, df, h=1):
    X, Y = F.make_features(df, h), F._targets(df, h)
    ok = X.notna().all(axis=1) & Y.notna().all(axis=1)
    m = F._Reg(kind, n_jobs=1).fit(X[ok], Y[ok])
    row = X[ok].iloc[[-1]]
    contrib, base = m.contributions(row)
    direct = m.model.predict(row.to_numpy()) * m.sd + m.mu          # the model's own answer, in target units
    return np.allclose(base + contrib.sum(axis=1), direct[0], atol=1e-6), contrib.shape == (len(VARS), X.shape[1])


def run():
    df = prepare(synthetic_history(8.45, 124.63, 300))

    ok, shape = exact("Ridge", df)
    check("Ridge: base + contributions = the model's prediction, for every variable", ok and shape)
    if "LightGBM" in MODEL_NAMES:
        ok, shape = exact("LightGBM", df)
        check("LightGBM (TreeSHAP): base + contributions = the model's prediction", ok and shape)
        check("LightGBM is in the line-up and is the explainer", EXPLAINER == "LightGBM" and "LightGBM" in ALL_MODELS)
    else:
        print("SKIP LightGBM checks (not installed)")
        check("without LightGBM the explainer is Ridge", EXPLAINER == "Ridge")
    try:
        F._Reg("Random Forest", n_jobs=1).contributions(F.make_features(df, 1).iloc[[-1]])
        check("models without an exact explanation refuse to fake one", False)
    except ValueError:
        check("models without an exact explanation refuse to fake one", True)

    a = analyze(synthetic_history(8.45, 124.63, 300))
    ex = a.explanation
    check("analysis carries an explanation from the explainer model", ex is not None and ex.model == EXPLAINER)
    fc = a.forecasts[EXPLAINER].iloc[0]
    cleaned = F._clean_frame(pd.DataFrame([ex.forecast]))[VARS].iloc[0]       # the app clips e.g. humidity to 0-100 and rain to >= 0
    check("explained forecast = that model's forecast for tomorrow (all variables)", all(abs(cleaned[v] - fc[v]) < 1e-6 for v in VARS))
    exact_all = True
    for v in VARS:
        rebuilt = ex.base[v] + ex.parts[v].sum() + (0.0 if v in DIRECT_VARS else ex.today[v])
        exact_all &= abs(rebuilt - ex.forecast[v]) < 1e-9
    check("base + group contributions (+ today) rebuilds the forecast", exact_all)
    check("rainfall (a direct target) is explained as an amount, not a change", "precip" in ex.direct and "temp_mean" not in ex.direct)
    groups_ok = all(set(ex.parts[v].index) <= set(LABELS.values()) | {"Season"} for v in VARS)
    check("contributions are grouped by input variable (+ Season)", groups_ok)
    check("sorted by size of push", all((ex.parts[v].abs().diff().dropna() <= 1e-12).all() for v in VARS))
    check("explanation is not all zeros", float(ex.parts["temp_mean"].abs().sum()) > 0)
    mean_of_models = sum(a.forecasts[k]["temp_mean"] for k in MODEL_NAMES) / len(MODEL_NAMES)
    check("the ensemble averages every model, including optional ones", np.allclose(mean_of_models, a.forecasts[ENSEMBLE]["temp_mean"]))

    # --- LightGBM missing: simulated in a fresh interpreter ---------------------------------------------------------- #
    code = textwrap.dedent(f"""
        import sys
        sys.modules["lightgbm"] = None            # makes `import lightgbm` fail
        sys.path.insert(0, {str(ROOT)!r})
        import weatherlab as wc
        from weatherlab.constants import EXPLAINER
        assert "LightGBM" not in wc.MODEL_NAMES and EXPLAINER == "Ridge", (wc.MODEL_NAMES, EXPLAINER)
        a = wc.analyze(wc.synthetic_history(8.45, 124.63, 150))
        ex = a.explanation
        assert ex.model == "Ridge" and len(wc.ALL_MODELS) == 4
        rebuilt = ex.base["temp_mean"] + ex.parts["temp_mean"].sum() + ex.today["temp_mean"]
        assert abs(rebuilt - ex.forecast["temp_mean"]) < 1e-9
        print("ok")
    """)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    check("no LightGBM installed: 4 models, Ridge explains, everything still works", r.returncode == 0 and "ok" in r.stdout)
    if r.returncode:
        print(r.stderr[-800:])

    print("\nFAILED:" if FAILS else "\nALL PASSED", FAILS or "")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    run()

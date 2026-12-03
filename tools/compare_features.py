"""
Do the seasonal-normal (anomaly) features actually help on YOUR data?

    python tools/compare_features.py [path/to/weather.db] [location name]

Runs the walk-forward back-test twice on a location's stored history - once with the seasonal-normal features, once
without - and prints the error of every model both ways, plus how many test periods each model won. Use it after a
live refresh (5 years of real data); on short or demo data the answer is "no real difference".
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

import weatherlab as wc  # noqa: E402


def main():
    args = [a for a in sys.argv[1:]]
    db = args[0] if args and args[0].endswith(".db") else None
    name = next((a for a in args if not a.endswith(".db")), None)
    store = wc.Store(db)
    locs = store.list_locations()
    loc = next((l for l in locs if name and l["name"].lower() == name.lower()), None) or max(
        locs, key=lambda l: len(store.list_readings(l["id"])))
    raw = store.list_readings(loc["id"])
    print(f"{loc['name']}: {len(raw)} days ({raw['source'].iloc[-1] if len(raw) else '-'} data)")
    if raw.empty:
        sys.exit("No readings - refresh the location in the app first.")
    res = {}
    for label, flag in (("with", True), ("without", False)):
        print(f"training {label} seasonal-normal features ...", flush=True)
        res[label] = wc.analyze(raw, climatology=flag)
    rows = []
    for m in ["Persistence", *wc.ALL_MODELS]:
        w, o = res["with"], res["without"]
        row = {"model": m, "MAE with": w.scores.loc[m, "Avg MAE"], "MAE without": o.scores.loc[m, "Avg MAE"]}
        row["change"] = f"{(row['MAE with'] / row['MAE without'] - 1) * 100:+.1f}%"
        if m != "Persistence":
            fw = ((1 - w.fold_mae[m] / w.fold_mae["Persistence"]) > (1 - o.fold_mae[m] / o.fold_mae["Persistence"])).sum()
            row["periods better with"] = f"{fw} of {w.n_folds}"
        rows.append(row)
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print("\nNegative change = lower error with the seasonal-normal features. "
          "Treat differences under ~2% or a split of periods as noise.")


if __name__ == "__main__":
    main()

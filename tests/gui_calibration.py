"""
Calibrated ranges + chance of rain in the UI (headless:  xvfb-run -a python tests/gui_calibration.py  [shots_dir]).

Opens the app on demo data and checks the Overview (rain chance on every day card, rain chart with a chance axis and a
working tooltip) and the Models tab (the "Are the 80% ranges honest?" table and the rain reliability chart).
With a directory argument it also saves a screenshot of each tab there.
"""
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import weatherlab as wc  # noqa: E402
from weatherlab.ui.app import App  # noqa: E402

FAILS = []


def check(label, cond):
    print(("PASS " if cond else "FAIL ") + label, flush=True)
    if not cond:
        FAILS.append(label)


def texts(w):
    out = []
    for c in w.winfo_children():
        try:
            t = c.cget("text")
            if t:
                out.append(str(t))
        except Exception:  # noqa: BLE001
            pass
        out += texts(c)
    return out


def pump(app, n=30):
    for _ in range(n):
        app.update_idletasks(); app.update(); time.sleep(0.02)


def shot(app, path):
    from PIL import ImageGrab
    x, y = app.winfo_rootx(), app.winfo_rooty()
    ImageGrab.grab(bbox=(x, y, x + app.winfo_width(), y + app.winfo_height()), xdisplay=os.environ["DISPLAY"]).save(path)


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    if out:
        out.mkdir(parents=True, exist_ok=True)
    app = App(str(Path(tempfile.mkdtemp()) / "demo.db"))
    end = time.time() + 300
    while app.analysis is None and time.time() < end:
        app.update_idletasks(); app.update(); time.sleep(0.05)
    pump(app, 60)
    a = app.analysis
    check("analysis finished", a is not None and a.calibration is not None and a.rain is not None)

    # ---- Overview ------------------------------------------------------------------------------------------- #
    fc = a.forecasts[app.model_var.get() if hasattr(app, "model_var") else a.best]
    labels = [d["rp"].cget("text") for d in app.days]
    check(f"every day card shows the chance of rain ({labels[0]}, {labels[-1]})", len(labels) == wc.HORIZON and all(t.endswith("% rain") for t in labels))
    check("... and the first one matches the forecast", labels[0] == f"{fc['rain_prob'].iloc[0] * 100:.0f}% rain")
    check("the amount is still shown under it", all(d["rn"].cget("text").endswith(" mm") for d in app.days))
    tx = texts(app.kpis[2][1].master)
    check("rain KPI quotes expected wet days and tomorrow's chance", any("wet days" in t and "chance tomorrow" in t for t in tx))
    check("temperature chart says its band is calibrated and how it held", any("calibrated 80% range" in t and "held on" in t for t in texts(app.ov_chart)))
    axes = app.rain_chart.fig.axes
    check("rain chart has a second axis for the chance (0-100%)", len(axes) == 2 and tuple(axes[1].get_ylim()) == (0.0, 100.0))
    check("rain chart tooltip is live", len(app.rain_chart._cids) == 2)
    pump(app, 20)
    if out:
        shot(app, out / "overview.png")
        app.ov._parent_canvas.yview_moveto(1.0)
        pump(app, 30)
        shot(app, out / "overview_rain.png")

    # ---- Models tab ----------------------------------------------------------------------------------------- #
    app.tab_btn.set("Models"); app.show_tab("Models")
    pump(app, 40)
    tx = texts(app.cal_card)
    check("calibration card has its title", "Are the 80% ranges honest?" in tx)
    check("... a row per variable", all(wc.LABELS[v] in " ".join(tx) for v in wc.VARS))
    check("... rainfall is marked one-sided", any(t.startswith(wc.LABELS["precip"]) and "†" in t for t in tx))
    m = app.model_var.get() if hasattr(app, "model_var") else a.best
    cov = a.calibration.coverage.loc[m, "temp_mean"]
    check(f"... and shows the measured coverage ({cov:.0%})", f"{cov * 100:.0f}%" in tx)
    rel = " ".join(texts(app.rel_chart))
    check("rain reliability chart is explained with Brier numbers", "Brier score" in rel and f"{a.rain.brier:.3f}" in rel)
    check("... and drew its dots", len(app.rel_chart.fig.axes) == 1 and len(app.rel_chart.fig.axes[0].collections) >= 1)
    pump(app, 10)
    if out:
        app.mo._parent_canvas.yview_moveto(0.0)
        pump(app, 20)
        shot(app, out / "models_top.png")
        app.mo._parent_canvas.yview_moveto(0.78)
        pump(app, 30)
        shot(app, out / "models_calibration.png")
    app._close()
    print("FAILS:", FAILS or "none")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()

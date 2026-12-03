"""
Live track record card on the Models tab (headless:  xvfb-run -a python tests/gui_tracking.py  [screenshot.png]).

Seeds a database whose history looks live, with forecasts logged 4 days ago, then opens the app: the card must show the
scored table. A second app on demo data must show the 'not tracked' message instead.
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


def wait_analysis(app, secs=150):
    end = time.time() + secs
    while app.analysis is None and time.time() < end:
        app.update_idletasks(); app.update(); time.sleep(0.05)
    for _ in range(40):
        app.update_idletasks(); app.update(); time.sleep(0.02)


def demo():
    app = App(str(Path(tempfile.mkdtemp()) / "demo.db"))        # empty database -> the app loads labelled demo data
    wait_analysis(app, 240)
    app.tab_btn.set("Models"); app.show_tab("Models")
    for _ in range(20):
        app.update_idletasks(); app.update(); time.sleep(0.02)
    tx = texts(app.track_card)
    ok = app.analysis is not None and any("isn't tracked" in t for t in tx)
    check("demo data: card says it is not tracked, and nothing was logged", ok and app.analysis.track.n_issued == 0)
    app._close()
    sys.exit(0 if not FAILS else 1)


def main():
    if "--demo" in sys.argv:
        demo()
    shot = next((a for a in sys.argv[1:] if not a.startswith("--")), None)
    tmp = Path(tempfile.mkdtemp())
    # 1) live-looking history + earlier forecasts
    db = tmp / "live.db"
    s = wc.Store(db)
    lid = s.list_locations()[0]["id"]
    full = wc.synthetic_history(8.45, 124.63, 260)
    s.upsert_readings(lid, full, "api")
    wc.log_forecasts(s, lid, wc.analyze(full.iloc[:-4].copy()))
    app = App(str(db))
    wait_analysis(app)
    app.tab_btn.set("Models"); app.show_tab("Models")
    for _ in range(30):
        app.update_idletasks(); app.update(); time.sleep(0.02)
    tx = texts(app.track_card)
    check("card has its title", "Live track record" in tx)
    check("card lists every model", all(m in tx for m in ["Persistence", *wc.ALL_MODELS]))
    check("card shows scored numbers", any("forecast days scored" in t for t in tx))
    check("analysis carries the record", app.analysis.track is not None and app.analysis.track.n_scored >= 4)
    check("the run was logged by the app", app.analysis.track.n_issued == 2)
    if shot:
        app.mo._parent_canvas.yview_moveto(1.0)
        for _ in range(20):
            app.update_idletasks(); app.update(); time.sleep(0.02)
        from PIL import ImageGrab
        x, y = app.winfo_rootx(), app.winfo_rooty()
        ImageGrab.grab(bbox=(x, y, x + app.winfo_width(), y + app.winfo_height()), xdisplay=os.environ["DISPLAY"]).save(shot)
    app._close()
    # demo data in a fresh interpreter (cached images belong to a window's Tk interpreter)
    import subprocess
    rc = subprocess.run([sys.executable, __file__, "--demo"], check=False).returncode
    check("demo data shows the 'not tracked' note (separate process)", rc == 0)
    print("FAILS:", FAILS or "none")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()

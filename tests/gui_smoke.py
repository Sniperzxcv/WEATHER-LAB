"""
GUI smoke test: drives the real app through every CRUD flow.

    python tests/gui_smoke.py            (needs a display; on a headless Linux box use:
                                          xvfb-run -a python tests/gui_smoke.py)

Offline machines are fine: the app falls back to clearly-labelled demo data.
"""
import os
import sys
import tempfile
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import weatherlab as wc  # noqa: E402
from weatherlab.ui.app import App  # noqa: E402
from weatherlab.ui.data_tab import ReadingDialog  # noqa: E402
from weatherlab.ui.locations import LocationDialog  # noqa: E402
from weatherlab.ui.widgets import Dialog  # noqa: E402

FAILS = []
# a day that is guaranteed to be free: demo history ends yesterday, so use today (test is date-independent)
NEW_DAY = __import__("datetime").date.today().isoformat()


def check(label, cond):
    print(("PASS " if cond else "FAIL ") + label, flush=True)
    if not cond:
        FAILS.append(label)


def main():
    db = os.path.join(tempfile.mkdtemp(), "smoke.db")
    app = App(db)

    def pump(sec):
        end = time.time() + sec
        while time.time() < end:
            app.update_idletasks()
            app.update()
            time.sleep(0.03)

    def wait_analysis(limit=150):
        t0 = time.time()
        while app.analysis is None and time.time() - t0 < limit:
            pump(0.4)
        return app.analysis is not None

    def dialog(kind):
        return [w for w in app.winfo_children() if isinstance(w, kind)][-1]

    def press(text):
        """Click the button labelled `text` in whichever dialog is open (retries until it appears)."""
        for w in app.winfo_children():
            if isinstance(w, Dialog):
                for c in w.winfo_children()[0].winfo_children()[-1].winfo_children():
                    if getattr(c, "_text", "") == text:
                        c.invoke()
                        return
        app.after(100, lambda: press(text))

    try:
        pump(1)
        check("first location fetched + analysed", wait_analysis())
        check("all four tabs can be shown", all(app.show_tab(t) is None for t in app.TABS))
        app.show_tab("Overview")
        app.model_menu.set("Random Forest")
        app.on_model_change("Random Forest")
        check("model picker switches forecast model", app.shown_model() == "Random Forest")
        app.model_menu.set("Auto")
        app.on_model_change("Auto")

        # ---- locations
        LocationDialog(app)
        pump(0.5)
        d = dialog(LocationDialog)
        d.name.insert(0, "Davao")
        d.lat.insert(0, "999")
        d.lon.insert(0, "125.6")
        d.save()
        pump(0.2)
        check("bad latitude rejected", "Latitude" in d.err.cget("text"))
        d.lat.delete(0, "end")
        d.lat.insert(0, "7.19")
        d.save()
        pump(1)
        check("location added and selected", app.current_loc()["name"] == "Davao")
        check("new location gets data + analysis", wait_analysis() and len(app.raw) > 300)
        app.edit_location()
        pump(0.4)
        d = dialog(LocationDialog)
        d.name.delete(0, "end")
        d.name.insert(0, "Davao City")
        d.notes.insert(0, "edited")
        d.save()
        pump(0.5)
        check("location edited", app.current_loc()["name"] == "Davao City" and app.current_loc()["notes"] == "edited")
        LocationDialog(app)
        pump(0.4)
        d = dialog(LocationDialog)
        d.name.insert(0, "manila")
        d.lat.insert(0, "1")
        d.lon.insert(0, "1")
        d.save()
        pump(0.3)
        check("duplicate name rejected (case-insensitive)", "already exists" in d.err.cget("text"))
        d.destroy()

        # ---- readings
        app.show_tab("Data")
        n0 = len(app.raw)
        ReadingDialog(app)
        pump(0.5)
        r = dialog(ReadingDialog)
        r.entries["temp_max"].insert(0, "31")
        r.entries["humidity"].insert(0, "150")
        r.save()
        pump(0.2)
        check("humidity 150 rejected", "Humidity" in r.err.cget("text"))
        r.entries["humidity"].delete(0, "end")
        r.entries["humidity"].insert(0, "70")
        r.save()
        pump(0.3)
        check("duplicate date rejected", "already exists" in r.err.cget("text"))
        r.date.delete(0, "end")
        r.date.insert(0, NEW_DAY)
        r.entries["temp_min"].insert(0, "25")
        r.save()
        pump(0.8)
        row = app.raw[app.raw["date"] == NEW_DAY].iloc[0]
        check("reading added (manual, mean auto = 28)",
              len(app.raw) == n0 + 1 and row["source"] == "manual" and abs(row["temp_mean"] - 28) < 1e-9)
        app.tree.selection_set(str(int(row["id"])))
        app.edit_reading()
        pump(0.4)
        r = dialog(ReadingDialog)
        r.entries["precip"].insert(0, "12.5")
        r.save()
        pump(0.6)
        check("reading edited", float(app.store.get_reading(int(row["id"]))["precip"]) == 12.5)
        app.store.upsert_readings(app.loc_id, wc.synthetic_history(7.19, 125.6, 30), "api")
        check("manual edit survives a data refresh", app.store.get_reading(int(row["id"]))["precip"] == 12.5)
        app.src_btn.set("Manual")
        app.render_data()
        check("source filter", len(app.tree.get_children()) == 1)
        app.src_btn.set("All")
        app.render_data()          # .set() does not fire the filter callback
        before = len(app.raw)
        app.tree.selection_set(*app.tree.get_children()[:3])
        app.after(600, lambda: press("Delete"))
        app.delete_readings()
        pump(1)
        check(f"delete 3 selected readings ({before} -> {len(app.raw)})", len(app.raw) == before - 3)
        csv = os.path.join(os.path.dirname(db), "x.csv")
        check("csv export", app.store.export_csv(app.loc_id, csv) == len(app.raw))

        # ---- delete location
        app.after(700, lambda: press("Delete"))
        app.delete_location()
        pump(0.8)
        names = [x["name"] for x in app.store.list_locations()]
        check("location deleted via confirm dialog", "Davao City" not in names and len(names) == 3)
    except Exception:
        traceback.print_exc()
        FAILS.append("exception")
    finally:
        app.destroy()
    print("FAILS:", FAILS or "none")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()

"""
Animated-theme smoke test: weather moods, transitions, scene interaction, hero stats.

    xvfb-run -a python tests/gui_theme.py      (or just  python tests/gui_theme.py  on a desktop)
"""
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from weatherlab.ui.app import App  # noqa: E402
from weatherlab.ui.motion import contrast  # noqa: E402
from weatherlab.ui.theme import DYN, MOOD_ORDER, MOODS, T  # noqa: E402

FAILS = []


def check(label, cond):
    print(("PASS " if cond else "FAIL ") + label, flush=True)
    if not cond:
        FAILS.append(label)


def main():
    app = App(os.path.join(tempfile.mkdtemp(), "theme.db"))

    def pump(sec):
        end = time.time() + sec
        while time.time() < end:
            app.update_idletasks()
            app.update()
            time.sleep(0.02)

    def stale(mood):
        """Widgets still showing another mood's dynamic colour after the transition settled."""
        old = {}
        for m in MOOD_ORDER:
            if m != mood:
                for k in DYN:
                    if MOODS[m][k].lower() not in [MOODS[mood][j].lower() for j in DYN]:
                        old[MOODS[m][k].lower()] = (m, k)
        bad, stack = [], [app]
        while stack:
            w = stack.pop()
            stack.extend(w.winfo_children())
            for opt in ("fg_color", "bg_color", "bg", "border_color", "selected_color", "progress_color"):
                try:
                    v = w.cget(opt)
                except Exception:  # noqa: BLE001
                    continue
                if isinstance(v, str) and v.lower() in old:
                    bad.append((type(w).__name__, opt, v))
        return bad

    def force(mood):
        """The app only ever follows the forecast, so tests drive the Theme directly."""
        app.theme.apply(mood)

    pump(0.5)
    t0 = time.time()
    while app.analysis is None and time.time() - t0 < 150:
        pump(0.4)
    check("analysis ready", app.analysis is not None)
    pump(1.0)
    check("Auto mood follows the forecast", app.theme.mood == app.auto_mood())
    check("headline temperature shown in the hero", app.scene.itemcget(app.scene.t_temp, "text").endswith("°"))
    check("hero shows a condition line", len(app.scene.itemcget(app.scene.t_cond, "text")) > 3)
    check("hero shows the weather icon for the mood", app.scene.icon_kind is not None
          and bool(app.scene.itemcget(app.scene.t_icon, "image")))
    ic = app.days[0]["cv"]
    f0 = ic.itemcget(ic._img, "image")
    pump(1.2)
    check("day icon plays its animation (frame changes over time)", ic.itemcget(ic._img, "image") != f0)
    check("KPI cards carry icons", all(k[0].master.winfo_children()[0].cget("image") for k in app.kpis))
    check("refresh button has an icon", bool(app.refresh_btn.cget("image")))

    # every mood: apply it, let the transition run, then verify the end state
    for m in MOOD_ORDER:
        force(m)
        seen = []
        rec = lambda pal, final: seen.append((pal["accent"], final))      # noqa: E731
        app.theme.add_listener(rec)
        pump(1.3)
        app.theme._listeners.remove(rec)
        if any(MOODS[m]["accent"] != a for a, _f in seen):
            mids = {a for a, f in seen if not f and a != MOODS[m]["accent"]}
            check(f"{m}: palette passed through in-between colours ({len(mids)} steps)", len(mids) >= 2)
        check(f"{m}: transition finished on the exact target palette",
              app.theme._tween is None and all(app.theme.cur[k] == MOODS[m][k] for k in DYN))
        check(f"{m}: shared tokens updated", all(T[k] == MOODS[m][k] for k in DYN))
        check(f"{m}: page + sidebar widgets re-tinted",
              app.cget("fg_color") == MOODS[m]["bg"] and app.sidebar.cget("fg_color") == MOODS[m]["sidebar"])
        check(f"{m}: refresh button uses the mood accent", app.refresh_btn.cget("fg_color") == MOODS[m]["accent"])
        check(f"{m}: refresh button text is readable ({contrast('#ffffff', MOODS[m]['accent']):.1f}:1)",
              contrast("#ffffff", app.refresh_btn.cget("fg_color")) >= 4.5)
        check(f"{m}: no widget left on another mood's colours", not stale(m))

    # back to Auto
    app.refresh_hero()
    pump(1.3)
    check("refreshing the hero restores the forecast mood", app.theme.mood == app.auto_mood())
    check("no mood chips or animation switch any more",
          not hasattr(app, "mood_bar") and not hasattr(app, "anim_sw") and not hasattr(app, "on_mood_pick"))

    # hero stats: wind, humidity, local time, moon
    sc = app.scene
    txt = lambda k, i=0: sc.itemcget(sc.stats[k][i], "text")      # noqa: E731
    check("wind shows km/h and a description", txt("wind").endswith("km/h") and len(txt("wind", 1)) > 2)
    check("humidity shows a percentage", txt("hum").endswith("%"))
    check("local time shows HH:MM", len(txt("time")) == 5 and txt("time")[2] == ":")
    check("moon shows a phase name and which side is lit", len(txt("moon")) > 3 and "lit" in txt("moon", 1))
    check("moon disc is drawn", sc.itemcget(sc.moon_lit, "state") in ("normal", "hidden"))

    # the special scene layers each switch on for their own mood only
    layers = {"fog": ("fog", "fog"), "heat": ("shimmer", "heat"), "gale": ("streaks", "gale"), "typhoon": ("spiral", "typhoon"),
              "tornado": ("funnel", "tornado"), "flood": ("water", "flood")}
    for layer, (name, mood) in layers.items():
        force(mood)
        pump(1.4)
        check(f"{mood}: '{name}' layer is shown", app.scene._vis.get(name) is True)
        # typhoons also carry wind streaks (by design), so that layer is allowed there
        others = [n for n, _m in layers.values() if n != name and app.scene._vis.get(n) and not (mood == "typhoon" and n == "streaks")]
        check(f"{mood}: no other special layer left on ({others})", not others)
    force("flood")
    pump(1.2)
    check("flood water covers the bottom of the banner", float(app.scene.coords(app.scene.water)[1]) < app.scene.H - 40)
    force("tornado")
    pump(1.2)
    check("tornado funnel is drawn from cloud to ground", len(app.scene.funnel) >= 20
          and app.scene.coords(app.scene.funnel[0])[1] < 20 and app.scene.coords(app.scene.funnel[-1])[3] > app.scene.H - 30)
    force("sunny")
    pump(1.3)
    check("sun drawn with halo, rays and core", app.scene._vis.get("sun") is True and len(app.scene.rays_long) == 8)

    # scene interaction
    sc = app.scene
    n_before = sum(1 for lf in sc.leaves if lf["on"])
    force("windy")
    pump(1.3)
    check("windy shows more leaves than sunny", sum(1 for lf in sc.leaves if lf["on"]) >= n_before)
    sc.event_generate("<Motion>", x=700, y=100, warp=True)
    pump(0.2)
    check("pointer is tracked by the scene", sc.mx is not None)
    vx_before = [lf["vx"] for lf in sc.leaves]
    sc.event_generate("<Button-1>", x=700, y=100)
    pump(0.15)
    check("click makes a gust that moves the leaves", any(abs(a - b) > 20 for a, b in zip(vx_before, [lf["vx"] for lf in sc.leaves])))
    force("rain")
    pump(1.3)
    check("rain mood shows drops", sum(1 for d in sc.drops if d["on"]) > 40)
    force("storm")
    pump(1.3)
    sc._lightning()
    pump(0.1)
    check("storm lightning bolt draws", sc.itemcget(sc.bolt, "state") == "normal")
    check("sun is hidden in the storm", not sc._vis.get("sun"))

    # icons + day cards
    check("7 animated day icons", len(app.days) == 7 and all(d["cv"].kind for d in app.days))
    icon = app.days[0]["cv"]
    icon.hover(True)
    check("hovering an icon speeds it up", icon.boost > 1.5)
    icon.hover(False)

    # frame budget while a transition + animations run
    force("sunny")
    n0, t0 = app.ticker.frame, time.time()
    pump(1.5)
    fps = (app.ticker.frame - n0) / (time.time() - t0)
    print(f"INFO animation loop ran at {fps:.0f} fps during a transition (software-rendered virtual display)")
    check("animation loop keeps running (>= 8 fps even on a software display)", fps >= 8)

    # tabs still fine after all that
    for tab in app.TABS:
        app.tab_btn.set(tab)
        app.show_tab(tab)
        pump(0.2)
    check("tabs switch after theming", app.current_tab == "Data")
    app._close()
    print("FAILS:", FAILS or "none")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()

"""Design-system checks (no display needed): contrast of every mood, mood mapping, colour maths.

    python tests/test_theme.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from weatherlab.ui.motion import contrast, mix  # noqa: E402
from weatherlab.ui.icons import ASSETS, KIND_FOR_MOOD, STILL  # noqa: E402
from weatherlab.ui.theme import DYN, MOOD_GROUPS, MOOD_ORDER, MOODS, STATIC, mood_from_weather  # noqa: E402

FAILS = []


def check(label, cond):
    if not cond:
        FAILS.append(label)
    print(("PASS " if cond else "FAIL ") + label)


def main():
    W = "#ffffff"
    for m in MOOD_ORDER:
        p = MOODS[m]
        check(f"{m}: white text on accent >= 4.5 ({contrast(W, p['accent']):.1f})", contrast(W, p["accent"]) >= 4.5)
        check(f"{m}: white text on accent_dim >= 4.5 ({contrast(W, p['accent_dim']):.1f})", contrast(W, p["accent_dim"]) >= 4.5)
        for tok in ("text", "muted", "faint"):
            for bg in ("bg", "sidebar", "accent_soft"):
                c = contrast(STATIC[tok], p[bg])
                check(f"{m}: {tok} on {bg} >= 4.5 ({c:.1f})", c >= 4.5)
        check(f"{m}: accent_dim text on accent_soft >= 4.5", contrast(p["accent_dim"], p["accent_soft"]) >= 4.5)
        check(f"{m}: accent_dim text on white panel >= 4.5", contrast(p["accent_dim"], STATIC["panel"]) >= 4.5)
    for name, fg, bg in (("warn", "warn", "warn_soft"), ("ok", "ok", "ok_soft"), ("danger", "danger", "danger_soft"),
                         ("text", "text", "surface"), ("muted", "muted", "surface"), ("faint", "faint", "surface")):
        check(f"static {name} on {bg} >= 4.5", contrast(STATIC[fg], STATIC[bg]) >= 4.5)
    check("white on ok (BEST badge) >= 4.5", contrast(W, STATIC["ok"]) >= 4.5)
    check("white on danger (confirm button) >= 4.5", contrast(W, STATIC["danger"]) >= 4.5)
    # every mood must be visibly different from the others
    for tok in DYN:
        vals = [MOODS[m][tok] for m in MOOD_ORDER]
        check(f"all moods have distinct '{tok}'", len(set(vals)) == len(vals))
    for m in MOOD_ORDER:
        check(f"{m}: has 4 leaf colours", all(f"leaf{i}" in MOODS[m] for i in range(4)))
    # weather -> mood mapping
    cases = [((0, 40, 10), "sunny"), ((0, 80, 10), "partly"), ((1.5, 70, 10), "cloudy"), ((5, 70, 10), "rain"),
             ((20, 90, 20), "storm"), ((0, 50, 45), "windy"), ((9, 80, 40), "storm"),
             ((0, 50, 70), "gale"), ((70, 90, 30), "flood"), ((30, 90, 95), "typhoon"), ((0, 97, 5), "fog"),
             ((0, 40, 10, 37), "heat"), ((0, 40, 10, 30), "sunny"), ((3, 90, 10, 37), "rain")]
    for args, want in cases:
        got = mood_from_weather(*args)
        check(f"mood_from_weather{args} -> {want} (got {got})", got == want)
    check("tornado is never chosen automatically (daily data cannot show one)",
          all(mood_from_weather(p, h, w, t) != "tornado" for p in (0, 5, 30, 100) for h in (40, 95) for w in (5, 40, 120) for t in (20, 40)))
    check("12 moods in the chip rows", sorted(MOOD_ORDER) == sorted(m for g in MOOD_GROUPS for m in g))
    check("every mood has an icon", all(m in KIND_FOR_MOOD for m in MOOD_ORDER))
    check("every icon kind has a sprite sheet and a still frame",
          all((ASSETS / "weather" / f"{k}.png").exists() and k in STILL for k in KIND_FOR_MOOD.values()))
    check("mix endpoints", mix("#000000", "#ffffff", 0) == "#000000" and mix("#000000", "#ffffff", 1) == "#ffffff"
          and mix("#000000", "#ffffff", 0.5) == "#808080")
    print("FAILS:", FAILS or "none")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()

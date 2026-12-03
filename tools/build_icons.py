"""
Regenerates weatherlab/assets/icons from two free icon sets (only needed if you want to change icons;
the PNGs are already in the repo and the app needs nothing but Pillow at run time).

    npm install @meteocons/svg lucide-static      # MIT / ISC licensed
    pip install playwright pillow && playwright install chromium
    python tools/build_icons.py  path/to/node_modules

* Meteocons (Bas Milius, MIT) are *animated* SVGs. Tk cannot play SVG, so each one is rendered frame by frame
  (Chromium, SMIL clock stepped manually) into a single sprite sheet: 6 s loop, 10 frames per second.
* Lucide (ISC) are line icons for buttons; they are rendered in ink, white and danger-red.
"""
import io
import json
import sys
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

NODE = Path(sys.argv[1] if len(sys.argv) > 1 else "node_modules")
OUT = Path(__file__).resolve().parents[1] / "weatherlab" / "assets" / "icons"
WEATHER = {"sun": "clear-day", "partly": "partly-cloudy-day", "cloud": "cloudy", "rain": "rain",
           "storm": "thunderstorms-rain", "wind": "wind",
           "gale": "wind-alert", "typhoon": "hurricane", "tornado": "tornado", "heat": "sun-hot", "fog": "fog",
           "flood": "extreme-rain"}                       # flood = this cloud + a Lucide "waves" strip, see FLOOD_WAVES
FPS, LOOP, SIZE, COLS = 10, 6.0, 112, 10
FLOOD_WAVES = "waves"        # Lucide icon laid over the bottom of the flood icon (drawn in water blue)
UI = ["refresh-cw", "plus", "pencil", "trash-2", "upload", "download", "thermometer", "trending-up", "droplets",
      "gauge", "calendar-days", "wind", "brain-circuit"]
# The artwork is drawn for dark backgrounds (near-white clouds and wind lines); deepen those for a light UI.
RECOLOR = {"#F3F7FE": "#dbe6f2", "#E6EFFC": "#bfd0e4", "#E2E8F0": "#6f8f7e", "#D6DFE9": "#5b6f8c"}
SHADOW = "drop-shadow(0 2px 2px rgba(35,60,50,.25))"
TINTS = {"ink": "#1b2a20", "white": "#ffffff", "danger": "#b3261e"}


def main():
    (OUT / "weather").mkdir(parents=True, exist_ok=True)
    (OUT / "ui").mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        b = p.chromium.launch()
        pg = b.new_page(viewport={"width": SIZE, "height": SIZE})
        n = int(FPS * LOOP)
        for name, src in WEATHER.items():
            svg = (NODE / "@meteocons/svg/fill" / f"{src}.svg").read_text()
            for old, new in RECOLOR.items():
                svg = svg.replace(old, new)
            pg.set_content(f"<body style='margin:0;background:transparent'><div id=w style='width:{SIZE}px;height:{SIZE}px;filter:{SHADOW}'>"
                           f"{svg}</div></body>")
            pg.evaluate("""() => { const s = document.querySelector('svg'); s.setAttribute('width','%d'); s.setAttribute('height','%d');
                                   s.pauseAnimations(); }""" % (SIZE, SIZE))
            if name == "flood":                           # shrink the rain cloud upward and lay waves along the bottom
                wave = (NODE / "lucide-static/icons" / f"{FLOOD_WAVES}.svg").read_text().replace(
                    "<svg", "<svg width='%d' height='%d' style='position:absolute;left:%dpx;top:%dpx;color:#1f6fd1;overflow:visible' "
                    "stroke-width='2.4'" % (SIZE * 0.62, SIZE * 0.62, SIZE * 0.19, SIZE * 0.40), 1)
                pg.set_content(f"<body style='margin:0;background:transparent'><div id=w style='position:relative;width:{SIZE}px;"
                               f"height:{SIZE}px;filter:{SHADOW}'><div style='position:absolute;left:{SIZE*0.08}px;top:-{SIZE*0.08}px;"
                               f"width:{SIZE*0.84}px;height:{SIZE*0.84}px'>{svg}</div>{wave}</div></body>")
                pg.evaluate("() => { const s = document.querySelector('svg'); s.setAttribute('width','%d'); s.setAttribute('height','%d'); "
                            "s.pauseAnimations(); }" % (SIZE * 0.84, SIZE * 0.84))
            sheet = Image.new("RGBA", (SIZE * COLS, SIZE * ((n + COLS - 1) // COLS)), (0, 0, 0, 0))
            for i in range(n):
                pg.evaluate(f"document.querySelector('svg').setCurrentTime({i / FPS})")
                im = Image.open(io.BytesIO(pg.screenshot(omit_background=True, clip=dict(x=0, y=0, width=SIZE, height=SIZE)))).convert("RGBA")
                sheet.paste(im, ((i % COLS) * SIZE, (i // COLS) * SIZE))
            sheet.save(OUT / "weather" / f"{name}.png", optimize=True)
            print("weather", name, n, "frames")
        pg2 = b.new_page(viewport={"width": 64, "height": 64})
        for icon in UI:
            svg = (NODE / "lucide-static/icons" / f"{icon}.svg").read_text()
            for tint, col in TINTS.items():
                pg2.set_content(f"<body style='margin:0;background:transparent;color:{col}'>{svg.replace('<svg', '<svg width=64 height=64', 1)}</body>")
                pg2.screenshot(path=str(OUT / "ui" / f"{icon}_{tint}.png"), omit_background=True,
                               clip=dict(x=0, y=0, width=64, height=64))
        b.close()
    (OUT / "meta.json").write_text(json.dumps(dict(fps=FPS, frames=int(FPS * LOOP), size=SIZE, cols=COLS, loop=LOOP)))


if __name__ == "__main__":
    main()

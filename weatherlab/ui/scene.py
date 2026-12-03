"""
WeatherScene - the animated, interactive hero canvas.

Layers (back to front): sky gradient, sun, heat shimmer, tornado funnel, clouds, typhoon spiral, fog, wind
streaks, rain, flood water, falling leaves, lightning, then the white info panels. Everything reads its colours and amounts (sun strength, cloud cover, rain,
wind, leaf colours) from `theme.cur`, which the Theme interpolates when the mood changes - so
switching weather morphs the whole picture instead of cutting.

Interaction
    move the mouse   leaves and raindrops are pushed along; the clouds drift with a parallax shift
    click            a gust: leaves scatter and a few new ones are blown in from the click point
    click the sun    it pulses
    click a cloud    it showers for a few seconds (and flashes lightning in a storm)
"""
from __future__ import annotations

import math
import random
import tkinter as tk

import numpy as np
from PIL import Image, ImageTk

from .foliage import draw_leaf, leaf_coords, move_leaf
from .icons import FPS as ICON_FPS, N as ICON_N, frames
from .astro import moon_polygon
from .motion import clamp, lerp, mix
from .theme import T
from .widgets import family

N_SKY, N_CLOUDS, N_DROPS, N_LEAVES = 30, 8, 110, 26
N_STREAKS, N_FOG, N_SHIMMER, N_FUNNEL, N_ARMS, N_ARM_PTS, N_BOATS, N_GLINTS = 18, 5, 7, 24, 3, 26, 5, 9
PANEL_A_R = 520          # right edge of the left info panel
STAT_X = (38, 138, 238, 338)   # left edge of the wind / humidity / time / moon cells in the left panel
MOON_R = 12
PUFFS = [(-0.62, 0.10, 0.42, 0.28), (-0.20, -0.12, 0.50, 0.42), (0.28, -0.02, 0.50, 0.36), (0.70, 0.12, 0.36, 0.25)]


_HALO: dict = {}


def halo_image(tint: str, level: int):
    """A soft radial glow with a true alpha channel (so it blends into the sky gradient with no visible edge).

    `level` 0-10 scales its strength; images are built lazily and cached."""
    key = (tint, level)
    if key not in _HALO:
        size = 240
        yy, xx = np.mgrid[0:size, 0:size]
        d = np.clip(np.hypot(xx - size / 2 + 0.5, yy - size / 2 + 0.5) / (size / 2), 0.0, 1.0)
        arr = np.zeros((size, size, 4), np.uint8)
        arr[..., 0], arr[..., 1], arr[..., 2] = (int(tint[i:i + 2], 16) for i in (1, 3, 5))
        arr[..., 3] = (255 * 0.8 * (level / 10) * (1 - d) ** 2.4).astype(np.uint8)       # smooth fall-off, 0 at the rim
        _HALO[key] = ImageTk.PhotoImage(Image.fromarray(arr, "RGBA"))
    return _HALO[key]


def round_rect(x1, y1, x2, y2, r):
    """Point list for a rounded rectangle drawn as a smooth polygon."""
    return [x1 + r, y1, x2 - r, y1, x2, y1, x2, y1 + r, x2, y2 - r, x2, y2, x2 - r, y2, x1 + r, y2,
            x1, y2, x1, y2 - r, x1, y1 + r, x1, y1]


class _Label:
    """Lets the rest of the app treat a piece of canvas text like a CTkLabel (`.configure(text=...)`)."""

    def __init__(self, scene, item):
        self.scene, self.item = scene, item

    def configure(self, **kw):
        if "text" in kw:
            self.scene.itemconfigure(self.item, text=kw["text"])


class WeatherScene(tk.Canvas):
    def __init__(self, master, theme, ticker, height=224):
        super().__init__(master, height=height, width=400, bg=theme.cur["sky_bot"], highlightthickness=0, bd=0)
        self.theme, self.ticker = theme, ticker
        self.W, self.H = 900, height
        self.rng = random.Random(11)
        self.t = 0.0
        self.mx = self.my = self._pmx = self._pmy = None
        self.pvx = self.pvy = 0.0
        self.par = 0.0
        self.gust = 0.0
        self.shower = 0.0
        self.flash = 0.0
        self.flash2 = 0.0
        self.next_bolt = 3.0
        self.sun_pulse = 0.0
        self._dirty = True
        self._vis = {}                       # layer name -> currently shown?
        self.spin = 0.0                      # typhoon rotation angle
        self._wins = []
        self._sky_cache = [None] * N_SKY
        self._bg = None
        self._build()
        self.bind("<Configure>", self._on_resize)
        self.bind("<Motion>", self._on_motion)
        self.bind("<Leave>", self._on_leave)
        self.bind("<Button-1>", self._on_click)
        self.bind("<Destroy>", lambda _e: ticker.remove(self.step))
        theme.add_listener(self._on_theme)
        ticker.add(self.step)

    # ------------------------------------------------------------------ construction
    def _build(self):
        pal, fam, rng = self.theme.cur, family(), self.rng
        self.sky = [self.create_rectangle(0, 0, 1, 1, fill=pal["sky_bot"], outline="", tags="sky") for _ in range(N_SKY)]
        # sun: a soft glow image, two rings of tapered rays and a three-layer core
        self.halo = self.create_image(0, 0)                  # soft glow: a transparent radial-gradient image
        self._halo_key = None
        self.rays_long = [self.create_polygon(0, 0, 0, 0, 0, 0, fill=pal["sun"], outline="") for _ in range(8)]
        self.rays_short = [self.create_polygon(0, 0, 0, 0, 0, 0, fill=pal["sun"], outline="") for _ in range(8)]
        self.core = [self.create_oval(0, 0, 1, 1, fill=pal["sun"], outline="") for _ in range(3)]
        self.sun_items = [self.halo, *self.rays_long, *self.rays_short, *self.core]
        # heat haze: wavy lines rising off the ground
        self.shimmer = [self.create_line(0, 0, 1, 1, fill="#ffffff", width=1, smooth=True, state="hidden") for _ in range(N_SHIMMER)]
        # tornado funnel: stacked ellipses (drawn before the clouds so the cloud deck hides its top) + dust at the base
        self.funnel = [self.create_oval(0, 0, 1, 1, fill="#888888", outline="", state="hidden") for _ in range(N_FUNNEL)]
        self.dust = [self.create_oval(0, 0, 1, 1, fill="#888888", outline="", state="hidden") for _ in range(3)]
        # clouds: a flat shaded base plus four puffs
        self.clouds = []
        for i in range(N_CLOUDS):
            c = dict(x=rng.uniform(-60, 900), y=rng.uniform(26, 150), size=rng.uniform(0.8, 1.5),
                     speed=rng.uniform(5, 15), depth=rng.uniform(0.45, 1.0), th=i / N_CLOUDS * 0.9, vis=0.0)
            c["base"] = self.create_oval(0, 0, 1, 1, fill="#ffffff", outline="")
            c["puffs"] = [self.create_oval(0, 0, 1, 1, fill="#ffffff", outline="") for _ in PUFFS]
            c["col"] = None
            self.clouds.append(c)
        # typhoon: three spiral arms (a wide soft band + a narrow bright one each) around an eye
        self.arms = [(self.create_line(0, 0, 1, 1, fill="#ffffff", width=22, smooth=True, capstyle="round", state="hidden"),
                      self.create_line(0, 0, 1, 1, fill="#ffffff", width=6, smooth=True, capstyle="round", state="hidden"))
                     for _ in range(N_ARMS)]
        self.eye = [self.create_oval(0, 0, 1, 1, fill="#888888", outline="", state="hidden"),
                    self.create_oval(0, 0, 1, 1, fill="", outline="#ffffff", width=3, state="hidden")]
        # fog: soft banks made of three concentric ovals each
        self.fog = [dict(x=rng.uniform(0, 900), y=rng.uniform(0.18, 0.95), w=rng.uniform(260, 460), h=rng.uniform(34, 62),
                         sp=rng.uniform(4, 11), ids=[self.create_oval(0, 0, 1, 1, fill="#ffffff", outline="", state="hidden") for _ in range(3)])
                    for _ in range(N_FOG)]
        # gale / typhoon wind streaks
        self.streaks = [dict(x=rng.uniform(0, 900), y=rng.uniform(10, self.H - 10), ln=rng.uniform(60, 170), sp=rng.uniform(700, 1400),
                             id=self.create_line(0, 0, 1, 1, fill="#ffffff", width=rng.choice((1, 2)), state="hidden", capstyle="round"))
                        for _ in range(N_STREAKS)]
        self.drops = [dict(x=rng.uniform(0, 900), y=rng.uniform(0, self.H), len=rng.uniform(9, 20),
                           sp=rng.uniform(380, 620), d=rng.uniform(0.5, 1), on=False,
                           id=self.create_line(0, 0, 1, 1, fill="#ffffff", state="hidden")) for _ in range(N_DROPS)]
        # flood water: two translucent-looking layers, a foam line and a few leaves riding the surface
        self.water_back = self.create_polygon(0, 0, 0, 0, 0, 0, fill="#888888", outline="", state="hidden")
        self.water = self.create_polygon(0, 0, 0, 0, 0, 0, fill="#888888", outline="", state="hidden")
        self.foam = self.create_line(0, 0, 1, 1, fill="#ffffff", width=2, smooth=True, state="hidden")
        self.glints = [dict(x=rng.uniform(0, 900), y=rng.uniform(0.15, 0.95), ln=rng.uniform(14, 34), sp=rng.uniform(4, 12),
                            id=self.create_line(0, 0, 1, 1, fill="#ffffff", width=2, state="hidden", capstyle="round"))
                       for _ in range(N_GLINTS)]
        self.boats = []
        for i in range(N_BOATS):
            b = dict(x=rng.uniform(0, 900), sp=rng.uniform(8, 22), ph=rng.uniform(0, 6), size=rng.uniform(16, 24), ci=i % 4)
            b["ids"] = draw_leaf(self, 0, 0, b["size"], 1.4, "#5fae45")
            for it in b["ids"]:
                self.itemconfigure(it, state="hidden")
            self.boats.append(b)
        self.leaves = []
        for i in range(N_LEAVES):
            lf = dict(x=rng.uniform(0, 900), y=rng.uniform(-20, self.H), vx=0.0, vy=0.0, size=rng.uniform(18, 30),
                      rot=rng.uniform(-3, 3), spin=rng.uniform(-1.4, 1.4), ph=rng.uniform(0, 6.3), fr=rng.uniform(0.6, 1.4),
                      depth=rng.uniform(0.5, 1.0), ci=i % 4, on=True, col=None)
            lf["ids"] = draw_leaf(self, 0, 0, lf["size"], 0, "#5fae45")
            self.leaves.append(lf)
        self.bolt = self.create_line(0, 0, 1, 1, fill="#fff3a8", width=3, state="hidden", joinstyle="round")
        # info panels + text (kept last so they sit above the animation)
        self.panel_a = self.create_polygon(round_rect(16, 14, PANEL_A_R, self.H - 14, 18), smooth=True, fill=T["panel"],
                                           outline=T["border"], width=1, tags="ui")
        self.panel_b = self.create_polygon(round_rect(0, 14, 1, 62, 18), smooth=True, fill=T["panel"],
                                           outline=T["border"], width=1, tags="ui")
        self.t_title = self.create_text(38, 42, anchor="w", text="", fill=T["text"], font=(fam, 22, "bold"), tags="ui")
        self.t_sub = self.create_text(38, 62, anchor="nw", text="", fill=T["muted"], font=(fam, 10), tags="ui")
        self.icon_kind, self._icon_last = None, -1
        self.t_icon = self.create_image(57, 111, tags="ui")            # animated weather icon beside the condition line
        self.t_cond = self.create_text(82, 110, anchor="w", text="", fill=pal["accent_dim"], font=(fam, 13, "bold"), tags="ui")
        self.t_temp = self.create_text(PANEL_A_R - 24, 50, anchor="e", text="", fill=T["text"], font=(fam, 32, "bold"), tags="ui")
        self.t_tlab = self.create_text(PANEL_A_R - 24, 82, anchor="e", text="", fill=T["muted"], font=(fam, 10), tags="ui")
        self.title_label, self.sub_label = _Label(self, self.t_title), _Label(self, self.t_sub)
        self._build_stats(fam)
        self.cond_label = _Label(self, self.t_cond)

    def _build_stats(self, fam):
        """Wind / humidity / local time / moon cells along the bottom of the left panel."""
        self.stat_rule = self.create_line(38, 138, PANEL_A_R - 24, 138, fill=T["border"], tags="ui")
        self.stats = {}
        for key, x, head in zip(("wind", "hum", "time", "moon"), STAT_X, ("WIND (MAX)", "HUMIDITY", "LOCAL TIME", "MOON")):
            tx = x + (2 * MOON_R + 8 if key == "moon" else 0)
            self.create_text(tx, 152, anchor="w", text=head, fill=T["faint"], font=(fam, 7, "bold"), tags="ui")
            val = self.create_text(tx, 172, anchor="w", text="–", fill=T["text"], font=(fam, 12, "bold"), tags="ui")
            sub = self.create_text(tx, 193, anchor="w", text="", fill=T["muted"], font=(fam, 8), tags="ui")
            self.stats[key] = (val, sub)
        mx, my = STAT_X[3] + MOON_R, 172
        self.moon_dark = self.create_oval(mx - MOON_R, my - MOON_R, mx + MOON_R, my + MOON_R, fill="#3b4358",
                                          outline=T["border"], width=1, tags="ui")
        self.moon_lit = self.create_polygon(0, 0, 0, 0, 0, 0, fill="#f6f1dc", outline="", state="hidden", tags="ui")

    def _set_stat(self, key, value, sub):
        val, subt = self.stats[key]
        self.itemconfigure(val, text=value)
        self.itemconfigure(subt, text=sub)

    def set_wind(self, value, sub=""):
        self._set_stat("wind", value, sub)

    def set_humidity(self, value, sub=""):
        self._set_stat("hum", value, sub)

    def set_time(self, value, sub=""):
        self._set_stat("time", value, sub)

    def set_moon(self, phase, lit_on_right, name, sub=""):
        """Moon cell: `phase` 0..1 (None = unknown). The disc shows which side is lit."""
        self._set_stat("moon", name, sub)
        pts = [] if phase is None else moon_polygon(phase, lit_on_right, MOON_R - 1, STAT_X[3] + MOON_R, 172)
        if pts:
            self.coords(self.moon_lit, *pts)
            self.itemconfigure(self.moon_lit, state="normal")
        else:
            self.itemconfigure(self.moon_lit, state="hidden")

    def add_window(self, widget, place, anchor="w"):
        """Embed `widget`; `place(W, H) -> (x, y)` is re-evaluated whenever the canvas resizes."""
        item = self.create_window(0, 0, window=widget, anchor=anchor, tags="win")
        self._wins.append((item, place))
        self._layout()
        return item

    def set_icon(self, kind: str):
        if kind != self.icon_kind:
            self.icon_kind, self._icon_last = kind, -1
            self._show_icon()

    def _show_icon(self):
        if self.icon_kind is None:
            return
        i = int(self.t * ICON_FPS) % ICON_N
        if i != self._icon_last:
            self._icon_last = i
            self.itemconfigure(self.t_icon, image=frames(self.icon_kind, 52)[i])

    def set_info(self, title=None, sub=None, cond=None, temp=None, temp_label=None):
        for item, val in ((self.t_title, title), (self.t_sub, sub), (self.t_cond, cond),
                          (self.t_temp, temp), (self.t_tlab, temp_label)):
            if val is not None:
                self.itemconfigure(item, text=val)

    # ------------------------------------------------------------------ events
    def _on_theme(self, _pal, _final):
        self._dirty = True

    def _on_resize(self, e):
        if e.width < 50:
            return
        self.W, self.H = e.width, e.height
        self._layout()
        self._dirty = True

    def _layout(self):
        W, H = self.W, self.H
        strip = H / N_SKY
        for i, s in enumerate(self.sky):
            self.coords(s, 0, int(i * strip), W, int((i + 1) * strip) + 1)
        self.coords(self.panel_a, *round_rect(16, 14, PANEL_A_R, H - 14, 18))
        bw = 306
        self.coords(self.panel_b, *round_rect(W - 16 - bw, 14, W - 16, 64, 18))
        for item, place in self._wins:
            self.coords(item, *place(W, H))
        self.tag_raise("ui")
        self.tag_raise("win")

    @property
    def sun_pos(self):
        return self.W - 170, 124

    def _on_motion(self, e):
        self.mx, self.my = e.x, e.y
        self.par = clamp((e.x / max(self.W, 1)) - 0.5, -0.5, 0.5)
        sx, sy = self.sun_pos
        over = math.hypot(e.x - sx, e.y - sy) < 46 or self._cloud_at(e.x, e.y) is not None
        self.configure(cursor="hand2" if over else "")

    def _on_leave(self, _e):
        self.mx = self.my = self._pmx = self._pmy = None

    def _cloud_at(self, x, y):
        for c in self.clouds:
            if c["vis"] > 0.35 and abs(x - c["x"]) < c["size"] * 52 and abs(y - c["y"]) < c["size"] * 28:
                return c
        return None

    def _on_click(self, e):
        x, y = e.x, e.y
        cloud = self._cloud_at(x, y)
        sx, sy = self.sun_pos
        if math.hypot(x - sx, y - sy) < 46:
            self.sun_pulse = 1.0
        elif cloud is not None:
            self.shower = 3.5
            if self.theme.cur["bolt"] > 0.5:
                self._lightning()
        self.burst(x, y)

    def burst(self, x, y):
        """A gust from (x, y): scatter the leaves nearby and blow a few fresh ones out of the spot."""
        for lf in self.leaves:
            dx, dy = lf["x"] - x, lf["y"] - y
            d = math.hypot(dx, dy) or 1.0
            if d < 200:
                f = 1 - d / 200
                lf["vx"] += dx / d * 300 * f
                lf["vy"] += dy / d * 300 * f - 140 * f
        pool = sorted((lf for lf in self.leaves if lf["on"]), key=lambda lf: lf["y"], reverse=True)[:6]
        for lf in pool:
            ang = self.rng.uniform(-math.pi, 0)
            lf["x"], lf["y"] = x + self.rng.uniform(-8, 8), y + self.rng.uniform(-8, 8)
            lf["vx"], lf["vy"] = math.cos(ang) * 190, math.sin(ang) * 190
        self.gust += 120 * (1 if x < self.W / 2 else -1)

    def _lightning(self):
        self.flash, self.flash2 = 1.0, 0.0
        x, pts = self.rng.uniform(self.W * 0.25, self.W * 0.9), []
        y = 30
        while y < self.H + 10:
            pts += [x, y]
            x += self.rng.uniform(-18, 18)
            y += self.rng.uniform(18, 34)
        self.coords(self.bolt, *pts)
        self.next_bolt = self.rng.uniform(3.5, 8.0)

    # ------------------------------------------------------------------ animation
    def step(self, dt, now):
        try:
            if not self.winfo_ismapped():
                return
        except tk.TclError:
            return
        pal = self.theme.cur
        if self._dirty:
            self.itemconfigure(self.t_cond, fill=pal["accent_dim"])
        self.t += dt
        self._show_icon()
        self._track_mouse(dt)
        self.gust *= math.exp(-dt * 1.6)
        self.shower = max(0.0, self.shower - dt)
        self.sun_pulse = max(0.0, self.sun_pulse - dt * 1.4)
        self.par_s = lerp(getattr(self, "par_s", 0.0), self.par, min(1.0, dt * 3.0))
        self._sky(pal, dt)
        self._draw_sun(pal)
        self._draw_shimmer(pal)
        self._draw_funnel(pal)
        self._draw_clouds(pal, dt)
        self._draw_spiral(pal, dt)
        self._draw_fog(pal, dt)
        self._draw_streaks(pal, dt)
        self._draw_rain(pal, dt)
        self._draw_water(pal, dt)
        self._draw_leaves(pal, dt)
        self._dirty = False

    def _track_mouse(self, dt):
        if self.mx is None or self._pmx is None or dt <= 0:
            self.pvx *= 0.8
            self.pvy *= 0.8
        else:
            self.pvx = lerp(self.pvx, (self.mx - self._pmx) / dt, 0.4)
            self.pvy = lerp(self.pvy, (self.my - self._pmy) / dt, 0.4)
        self._pmx, self._pmy = self.mx, self.my

    def _sky(self, pal, dt):
        if self.theme.cur["bolt"] > 0.5:
            self.next_bolt -= dt
            if self.next_bolt <= 0:
                self._lightning()
        if self.flash > 0:
            if self.flash < 0.55 and self.flash2 == 0.0:
                self.flash2 = 1.0                               # quick double-flicker
                self.flash = 0.9
            self.flash = max(0.0, self.flash - dt * 3.2)
        k = self.flash * 0.55
        top, bot = pal["sky_top"], pal["sky_bot"]
        for i, item in enumerate(self.sky):
            col = mix(mix(top, bot, i / (N_SKY - 1)), "#ffffff", k)
            if col != self._sky_cache[i]:
                self._sky_cache[i] = col
                self.itemconfigure(item, fill=col)
        self.itemconfigure(self.bolt, state="normal" if self.flash > 0.35 else "hidden")
        if bot != self._bg:
            self._bg = bot
            self.configure(bg=bot)

    def _sky_at(self, y, pal):
        return mix(pal["sky_top"], pal["sky_bot"], clamp(y / self.H))

    def _show(self, name, items, on):
        """Show/hide a group of canvas items, only touching Tk when the state actually changes."""
        if self._vis.get(name) != on:
            self._vis[name] = on
            for it in items:
                self.itemconfigure(it, state="normal" if on else "hidden")

    @staticmethod
    def _ray(ang, r0, r1, half):
        """A tapered ray (a long thin triangle with a rounded base) as polygon coordinates."""
        ux, uy = math.cos(ang), math.sin(ang)
        px, py = -uy, ux
        return [ux * r0 + px * half, uy * r0 + py * half, ux * r1, uy * r1,
                ux * r0 - px * half, uy * r0 - py * half, ux * (r0 - half * 0.7), uy * (r0 - half * 0.7)]

    def _draw_sun(self, pal):
        sx, sy = self.sun_pos
        a = clamp((pal["sun_a"] - 0.1) / 0.9)            # fully hidden in overcast, fades smoothly in between
        shown = a > 0.02 or self.sun_pulse > 0
        self._show("sun", self.sun_items, shown)
        if not shown:
            return
        pulse, heat, t = self.sun_pulse, pal["heat"], self.t
        r = (23 + 5 * pulse) * (1 + 0.30 * heat)
        sky, sun = self._sky_at(sy, pal), pal["sun"]
        hot = mix(sun, "#ff6a00", 0.35 * heat)
        # soft halo: one transparent radial-gradient image, strength and tint follow the mood (no ring, no edge)
        level = int(round(clamp(a * (0.62 + 0.25 * pulse + 0.2 * heat)) * 10))
        tint = mix(mix(sun, "#ff6a00", 0.35 * round(heat * 4) / 4), "#fff1bf", 0.45)
        key = (tint, level)
        if key != self._halo_key:
            self._halo_key = key
            self.itemconfigure(self.halo, image=halo_image(tint, level))
        self.coords(self.halo, sx, sy)
        # two rings of tapered rays turning in opposite directions; the long ones breathe
        spin = t * (0.30 + 1.4 * pulse)
        c_long, c_short = mix(sky, hot, a * 0.92), mix(sky, mix(hot, "#fff3b0", 0.4), a * 0.75)
        for i, ray in enumerate(self.rays_long):
            tip = r * (2.3 + 0.2 * math.sin(t * 2.2 + i * 1.3) + 0.6 * pulse + 0.5 * heat)
            self.coords(ray, *[(sx + x) if n % 2 == 0 else (sy + x) for n, x in enumerate(self._ray(spin + i * math.pi / 4, r * 1.3, tip, r * 0.15))])
            self.itemconfigure(ray, fill=c_long)
        for i, ray in enumerate(self.rays_short):
            tip = r * (1.82 + 0.12 * math.sin(t * 2.7 + i) + 0.3 * pulse + 0.25 * heat)
            self.coords(ray, *[(sx + x) if n % 2 == 0 else (sy + x) for n, x in enumerate(self._ray(-spin * 0.6 + math.pi / 8 + i * math.pi / 4, r * 1.3, tip, r * 0.095))])
            self.itemconfigure(ray, fill=c_short)
        # core: rim, body and a glossy highlight
        for it, rad, off, col in ((self.core[0], r, 0.0, mix(hot, "#d9780a", 0.3)), (self.core[1], r * 0.84, 0.0, hot),
                                  (self.core[2], r * 0.46, -r * 0.14, mix(hot, "#fff6c9", 0.65))):
            self.coords(it, sx + off - rad, sy + off - rad, sx + off + rad, sy + off + rad)
            self.itemconfigure(it, fill=mix(sky, col, a))

    def _draw_shimmer(self, pal):
        heat = pal["heat"]
        on = heat > 0.02
        self._show("shimmer", self.shimmer, on)
        if not on:
            return
        W, H, t = self.W, self.H, self.t
        for k, ln in enumerate(self.shimmer):
            y0 = H * (0.64 + 0.05 * k)
            pts = []
            for x in range(-10, int(W) + 30, 26):
                pts += [x, y0 + math.sin(x * 0.03 + t * 2.4 + k * 1.7) * (2.0 + 2.5 * heat) + math.sin(x * 0.011 - t * 1.1) * 3]
            self.coords(ln, *pts)
            self.itemconfigure(ln, fill=mix(self._sky_at(y0, pal), "#ffffff", 0.32 * heat))

    # ---- tornado -----------------------------------------------------------------------------------------
    def _funnel_x(self, y, t=None):
        """x of the funnel's axis at height y: it sways more near the ground and wanders across the scene."""
        t = self.t if t is None else t
        k = clamp((y - 6) / max(self.H - 28, 1))
        return self.W * 0.70 + math.sin(t * 0.33) * 70 + math.sin(k * 3.4 + t * 1.5) * 20 * (0.4 + k)

    @staticmethod
    def _funnel_rx(k):
        return 7 + 74 * (1 - k) ** 1.25

    def _draw_funnel(self, pal):
        f = pal["funnel"]
        on = f > 0.02
        self._show("funnel", [*self.funnel, *self.dust], on)
        if not on:
            return
        H, t = self.H, self.t
        for i, it in enumerate(self.funnel):
            k = i / (N_FUNNEL - 1)
            y = 4 + k * (H - 26)
            x, rx = self._funnel_x(y), self._funnel_rx(k)
            self.coords(it, x - rx, y - 9, x + rx, y + 9)
            sky = self._sky_at(y, pal)
            swirl = 0.5 + 0.5 * math.sin(k * 15 - t * 10)         # bands rotate: dark/light alternation travelling up
            self.itemconfigure(it, fill=mix(sky, mix("#3b3d31", "#a9a78c", swirl * 0.8 + 0.1 * k), 0.8 * f))
        x0 = self._funnel_x(H - 22)
        for j, it in enumerate(self.dust):
            rr = 18 + j * 13 + 4 * math.sin(t * 5 + j)
            self.coords(it, x0 - rr * 1.5, H - 20 - rr * 0.28, x0 + rr * 1.5, H - 14 + rr * 0.12)
            self.itemconfigure(it, fill=mix(self._sky_at(H - 20, pal), pal["water"] if j == 0 else "#8a7a58", 0.45 * f))

    # ---- typhoon -----------------------------------------------------------------------------------------
    def _draw_spiral(self, pal, dt):
        f = pal["spiral"]
        on = f > 0.02
        self._show("spiral", [*(i for pair in self.arms for i in pair), *self.eye], on)
        if not on:
            return
        self.spin -= dt * 0.9
        cx, cy = self.W - 215, self.H * 0.52
        sky = self._sky_at(cy, pal)
        wide, narrow = mix(sky, pal["cloud_shade"], 0.85 * f), mix(sky, "#e9eef6", 0.7 * f)
        for k, (wi, na) in enumerate(self.arms):
            pts = []
            base = self.spin + k * 2 * math.pi / N_ARMS
            for i in range(N_ARM_PTS):
                u = i / (N_ARM_PTS - 1)
                r = 14 + 160 * u ** 1.15
                ang = base + r * 0.032
                pts += [cx + math.cos(ang) * r, cy + math.sin(ang) * r * 0.82]
            self.coords(wi, *pts)
            self.coords(na, *pts)
            self.itemconfigure(wi, fill=wide)
            self.itemconfigure(na, fill=narrow)
        self.coords(self.eye[0], cx - 13, cy - 11, cx + 13, cy + 11)
        self.coords(self.eye[1], cx - 21, cy - 18, cx + 21, cy + 18)
        self.itemconfigure(self.eye[0], fill=mix(sky, "#1c2030", 0.5 * f))
        self.itemconfigure(self.eye[1], outline=narrow)

    # ---- fog ---------------------------------------------------------------------------------------------
    def _draw_fog(self, pal, dt):
        f = pal["fog"]
        on = f > 0.02
        self._show("fog", [i for b in self.fog for i in b["ids"]], on)
        if not on:
            return
        W, H = self.W, self.H
        for b in self.fog:
            b["x"] += b["sp"] * dt * (1 + self.gust * 0.01)
            if b["x"] - b["w"] > W:
                b["x"] = -b["w"] * 0.6
            y = b["y"] * H
            for j, it in enumerate(b["ids"]):                      # outer ring faintest, core most opaque
                k = 1.0 - j * 0.28
                w, h = b["w"] * k * 0.5, b["h"] * k * 0.5
                self.coords(it, b["x"] - w, y - h, b["x"] + w, y + h)
                self.itemconfigure(it, fill=mix(self._sky_at(y, pal), "#ffffff", f * (0.22 + 0.14 * j)))

    # ---- wind streaks ------------------------------------------------------------------------------------
    def _draw_streaks(self, pal, dt):
        f = pal["streak"]
        on = f > 0.02
        self._show("streaks", [s["id"] for s in self.streaks], on)
        if not on:
            return
        W = self.W
        for s in self.streaks:
            s["x"] += s["sp"] * f * dt + self.gust * dt
            if s["x"] - s["ln"] > W:
                s["x"] = -20
                s["y"] = self.rng.uniform(10, self.H - 10)
            ln = s["ln"] * (0.5 + 0.5 * f)
            self.coords(s["id"], s["x"], s["y"], s["x"] - ln, s["y"] - ln * 0.05)
            self.itemconfigure(s["id"], fill=mix(self._sky_at(s["y"], pal), "#ffffff", 0.85 * min(f, 1.0)))

    # ---- flood -------------------------------------------------------------------------------------------
    def _draw_water(self, pal, dt):
        f = pal["flood"]
        on = f > 0.02
        self._show("water", [self.water_back, self.water, self.foam, *(g["id"] for g in self.glints)], on)
        for b in self.boats:
            for it in b["ids"]:
                self.itemconfigure(it, state="normal" if on else "hidden")
        if not on:
            return
        W, H, t = self.W, self.H, self.t
        surf = H - f * H * 0.36
        xs = list(range(-12, int(W) + 34, 22))

        def wave(x, ph=0.0, amp=1.0):
            return amp * (math.sin(x * 0.021 + t * 1.3 + ph) * 4.0 + math.sin(x * 0.047 - t * 2.1 + ph) * 2.0)

        front = [c for x in xs for c in (x, surf + wave(x))]
        back = [c for x in xs for c in (x, surf - 7 + wave(x, 1.9, 0.8))]
        self.coords(self.water, *front, xs[-1], H + 4, xs[0], H + 4)
        self.coords(self.water_back, *back, xs[-1], H + 4, xs[0], H + 4)
        self.coords(self.foam, *front)
        water = pal["water"]
        self.itemconfigure(self.water, fill=mix(water, "#2a6f93", 0.28))
        self.itemconfigure(self.water_back, fill=mix(self._sky_at(surf, pal), mix(water, "#5b97b4", 0.3), 0.8))
        self.itemconfigure(self.foam, fill="#f4f1e4", width=3)
        for g in self.glints:                                        # sun-glints sliding over the swell
            g["x"] += g["sp"] * dt
            if g["x"] > W + 40:
                g["x"] = -40
            gy = surf + 6 + g["y"] * (H - surf - 10)
            self.coords(g["id"], g["x"], gy, g["x"] + g["ln"], gy - 0.5)
            self.itemconfigure(g["id"], fill=mix(water, "#ffffff", 0.55))
        for b in self.boats:                                        # leaves drift across, bobbing on the swell
            b["x"] += b["sp"] * dt
            if b["x"] > W + 30:
                b["x"] = -30
            fill = pal[f"leaf{b['ci']}"]
            y = surf + wave(b["x"]) - 3
            poly, vein = b["ids"]
            pc, vc = leaf_coords(b["x"], y, b["size"], 1.5 + math.sin(t * 1.4 + b["ph"]) * 0.25, 0.7)
            self.coords(poly, *pc)
            self.coords(vein, *vc)
            self.itemconfigure(poly, fill=fill)
            self.itemconfigure(vein, fill=mix(fill, "#000000", 0.25))

    def _draw_clouds(self, pal, dt):
        wind = pal["wind"]
        for c in self.clouds:
            c["x"] += c["speed"] * (0.5 + 2.2 * wind) * c["depth"] * dt + self.gust * 0.12 * dt
            if c["x"] > self.W + 90:
                c["x"] = -90
            elif c["x"] < -100:
                c["x"] = self.W + 80
            vis = clamp((pal["cover"] - c["th"]) / 0.18)
            c["vis"] = vis
            if vis <= 0.01:
                if c["col"] != "off":
                    for it in (c["base"], *c["puffs"]):
                        self.itemconfigure(it, state="hidden")
                    c["col"] = "off"
                continue
            if c["col"] == "off":
                for it in (c["base"], *c["puffs"]):
                    self.itemconfigure(it, state="normal")
                c["col"] = None
            sky = self._sky_at(c["y"], pal)
            body = mix(sky, mix(pal["cloud"], pal["cloud_shade"], 0.45 * (1 - c["depth"])), vis)
            shade = mix(sky, mix(pal["cloud"], pal["cloud_shade"], 0.55 + 0.45 * pal["dark"]), vis)
            key = (body, shade)
            px = c["x"] + self.par_s * c["depth"] * 46
            s = c["size"] * 40 * (0.8 + 0.2 * c["depth"])
            bob = math.sin(self.t * 0.6 + c["th"] * 9) * 2.0
            y = c["y"] * lerp(1.0, 0.42, clamp(pal["funnel"])) + bob
            self.coords(c["base"], px - s * 1.15, y + s * 0.02, px + s * 1.15, y + s * 0.5)
            for it, (dx, dy, rx, ry) in zip(c["puffs"], PUFFS):
                self.coords(it, px + dx * s - rx * s, y + dy * s - ry * s, px + dx * s + rx * s, y + dy * s + ry * s)
            if c["col"] != key:
                c["col"] = key
                self.itemconfigure(c["base"], fill=shade)
                for it in c["puffs"]:
                    self.itemconfigure(it, fill=body)

    def _draw_rain(self, pal, dt):
        level = clamp(pal["rain"] + (0.55 if self.shower > 0 else 0.0))
        n_on = int(level * N_DROPS)
        slant = pal["wind"] * 120 + self.gust * 0.8
        col = mix(pal["sky_bot"], pal["rain_col"], 0.9)
        mouse = self.mx is not None
        for i, d in enumerate(self.drops):
            should = i < n_on
            if should != d["on"]:
                d["on"] = should
                self.itemconfigure(d["id"], state="normal" if should else "hidden")
            if not should:
                continue
            d["y"] += d["sp"] * dt
            d["x"] += (slant * d["d"]) * dt
            if mouse and abs(d["x"] - self.mx) < 70 and abs(d["y"] - self.my) < 70:
                d["x"] += self.pvx * 0.05 * dt * 30
            if d["y"] > self.H + 12 or d["x"] > self.W + 30:
                d["y"] = self.rng.uniform(-30, -4)
                d["x"] = self.rng.uniform(-40, self.W)
            tail = d["len"] / d["sp"]
            self.coords(d["id"], d["x"], d["y"], d["x"] - slant * d["d"] * tail, d["y"] - d["len"])
            self.itemconfigure(d["id"], fill=col, width=2 if d["d"] > 0.8 else 1)

    def _draw_leaves(self, pal, dt):
        wind_px = pal["wind"] * 85 + self.gust
        n_on = int(11 + 15 * min(pal["wind"], 1.0))
        for i, lf in enumerate(self.leaves):
            on = i < n_on
            if on != lf["on"]:
                lf["on"] = on
                state = "normal" if on else "hidden"
                self.itemconfigure(lf["ids"][0], state=state)
                self.itemconfigure(lf["ids"][1], state=state)
            if not on:
                continue
            fill = pal[f"leaf{lf['ci']}"]
            if lf["col"] != fill:
                lf["col"] = fill
                self.itemconfigure(lf["ids"][0], fill=fill)
                self.itemconfigure(lf["ids"][1], fill=mix(fill, "#000000", 0.25))
            lf["ph"] += dt * lf["fr"] * (1.4 + 2.0 * pal["wind"])
            tvx = wind_px * lf["depth"] + math.sin(lf["ph"]) * 30 * lf["depth"]
            tvy = (34 + 24 * lf["depth"]) * (1 + 0.5 * pal["wind"])
            k = min(1.0, dt * 2.0)
            lf["vx"] += (tvx - lf["vx"]) * k
            lf["vy"] += (tvy - lf["vy"]) * k
            if self.mx is not None:
                dx, dy = lf["x"] - self.mx, lf["y"] - self.my
                d2 = dx * dx + dy * dy
                if d2 < 110 * 110:
                    f = 1 - math.sqrt(d2) / 110
                    lf["vx"] += self.pvx * f * 0.12 + (dx / (math.sqrt(d2) + 1)) * 40 * f
                    lf["vy"] += self.pvy * f * 0.08
            lf["x"] += lf["vx"] * dt
            lf["y"] += lf["vy"] * dt
            lf["rot"] += (lf["spin"] + lf["vx"] * 0.004) * dt
            if lf["y"] > self.H + 30 or lf["x"] > self.W + 50 or lf["x"] < -50:
                lf["y"] = self.rng.uniform(-40, -10)
                lf["x"] = self.rng.uniform(-20, self.W + 20)
                lf["vx"], lf["vy"] = 0.0, 0.0
            flip = 0.25 + 0.75 * abs(math.cos(lf["ph"] * 1.3))
            px = lf["x"] + self.par_s * lf["depth"] * 26
            py = lf["y"]
            fn = pal["funnel"]
            if fn > 0.02 and i < 18:                    # tornado: debris spirals up the funnel
                k = ((i / 18) + self.t * 0.07 * (1 + (i % 3) * 0.4)) % 1.0
                yy = (self.H - 26) - k * (self.H - 40)
                kk = clamp((yy - 4) / (self.H - 26))
                th = self.t * (5.5 - 2.5 * kk) + i * 1.7
                ox = self._funnel_x(yy) + math.cos(th) * (self._funnel_rx(kk) * 1.25 + 8)
                oy = yy + math.sin(th) * 6
                px, py = lerp(px, ox, clamp(fn)), lerp(py, oy, clamp(fn))
                lf["rot"] += dt * 6 * fn
            move_leaf(self, lf["ids"], px, py, lf["size"] * (0.75 + 0.25 * lf["depth"]), lf["rot"], flip)

"""Overview tab: KPI cards, the 7-day forecast strip, temperature outlook chart, insights and rainfall.
"""
from __future__ import annotations

import datetime as dt

import customtkinter as ctk
import pandas as pd

import weatherlab as wc
from .icons import AnimatedIcon, icon_for, ui_icon
from .motion import Tween, count_to, mix
from .theme import effective_precip
from .widgets import T, MC, font, style_ax, date_axis, f1, Hover, Card, ChartCard, hover_card


class OverviewMixin:
    """Overview tab: KPI cards, 7-day strip, temperature outlook, insights and rainfall."""

    def _build_overview(self, tab):
        self.ov_empty = self.empty_state(tab, "Not enough history yet", "", "Fetch weather history", self.refresh_data)
        self.ov_empty.grid(row=0, column=0, sticky="nsew")
        self.ov = ctk.CTkScrollableFrame(tab, fg_color="transparent", corner_radius=0)
        self.ov.grid(row=0, column=0, sticky="nsew")
        self.ov.grid_columnconfigure((0, 1, 2, 3), weight=1, uniform="kpi")
        self.kpis = []
        for i, (title, icon) in enumerate([("LAST OBSERVED", "thermometer"), ("TOMORROW", "trending-up"),
                                           ("RAIN · NEXT 7 DAYS", "droplets"), ("FORECAST SKILL", "gauge")]):
            c = Card(self.ov)
            c.grid(row=0, column=i, sticky="nsew", padx=(0 if i == 0 else 6, 0 if i == 3 else 6), pady=(0, 12))
            ctk.CTkLabel(c, text="  " + title, image=ui_icon(icon, "ink", 15), compound="left", font=font(10, True),
                         text_color=T["faint"], anchor="w").pack(fill="x", padx=18, pady=(14, 0))
            v = ctk.CTkLabel(c, text="–", font=font(30, True), text_color=T["text"], anchor="w")
            v.pack(fill="x", padx=18)
            s = ctk.CTkLabel(c, text="", font=font(11), text_color=T["muted"], anchor="w", justify="left", wraplength=230)
            s.pack(fill="x", padx=18, pady=(0, 14))
            self.kpis.append((v, s))
        strip = Card(self.ov)
        strip.grid(row=1, column=0, columnspan=4, sticky="ew", pady=(0, 12))
        strip.grid_columnconfigure(tuple(range(7)), weight=1, uniform="day")
        self.strip_title = ctk.CTkLabel(strip, text="7-day forecast", font=font(14, True), text_color=T["text"], anchor="w")
        self.strip_title.grid(row=0, column=0, columnspan=7, sticky="w", padx=18, pady=(14, 8))
        self.days = []
        for i in range(7):
            f = ctk.CTkFrame(strip, fg_color=T["surface2"], corner_radius=12)
            f.grid(row=1, column=i, sticky="ew", padx=(14 if i == 0 else 4, 14 if i == 6 else 4), pady=(0, 16))
            d = ctk.CTkLabel(f, text="", font=font(12, True), text_color=T["text"])
            d.pack(pady=(12, 0))
            dd = ctk.CTkLabel(f, text="", font=font(10), text_color=T["muted"])
            dd.pack()
            cv = AnimatedIcon(f, self.ticker, "sun", 66, bg=T["surface2"])
            cv.pack(pady=2)
            hi = ctk.CTkLabel(f, text="", font=font(20, True), text_color=T["text"])
            hi.pack()
            lo = ctk.CTkLabel(f, text="", font=font(13), text_color=T["muted"])
            lo.pack()
            rp = ctk.CTkLabel(f, text="", font=font(12, True), text_color=T["text"])
            rp.pack(pady=(6, 0))
            rn = ctk.CTkLabel(f, text="", font=font(11), text_color=T["muted"])
            rn.pack(pady=(0, 12))
            self.days.append(dict(d=d, dd=dd, cv=cv, hi=hi, lo=lo, rp=rp, rn=rn, f=f))
            # hovering a day card lifts its colour and speeds up the icon's animation
            hover_card(f, lambda: T["accent_soft"], T["surface2"], on_change=cv.hover)
            cv.bind("<Enter>", lambda _e, c=cv: c.hover(True), add="+")
        self.ov_chart = ChartCard(self.ov, "Temperature outlook", "", height=300)
        self.ov_chart.grid(row=2, column=0, columnspan=4, sticky="ew", pady=(0, 12))
        self.insights = Card(self.ov)
        self.insights.grid(row=3, column=0, columnspan=2, sticky="nsew", padx=(0, 6))
        ctk.CTkLabel(self.insights, text="What's changing", font=font(14, True), text_color=T["text"], anchor="w").pack(
            fill="x", padx=18, pady=(14, 6))
        self.insights_body = ctk.CTkFrame(self.insights, fg_color="transparent")
        self.insights_body.pack(fill="both", expand=True, padx=18, pady=(0, 14))
        self.rain_chart = ChartCard(self.ov, "Rainfall", "Observed vs. forecast, mm per day", height=250)
        self.rain_chart.grid(row=3, column=2, columnspan=2, sticky="nsew", padx=(6, 0))

    def render_overview(self):
        a = self.analysis
        self.refresh_hero()
        if a is None:
            self.set_empty(self.ov_empty, *self._placeholder())
            return
        self._empty_msg = ""
        self.ov.lift()
        m = self.shown_model()
        fc, hist = a.forecasts[m], a.history
        last = hist.iloc[-1]
        today = pd.Timestamp(dt.date.today())
        color = MC[m]
        sc = a.scores
        # KPIs
        v, s = self.kpis[0]
        self._count(v, last["temp_mean"], lambda x: f1(x, "°"))
        s.configure(text=f"High {f1(last['temp_max'], '°')}  ·  Low {f1(last['temp_min'], '°')}\n{hist.index[-1]:%a %d %b %Y}")
        d1 = fc["temp_mean"].iloc[0] - last["temp_mean"]
        v, s = self.kpis[1]
        self._count(v, fc["temp_mean"].iloc[0], lambda x: f1(x, "°"))
        s.configure(text=f"{'▲' if d1 > 0.05 else '▼' if d1 < -0.05 else '■'} {abs(d1):.1f}° vs last observed\n"
                         f"80% range {fc['temp_mean_lo'].iloc[0]:.1f}° – {fc['temp_mean_hi'].iloc[0]:.1f}°")
        wet = float(fc["rain_prob"].sum())
        v, s = self.kpis[2]
        self._count(v, fc["precip"].sum(), lambda x: f"{x:.0f} mm")
        s.configure(text=f"≈ {wet:.1f} wet days  ·  {fc['rain_prob'].iloc[0] * 100:.0f}% chance tomorrow\n"
                         f"last 7 days: {hist['precip'].iloc[-7:].sum():.0f} mm")
        skill = sc.loc[m, "Skill vs persistence"]
        v, s = self.kpis[3]
        self._count(v, skill, lambda x: f"{x:+.0f}%")
        s.configure(text=("▲ better than" if skill > 0 else "▼ worse than") + f" 'tomorrow = today'\n{m} · {a.n_origins}-day back-test")
        # strip
        self.strip_title.configure(text=f"7-day forecast  ·  {m}" + ("  (auto)" if self.model_choice == "Auto" else ""))
        for i, (d, row) in enumerate(zip(self.days, fc.iterrows())):
            ts, r = row
            name = "Today" if ts == today else "Tomorrow" if ts == today + pd.Timedelta(days=1) else f"{ts:%a}"
            d["d"].configure(text=name)
            d["dd"].configure(text=f"{ts:%d %b}")
            d["cv"].set_kind(icon_for(effective_precip(r["precip"], r["rain_prob"]), r["humidity"], r["wind"], r["temp_max"]))
            d["hi"].configure(text=f"{r['temp_max']:.0f}°")
            d["lo"].configure(text=f"{r['temp_min']:.0f}°")
            d["rp"].configure(text=f"{r['rain_prob'] * 100:.0f}% rain")
            d["rn"].configure(text=f"{r['precip']:.1f} mm")
            self._wave(d["f"], d["cv"], i)
        # insights
        for w in self.insights_body.winfo_children():
            w.destroy()
        for head, detail in wc.build_insights(hist, fc):
            row = ctk.CTkFrame(self.insights_body, fg_color="transparent")
            row.pack(fill="x", pady=(0, 8))
            ctk.CTkFrame(row, width=3, height=34, corner_radius=2, fg_color=color).pack(side="left", padx=(0, 10), fill="y")
            t = ctk.CTkFrame(row, fg_color="transparent")
            t.pack(side="left", fill="x", expand=True)
            ctk.CTkLabel(t, text=head, font=font(12, True), text_color=T["text"], anchor="w").pack(fill="x")
            ctk.CTkLabel(t, text=detail, font=font(11), text_color=T["muted"], anchor="w", justify="left", wraplength=360).pack(fill="x")
        # charts
        cal = a.calibration
        held = f" - it held on {cal.coverage.loc[m, 'temp_mean'] * 100:.0f}% of unseen back-test days" if cal is not None else ""
        self.ov_chart.set_text(sub=f"Daily mean temperature · shaded band = calibrated 80% range{held}")
        self.rain_chart.set_text(sub="Observed vs. forecast, mm per day · dots = chance of a wet day (≥ 1 mm) · whiskers = top of the 80% range")
        self.ov_chart.draw(lambda fig, card: self._draw_outlook(fig, card, hist, fc, m, color))
        self.rain_chart.draw(lambda fig, card: self._draw_rain(fig, card, hist, fc, color))

    def _count(self, label, value, fmt):
        """KPI numbers roll from their previous value to the new one."""
        if pd.isna(value):
            label.configure(text="–")
        else:
            count_to(self.ticker, label, float(value), fmt)

    def _wave(self, card, icon, i):
        """On every refresh the day cards flash the mood colour left-to-right, then settle."""
        base, hi = T["surface2"], T["accent_soft"]

        def paint(e):
            col = mix(hi, base, e)
            card.configure(fg_color=col)
            icon.configure(bg=col)

        Tween(self.ticker, 0.7, paint, delay=0.05 * i)

    def _draw_outlook(self, fig, card, hist, fc, m, color):
        ax = fig.add_subplot(111)
        style_ax(ax)
        h = hist.iloc[-24:]
        ax.fill_between(h.index, h["temp_min"], h["temp_max"], color=T["obs"], alpha=0.10, lw=0, label="Observed daily range")
        ax.plot(h.index, h["temp_mean"], color=T["obs"], lw=2, label="Observed mean")
        x = [h.index[-1], *fc.index]
        y = [h["temp_mean"].iloc[-1], *fc["temp_mean"]]
        ax.axvspan(h.index[-1], fc.index[-1] + pd.Timedelta(hours=12), color=color, alpha=0.05, lw=0)
        ax.fill_between(fc.index, fc["temp_mean_lo"], fc["temp_mean_hi"], color=color, alpha=0.22, lw=0, label="80% interval")
        ax.plot(x, y, color=color, lw=2.4, ls=(0, (1, 0)), marker="o", ms=6, mec=T["surface"], mew=1.5, label=f"{m} forecast")
        ax.legend(loc="upper left", ncol=4, bbox_to_anchor=(0, 1.1))
        date_axis(ax)
        idx = h.index.append(fc.index)
        obs = h["temp_mean"].reindex(idx)
        rng = h[["temp_min", "temp_max"]].reindex(idx)
        pred = fc["temp_mean"].reindex(idx)
        lo, hi = fc["temp_mean_lo"].reindex(idx), fc["temp_mean_hi"].reindex(idx)
        Hover(card, ax, idx, [
            ("Observed", lambda i: f"{obs.iloc[i]:.1f}°C" if pd.notna(obs.iloc[i]) else None),
            ("Range", lambda i: f"{rng.iloc[i, 0]:.1f} – {rng.iloc[i, 1]:.1f}°C" if pd.notna(rng.iloc[i, 0]) else None),
            ("Forecast", lambda i: f"{pred.iloc[i]:.1f}°C" if pd.notna(pred.iloc[i]) else None),
            ("80% interval", lambda i: f"{lo.iloc[i]:.1f} – {hi.iloc[i]:.1f}°C" if pd.notna(lo.iloc[i]) else None),
        ])

    def _draw_rain(self, fig, card, hist, fc, color):
        ax = fig.add_subplot(111)
        style_ax(ax)
        h = hist.iloc[-14:]
        ax.bar(h.index, h["precip"], width=0.7, color=T["faint"], label="Observed")
        ax.bar(fc.index, fc["precip"], width=0.7, color=color, label="Forecast")
        ax.vlines(fc.index, fc["precip"], fc["precip_hi"], color=color, lw=1.6, alpha=0.55)
        ax.set_ylim(bottom=0)
        ax2 = ax.twinx()                                   # chance of a wet day, 0-100%
        ax2.set_ylim(0, 100)
        ax2.plot(fc.index, fc["rain_prob"] * 100, color=T["text"], lw=1.2, ls=":", marker="o", ms=5, mec=T["surface"], mew=1.2,
                 label="Chance of rain")
        for s in ax2.spines.values():
            s.set_visible(False)
        ax2.set_yticks([0, 50, 100])
        ax2.set_yticklabels(["0%", "50%", "100%"])
        ax2.tick_params(colors=T["muted"], labelsize=8.5, length=0)
        hs, ls = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(hs + h2, ls + l2, loc="upper left", ncol=3, bbox_to_anchor=(0, 1.12))
        date_axis(ax)
        idx = h.index.append(fc.index)
        obs, pred = h["precip"].reindex(idx), fc["precip"].reindex(idx)
        top, chance = fc["precip_hi"].reindex(idx), fc["rain_prob"].reindex(idx)
        Hover(card, ax2, idx, [("Observed", lambda i: f"{obs.iloc[i]:.1f} mm" if pd.notna(obs.iloc[i]) else None),   # ax2 is the top axes, so it gets the mouse events
                              ("Forecast", lambda i: f"{pred.iloc[i]:.1f} mm" if pd.notna(pred.iloc[i]) else None),
                              ("80% range", lambda i: f"0 – {top.iloc[i]:.1f} mm" if pd.notna(top.iloc[i]) else None),
                              ("Chance of rain", lambda i: f"{chance.iloc[i] * 100:.0f}%" if pd.notna(chance.iloc[i]) else None)])

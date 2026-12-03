"""History tab (what happened) and Models tab (how well the models predict it).
"""
from __future__ import annotations

import customtkinter as ctk
import pandas as pd

import weatherlab as wc
from .widgets import T, MC, font, style_ax, date_axis, Hover, Card, ChartCard


class HistoryMixin:
    """History tab: pick a variable and range, see stats plus a daily / 7-day-average chart."""

    HIST_VARS = [("Mean temp", "temp_mean"), ("High", "temp_max"), ("Low", "temp_min"), ("Humidity", "humidity"),
                 ("Rain", "precip"), ("Wind", "wind"), ("Pressure", "pressure")]

    def _build_history(self, tab):
        self.hi_empty = self.empty_state(tab, "No readings yet", "Fetch history or add a reading on the Data tab.",
                                         "Fetch weather history", self.refresh_data)
        self.hi_empty.grid(row=0, column=0, sticky="nsew")
        self.hi = ctk.CTkFrame(tab, fg_color="transparent")
        self.hi.grid(row=0, column=0, sticky="nsew")
        self.hi.grid_columnconfigure(0, weight=1)
        self.hi.grid_rowconfigure(2, weight=1)
        ctl = ctk.CTkFrame(self.hi, fg_color="transparent")
        ctl.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        ctl.grid_columnconfigure(1, weight=1)
        kw = dict(height=30, corner_radius=9, fg_color=T["surface"], selected_color=T["accent_soft"],
                  selected_hover_color=T["accent_soft"], unselected_color=T["surface"],
                  unselected_hover_color=T["surface2"], text_color=T["text"], font=font(11, True))
        self.hv_btn = ctk.CTkSegmentedButton(ctl, values=[n for n, _ in self.HIST_VARS], command=self.on_hist_var, **kw)
        self.hv_btn.grid(row=0, column=0, sticky="w")
        self.hv_btn.set("Mean temp")
        self.hr_btn = ctk.CTkSegmentedButton(ctl, values=["30 days", "90 days", "180 days", "All"],
                                             command=self.on_hist_range, **kw)
        self.hr_btn.grid(row=0, column=2, sticky="e")
        self.hr_btn.set("90 days")
        stats = ctk.CTkFrame(self.hi, fg_color="transparent")
        stats.grid(row=1, column=0, sticky="ew", pady=(0, 10))
        stats.grid_columnconfigure((0, 1, 2, 3), weight=1, uniform="hs")
        self.hstats = []
        for i, t in enumerate(["AVERAGE", "HIGHEST", "LOWEST", "CHANGE · LAST 30 DAYS"]):
            c = Card(stats)
            c.grid(row=0, column=i, sticky="ew", padx=(0 if i == 0 else 6, 0 if i == 3 else 6))
            ctk.CTkLabel(c, text=t, font=font(10, True), text_color=T["faint"], anchor="w").pack(fill="x", padx=16, pady=(12, 0))
            v = ctk.CTkLabel(c, text="–", font=font(22, True), text_color=T["text"], anchor="w")
            v.pack(fill="x", padx=16)
            s = ctk.CTkLabel(c, text="", font=font(11), text_color=T["muted"], anchor="w")
            s.pack(fill="x", padx=16, pady=(0, 12))
            self.hstats.append((v, s))
        self.hist_chart = ChartCard(self.hi, "History", "", height=330)
        self.hist_chart.grid(row=2, column=0, sticky="nsew")

    def on_hist_var(self, label):
        self.hist_var = dict(self.HIST_VARS)[label]
        self.render_history()

    def on_hist_range(self, label):
        self.hist_range = {"30 days": 30, "90 days": 90, "180 days": 180, "All": None}[label]
        self.render_history()

    def render_history(self):
        if self.raw.empty:
            self.hi_empty.lift()
            return
        self.hi.lift()
        df = self.raw.copy()
        df.index = pd.to_datetime(df["date"])
        df = df[wc.VARS].astype(float).asfreq("D")
        var = self.hist_var
        s = df[var]
        if self.hist_range:
            s = s.iloc[-self.hist_range:]
        unit = wc.UNITS[var]
        label = wc.LABELS[var]
        sv = s.dropna()
        if sv.empty:
            for v, sub in self.hstats:
                v.configure(text="–")
                sub.configure(text="")
            self.hist_chart.draw(lambda fig, card: None)
            return
        self.hstats[0][0].configure(text=f"{sv.mean():.1f} {unit}")
        self.hstats[0][1].configure(text=f"{len(sv)} days")
        self.hstats[1][0].configure(text=f"{sv.max():.1f} {unit}")
        self.hstats[1][1].configure(text=f"{sv.idxmax():%a %d %b %Y}")
        self.hstats[2][0].configure(text=f"{sv.min():.1f} {unit}")
        self.hstats[2][1].configure(text=f"{sv.idxmin():%a %d %b %Y}")
        full = df[var].dropna()
        if len(full) >= 60:
            d30 = full.iloc[-30:].mean() - full.iloc[-60:-30].mean()
            self.hstats[3][0].configure(text=f"{'▲' if d30 > 0 else '▼'} {abs(d30):.1f} {unit}")
            self.hstats[3][1].configure(text="vs the 30 days before")
        else:
            self.hstats[3][0].configure(text="–")
            self.hstats[3][1].configure(text="needs 60 days")
        self.hist_chart.set_text(f"{label} history", f"Daily values in {unit}" + (" with 7-day average" if var != "precip" else ""))

        def draw(fig, card):
            ax = fig.add_subplot(111)
            style_ax(ax)
            roll = df[var].rolling(7, min_periods=3).mean().reindex(s.index)
            if var == "precip":
                ax.bar(s.index, s.fillna(0), width=0.8, color=T["accent"], label="Daily rain")
                ax.set_ylim(bottom=0)
            else:
                ax.plot(s.index, s, color=T["faint"], lw=1.2, label="Daily")
                ax.plot(roll.index, roll, color=T["accent"], lw=2.4, label="7-day average")
            ax.legend(loc="upper left", ncol=2, bbox_to_anchor=(0, 1.08))
            date_axis(ax)
            Hover(card, ax, s.index, [(label, lambda i: f"{s.iloc[i]:.1f} {unit}" if pd.notna(s.iloc[i]) else None),
                                      ("7-day avg", lambda i: f"{roll.iloc[i]:.1f} {unit}" if pd.notna(roll.iloc[i]) else None)])
        self.hist_chart.draw(draw)


class ModelsMixin:
    """Models tab: scoreboard, drivers, error by horizon and the held-out back-test."""

    def _build_models(self, tab):
        self.mo_empty = self.empty_state(tab, "Models need history", "", "Fetch weather history", self.refresh_data)
        self.mo_empty.grid(row=0, column=0, sticky="nsew")
        self.mo = ctk.CTkScrollableFrame(tab, fg_color="transparent", corner_radius=0)
        self.mo.grid(row=0, column=0, sticky="nsew")
        self.mo.grid_columnconfigure((0, 1), weight=1, uniform="mo")
        self.mo_banner = ctk.CTkFrame(self.mo, fg_color=T["warn_soft"], corner_radius=12, border_width=1, border_color="#ecce8a")
        self.mo_banner_lbl = ctk.CTkLabel(self.mo_banner, text="", font=font(12), text_color=T["warn"], wraplength=900,
                                          justify="left", anchor="w")
        self.mo_banner_lbl.pack(fill="x", padx=16, pady=12)
        self.score_card = Card(self.mo)
        self.score_card.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(0, 12))
        self.fold_card = Card(self.mo)
        self.fold_card.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(0, 12))
        self.imp_chart = ChartCard(self.mo, "What drives the forecast", "Random Forest importance, summed by input", height=260)
        self.imp_chart.grid(row=3, column=0, sticky="nsew", padx=(0, 6), pady=(0, 12))
        self.mae_chart = ChartCard(self.mo, "Error by forecast day", "Mean temperature, average absolute error (°C) - lower is better", height=260)
        self.mae_chart.grid(row=3, column=1, sticky="nsew", padx=(6, 0), pady=(0, 12))
        self.why_var = "temp_mean"
        self.why_chart = ChartCard(self.mo, "Why tomorrow looks like this", "", height=250)
        self.why_chart.grid(row=4, column=0, columnspan=2, sticky="ew", pady=(0, 12))
        self.why_names = {"temp_mean": "Temperature", "humidity": "Humidity", "precip": "Rainfall", "wind": "Wind", "pressure": "Pressure"}
        self.why_sel = ctk.CTkSegmentedButton(
            self.why_chart, values=list(self.why_names.values()), command=self._on_why, height=26, corner_radius=8,
            fg_color=T["surface2"], selected_color=T["accent_soft"], selected_hover_color=T["accent_soft"],
            unselected_color=T["surface2"], unselected_hover_color=T["border"], text_color=T["text"], font=font(11, True))
        self.why_sel.set("Temperature")
        self.why_sel.place(relx=1.0, x=-18, y=12, anchor="ne")
        self.hold_chart = ChartCard(self.mo, "Back-test: one-day-ahead predictions on unseen days", "", height=280)
        self.hold_chart.grid(row=5, column=0, columnspan=2, sticky="ew")
        self.cal_card = Card(self.mo)
        self.cal_card.grid(row=6, column=0, sticky="nsew", padx=(0, 6), pady=(12, 0))
        self.rel_chart = ChartCard(self.mo, "Chance of rain: does it mean what it says?", "", height=300)
        self.rel_chart.grid(row=6, column=1, sticky="nsew", padx=(6, 0), pady=(12, 0))
        self.track_card = Card(self.mo)
        self.track_card.grid(row=7, column=0, columnspan=2, sticky="ew", pady=(12, 0))

    def render_models(self):
        a = self.analysis
        if a is None:
            self.set_empty(self.mo_empty, *self._placeholder())
            return
        self.mo.lift()
        m = self.shown_model()
        if not a.beats_persistence:
            self.mo_banner.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 12))
            self.mo_banner_lbl.configure(text="⚠  No model clearly beat the simple 'tomorrow = today' baseline - either overall or in at least half of the rolling test periods. "
                                              "The data may be too short, too noisy or from a season the models haven't seen. "
                                              "Treat the forecasts as low-confidence and add more history.")
        else:
            self.mo_banner.grid_remove()

        for w in self.score_card.winfo_children():
            w.destroy()
        ctk.CTkLabel(self.score_card, text="Model scoreboard", font=font(14, True), text_color=T["text"], anchor="w").pack(
            fill="x", padx=18, pady=(14, 0))
        ctk.CTkLabel(self.score_card, text=((f"Walk-forward back-test: {a.n_folds} rolling test periods, models retrained before each. " if a.n_folds > 1 else "Hold-out back-test. ") +
                                            f"Mean-temperature error (°C) on {a.n_origins} unseen days from {a.holdout_start:%d %b %Y}, "
                                            f"forecasting each of the next 7 days. Skill = error cut vs 'tomorrow = today'. "
                                            f"Trained on {a.n_days} days" +
                                            (f" ({a.filled_days} small gaps interpolated)" if a.filled_days else "") +
                                            (f"; {a.skipped_old} older isolated readings ignored" if a.skipped_old else "") + "."),
                     font=font(11), text_color=T["muted"], anchor="w", justify="left", wraplength=1000).pack(fill="x", padx=18, pady=(0, 8))
        cols = ["Model", "MAE 1d", "MAE 3d", "MAE 7d", "Avg MAE", "Skill vs persistence", "R² (1-day)"]
        heads = ["Model", "1 day", "3 days", "7 days", "Average", "Skill", "R² (1-day)"]
        table = ctk.CTkFrame(self.score_card, fg_color="transparent")
        table.pack(fill="x", padx=12, pady=(0, 14))
        for r_i, name in enumerate(["Persistence", *wc.ALL_MODELS]):
            is_best = name == a.best
            shown = name == m
            row = ctk.CTkFrame(table, fg_color=T["surface2"] if shown else "transparent", corner_radius=8,
                               border_width=1 if shown else 0, border_color=MC[name], height=36)
            row.pack(fill="x", pady=1)
            row.grid_columnconfigure(tuple(range(7)), weight=1, uniform="sc")
            for c_i, col in enumerate(cols):
                if c_i == 0:
                    cell = ctk.CTkFrame(row, fg_color="transparent")
                    cell.grid(row=0, column=0, sticky="w", padx=10, pady=6)
                    ctk.CTkLabel(cell, text="●", font=font(12), text_color=MC[name]).pack(side="left")
                    ctk.CTkLabel(cell, text=name, font=font(12, True),
                                 text_color=T["text"]).pack(side="left", padx=(6, 0))
                    if is_best:
                        ctk.CTkLabel(cell, text="BEST", font=font(9, True), text_color="#ffffff", fg_color=T["ok"],
                                     corner_radius=5, width=36, height=16).pack(side="left", padx=8)
                    continue
                val = a.scores.loc[name, col]
                if col == "Skill vs persistence":
                    txt = "baseline" if name == "Persistence" else f"{'▲' if val > 0 else '▼'} {val:+.0f}%"
                elif col == "R² (1-day)":
                    txt = f"{val:.2f}"
                else:
                    txt = f"{val:.2f}"
                ctk.CTkLabel(row, text=txt, font=font(12), text_color=T["text"] if c_i != 5 else T["text"], anchor="e").grid(
                    row=0, column=c_i, sticky="e", padx=14)
        hdr = ctk.CTkFrame(table, fg_color="transparent")
        hdr.pack(fill="x", before=table.winfo_children()[0])
        hdr.grid_columnconfigure(tuple(range(7)), weight=1, uniform="sc")
        for c_i, h in enumerate(heads):
            ctk.CTkLabel(hdr, text=h.upper(), font=font(10, True), text_color=T["faint"], anchor="w" if c_i == 0 else "e").grid(
                row=0, column=c_i, sticky="w" if c_i == 0 else "e", padx=10 if c_i == 0 else 14)

        self.imp_chart.draw(lambda fig, card: self._draw_imp(fig, card, a))
        self.mae_chart.draw(lambda fig, card: self._draw_mae(fig, card, a, m))
        self.hold_chart.set_text(sub=f"Each point predicts the next day's mean temperature using only data up to the day before. "
                                     f"{m} vs. 'tomorrow = today'." + (" Dotted lines mark where the models were retrained." if a.n_folds > 1 else ""))
        self.hold_chart.draw(lambda fig, card: self._draw_hold(fig, card, a, m))
        self.render_folds(a, m)
        self.render_why()
        self.render_calibration(a, m)
        self.render_track(a, m)

    def _on_why(self, label):
        self.why_var = next(k for k, v in self.why_names.items() if v == label)
        self.render_why()

    def render_why(self):
        """Why tomorrow's forecast is what it is: each group of inputs' push, from an exactly-decomposable model."""
        a = self.analysis
        ex = getattr(a, "explanation", None) if a else None
        if ex is None:
            self.why_chart.set_text(sub="Not available for this model set.")
            return
        v = self.why_var
        unit = wc.UNITS.get(v, "")
        label = self.why_names[v].lower()
        parts = ex.parts[v]
        top = parts.iloc[:6]
        rest = float(parts.iloc[6:].sum())
        items = pd.concat([top, pd.Series({"All other inputs": rest})]) if len(parts) > 6 else top
        if v in ex.direct:
            line = f"typical {ex.base[v]:.1f}{unit} → forecast {ex.forecast[v]:.1f}{unit}"
        else:
            line = f"today {ex.today[v]:.1f}{unit} → forecast {ex.forecast[v]:.1f}{unit} (typical day-to-day change {ex.base[v]:+.2f})"
        self.why_chart.set_text(
            title=f"Why tomorrow's {label} looks like this",
            sub=f"{line}. Each bar is how much a group of inputs pushes the forecast up or down, explained exactly with {ex.model} "
                f"({'tree SHAP' if ex.model == 'LightGBM' else 'linear contributions'}); other models share the same inputs but can differ a little.")

        def draw(fig, card):
            ax = fig.add_subplot(111)
            style_ax(ax, grid=False)
            vals = items.iloc[::-1]
            colors = [T["accent_dim"] if x >= 0 else "#6b7c93" for x in vals.values]
            ax.barh(vals.index, vals.values, color=colors, height=0.62)
            span = max(float(vals.abs().max()), 1e-9)
            for i, x in enumerate(vals.values):
                ax.text(x + (0.03 * span if x >= 0 else -0.03 * span), i, f"{x:+.2f}{unit}", va="center",
                        ha="left" if x >= 0 else "right", color=T["muted"], fontsize=8.5)
            ax.axvline(0, color=T["border"], lw=1.2)
            ax.spines["bottom"].set_visible(False)
            ax.set_xticks([])
            ax.tick_params(axis="y", colors=T["text"], labelsize=9)
            ax.set_xlim(-span * 1.35, span * 1.35)
        self.why_chart.draw(draw)

    def render_folds(self, a, m):
        """Is a model's edge consistent? Skill vs. 'tomorrow = today' in each rolling test period."""
        card = self.fold_card
        for w in card.winfo_children():
            w.destroy()
        if a.n_folds < 2 or a.fold_mae is None:
            card.grid_remove()
            return
        card.grid()
        fm = a.fold_mae
        ctk.CTkLabel(card, text="Consistency across test periods", font=font(14, True), text_color=T["text"], anchor="w").pack(
            fill="x", padx=18, pady=(14, 0))
        ctk.CTkLabel(card, text=("The test days are split into consecutive periods and the models are retrained on everything before each one. "
                                 "A model whose skill is positive in most periods has a real edge; one that wins a single period may just have been lucky."),
                     font=font(11), text_color=T["muted"], anchor="w", justify="left", wraplength=1000).pack(fill="x", padx=18, pady=(0, 8))
        ncol = a.n_folds + 2
        table = ctk.CTkFrame(card, fg_color="transparent")
        table.pack(fill="x", padx=12, pady=(0, 14))
        hdr = ctk.CTkFrame(table, fg_color="transparent")
        hdr.pack(fill="x")
        hdr.grid_columnconfigure(tuple(range(ncol)), weight=1, uniform="fo")
        heads = ["Model"] + [f"{a.fold_ranges[k][0]:%d %b} – {a.fold_ranges[k][1]:%d %b %y}" for k in range(a.n_folds)] + ["Periods won"]
        for c_i, h in enumerate(heads):
            ctk.CTkLabel(hdr, text=h.upper(), font=font(10, True), text_color=T["faint"], anchor="w" if c_i == 0 else "e").grid(
                row=0, column=c_i, sticky="w" if c_i == 0 else "e", padx=10 if c_i == 0 else 14)
        for name in wc.ALL_MODELS:
            shown = name == m
            row = ctk.CTkFrame(table, fg_color=T["surface2"] if shown else "transparent", corner_radius=8,
                               border_width=1 if shown else 0, border_color=MC[name], height=36)
            row.pack(fill="x", pady=1)
            row.grid_columnconfigure(tuple(range(ncol)), weight=1, uniform="fo")
            cell = ctk.CTkFrame(row, fg_color="transparent")
            cell.grid(row=0, column=0, sticky="w", padx=10, pady=6)
            ctk.CTkLabel(cell, text="●", font=font(12), text_color=MC[name]).pack(side="left")
            ctk.CTkLabel(cell, text=name, font=font(12, True), text_color=T["text"]).pack(side="left", padx=(6, 0))
            skills = [(1 - fm.loc[k, name] / fm.loc[k, "Persistence"]) * 100 for k in fm.index]
            for c_i, sk in enumerate(skills, start=1):
                good = sk > 0
                ctk.CTkLabel(row, text=f"{'▲' if good else '▼'} {sk:+.0f}%", font=font(12, True),
                             text_color=T["ok"] if good else T["danger"], anchor="e").grid(row=0, column=c_i, sticky="e", padx=14)
            won = sum(1 for x in skills if x > 0)
            ctk.CTkLabel(row, text=f"{won} of {len(skills)}", font=font(12), text_color=T["text"], anchor="e").grid(
                row=0, column=ncol - 1, sticky="e", padx=14)

    def render_calibration(self, a, m):
        """Are the 80% ranges honest, and does '70% chance of rain' mean it rains 7 days in 10? Both checked on unseen days."""
        card = self.cal_card
        for w in card.winfo_children():
            w.destroy()
        cal, rain = a.calibration, a.rain
        ctk.CTkLabel(card, text="Are the 80% ranges honest?", font=font(14, True), text_color=T["text"], anchor="w").pack(
            fill="x", padx=18, pady=(14, 0))
        if cal is None:
            ctk.CTkLabel(card, text="Not available.", font=font(11), text_color=T["muted"], anchor="w").pack(fill="x", padx=18, pady=(0, 14))
        else:
            ctk.CTkLabel(card, text=(f"Share of unseen test days ({cal.n} per forecast day) that landed inside {m}'s 80% range - it should be about "
                                     f"{cal.target * 100:.0f}%. 'Before' is the old fixed ±1.28 × error range; 'Now' is the range from quantile models, sized by "
                                     f"conformal calibration. Each test period's range is sized from the other periods' errors, so nothing grades its own answers."),
                         font=font(11), text_color=T["muted"], anchor="w", justify="left", wraplength=470).pack(fill="x", padx=18, pady=(0, 8))
            table = ctk.CTkFrame(card, fg_color="transparent")
            table.pack(fill="x", padx=12, pady=(0, 6))
            table.grid_columnconfigure(tuple(range(4)), weight=1, uniform="cal")
            for c_i, h in enumerate(["Variable", "Before", "Now", "Average width"]):
                ctk.CTkLabel(table, text=h.upper(), font=font(10, True), text_color=T["faint"], anchor="w" if c_i == 0 else "e").grid(
                    row=0, column=c_i, sticky="w" if c_i == 0 else "e", padx=10 if c_i == 0 else 8, pady=(0, 2))
            for r_i, v in enumerate(wc.VARS, start=1):
                old, new = cal.coverage_old.loc[m, v], cal.coverage.loc[m, v]
                wo, wn = cal.width_old.loc[m, v], cal.width.loc[m, v]
                unit = wc.UNITS[v]
                good = lambda x: T["ok"] if abs(x - cal.target) <= 0.03 else T["warn"]   # noqa: E731
                cells = [(wc.LABELS[v] + ("  †" if v in wc.ONE_SIDED else ""), T["text"], True),
                         (f"{old * 100:.0f}%", good(old), False), (f"{new * 100:.0f}%", good(new), True),
                         (f"{wo:.1f} → {wn:.1f} {unit}", T["muted"], False)]
                for c_i, (txt, col, bold) in enumerate(cells):
                    ctk.CTkLabel(table, text=txt, font=font(12, bold), text_color=col, anchor="w" if c_i == 0 else "e").grid(
                        row=r_i, column=c_i, sticky="w" if c_i == 0 else "e", padx=10 if c_i == 0 else 8, pady=1)
            ctk.CTkLabel(card, text="†  Rainfall can't go below 0 mm and most days are dry, so its range is one-sided: 0 up to the amount "
                                    "not exceeded on 80% of days.", font=font(10), text_color=T["muted"], anchor="w", justify="left",
                         wraplength=470).pack(fill="x", padx=18, pady=(0, 14))
        self.render_rain_reliability(rain)

    def render_rain_reliability(self, rain):
        if rain is None:
            self.rel_chart.set_text(sub="Not available.")
            self.rel_chart.draw(lambda fig, card: None)
            return
        better = rain.skill > 0
        self.rel_chart.set_text(sub=(
            f"On {rain.n} unseen forecast days (wet = ≥ {wc.RAIN_MM:g} mm; it was wet {rain.base_rate * 100:.0f}% of the time). "
            f"Brier score {rain.brier:.3f} vs {rain.brier_clim:.3f} for always saying {rain.base_rate * 100:.0f}% "
            f"({'▲' if better else '▼'} {rain.skill:+.0f}%) and {rain.brier_persist:.3f} for 'wet if wet today'. "
            f"Dots on the diagonal = honest probabilities; bigger dot = more days."))

        def draw(fig, card):
            ax = fig.add_subplot(111)
            style_ax(ax)
            rel = rain.reliability
            ax.plot([0, 1], [0, 1], color=T["border"], lw=1.6, ls="--", zorder=1)
            ax.plot(rel["predicted"], rel["observed"], color=MC["Ensemble"], lw=1.6, zorder=2)
            ax.scatter(rel["predicted"], rel["observed"], s=30 + 360 * rel["n"] / rel["n"].max(), color=MC["Ensemble"],
                       edgecolor=T["surface"], linewidth=1.2, zorder=3)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ticks = [0, 0.25, 0.5, 0.75, 1]
            ax.set_xticks(ticks)
            ax.set_yticks(ticks)
            ax.set_xticklabels([f"{t * 100:.0f}%" for t in ticks])
            ax.set_yticklabels([f"{t * 100:.0f}%" for t in ticks])
            ax.set_xlabel("Chance of rain the model said", color=T["muted"], fontsize=9)
            ax.set_ylabel("How often it was wet", color=T["muted"], fontsize=9)
            for _, r in rel.iterrows():
                ax.annotate(f"{int(r['n'])}", (r["predicted"], r["observed"]), xytext=(0, 9), textcoords="offset points",
                            ha="center", fontsize=7.5, color=T["muted"])
        self.rel_chart.draw(draw)

    def render_track(self, a, m):
        """Live track record: forecasts the app made on earlier days, scored against the weather that really happened."""
        card = self.track_card
        for w in card.winfo_children():
            w.destroy()
        ctk.CTkLabel(card, text="Live track record", font=font(14, True), text_color=T["text"], anchor="w").pack(
            fill="x", padx=18, pady=(14, 0))
        tr = a.track
        if not getattr(a, "track_live", True):
            msg = "Demo data isn't tracked. Fetch live history and every forecast will be saved and checked against reality."
        elif tr is None or tr.n_issued == 0:
            msg = "Nothing logged yet."
        elif tr.n_scored == 0:
            nxt = f"{pd.Timestamp(tr.next_score):%a %d %b}" if tr.next_score else "tomorrow"
            msg = (f"{tr.n_issued} forecast run{'s' if tr.n_issued != 1 else ''} saved since {pd.Timestamp(tr.first_issued):%d %b %Y}. "
                   f"The first one is scored on {nxt}, once that day's real weather arrives - press Refresh then.")
        else:
            msg = None
        if msg:
            ctk.CTkLabel(card, text=msg, font=font(12), text_color=T["muted"], anchor="w", justify="left", wraplength=1000).pack(
                fill="x", padx=18, pady=(4, 16))
            return
        ctk.CTkLabel(card, text=(f"What the models actually said vs. what happened: {tr.n_scored} forecast days scored from {tr.n_issued} runs "
                                 f"since {pd.Timestamp(tr.first_issued):%d %b %Y}. Mean-temperature error (°C), lower is better. "
                                 f"'In band' = how often the real value landed inside the shaded 80% range (it should be near 80%)." +
                                 ("  Only a few days so far - early signs, not a verdict." if tr.n_scored < 30 else "")),
                     font=font(11), text_color=T["muted"], anchor="w", justify="left", wraplength=1000).pack(fill="x", padx=18, pady=(0, 8))
        cols = [1, 3, 7, "All"]
        heads = ["Model", "1 day", "3 days", "7 days", "All days", "Skill", "In band"]
        table = ctk.CTkFrame(card, fg_color="transparent")
        table.pack(fill="x", padx=12, pady=(0, 14))
        hdr = ctk.CTkFrame(table, fg_color="transparent")
        hdr.pack(fill="x")
        hdr.grid_columnconfigure(tuple(range(7)), weight=1, uniform="tr")
        for c_i, h in enumerate(heads):
            ctk.CTkLabel(hdr, text=h.upper(), font=font(10, True), text_color=T["faint"], anchor="w" if c_i == 0 else "e").grid(
                row=0, column=c_i, sticky="w" if c_i == 0 else "e", padx=10 if c_i == 0 else 14)
        for name in ["Persistence", *wc.ALL_MODELS]:
            if name not in tr.table.index:
                continue
            shown = name == m
            row = ctk.CTkFrame(table, fg_color=T["surface2"] if shown else "transparent", corner_radius=8,
                               border_width=1 if shown else 0, border_color=MC[name], height=36)
            row.pack(fill="x", pady=1)
            row.grid_columnconfigure(tuple(range(7)), weight=1, uniform="tr")
            cell = ctk.CTkFrame(row, fg_color="transparent")
            cell.grid(row=0, column=0, sticky="w", padx=10, pady=6)
            ctk.CTkLabel(cell, text="●", font=font(12), text_color=MC[name]).pack(side="left")
            ctk.CTkLabel(cell, text=name, font=font(12, True), text_color=T["text"]).pack(side="left", padx=(6, 0))
            vals = [tr.table.loc[name, c] for c in cols]
            if name == "Persistence":
                vals += ["baseline", "–"]
            else:
                sk, cov = tr.skill.get(name), tr.coverage.get(name)
                vals += [("–" if pd.isna(sk) else f"{'▲' if sk > 0 else '▼'} {sk:+.0f}%"), ("–" if pd.isna(cov) else f"{cov * 100:.0f}%")]
            for c_i, v in enumerate(vals, start=1):
                txt = v if isinstance(v, str) else ("–" if pd.isna(v) else f"{v:.2f}")
                ctk.CTkLabel(row, text=txt, font=font(12), text_color=T["text"], anchor="e").grid(row=0, column=c_i, sticky="e", padx=14)
        if tr.rain_n:
            ctk.CTkLabel(card, text=(f"Chance of rain: {tr.rain_n} forecast days scored · Brier {tr.rain_brier:.3f} vs {tr.rain_brier_clim:.3f} for always saying "
                                     f"the usual wet-day share ({'▲' if tr.rain_skill > 0 else '▼'} {tr.rain_skill:+.0f}%) · "
                                     f"right on {tr.rain_accuracy * 100:.0f}% of days at the 50% line."),
                         font=font(11), text_color=T["muted"], anchor="w", justify="left", wraplength=1000).pack(fill="x", padx=18, pady=(0, 14))

    def _draw_imp(self, fig, card, a):
        ax = fig.add_subplot(111)
        style_ax(ax, grid=False)
        imp = a.importances.sort_values().iloc[-8:]
        ax.barh(imp.index, imp.values * 100, color=MC["Ridge"], height=0.62)
        for i, v in enumerate(imp.values * 100):
            ax.text(v + 0.8, i, f"{v:.0f}%", va="center", color=T["muted"], fontsize=8.5)
        ax.spines["bottom"].set_visible(False)
        ax.set_xticks([])
        ax.tick_params(axis="y", colors=T["text"], labelsize=9)
        ax.set_xlim(0, imp.values.max() * 100 * 1.18)

    def _draw_mae(self, fig, card, a, m):
        ax = fig.add_subplot(111)
        style_ax(ax)
        for name in ["Persistence", *wc.ALL_MODELS]:
            s = a.mae[name]["temp_mean"]
            sel = name == m or name == "Persistence"
            ax.plot(s.index, s.values, color=MC[name], lw=2.4 if name == m else 1.6, ls="--" if name == "Persistence" else "-",
                    marker="o" if name == m else None, ms=6, alpha=1 if sel else 0.75, label=name,
                    mec=T["surface"], mew=1.2)
        ax.set_xticks(list(a.mae["Persistence"].index))
        ax.set_xticklabels([f"+{h}d" for h in a.mae["Persistence"].index])
        ax.set_ylim(bottom=0)
        ax.legend(loc="upper left", ncol=3, bbox_to_anchor=(0, 1.2), fontsize=8)

    def _draw_hold(self, fig, card, a, m):
        ax = fig.add_subplot(111)
        style_ax(ax)
        h = a.holdout
        ax.plot(h.index, h["actual"], color=T["obs"], lw=2, label="Actual")
        ax.plot(h.index, h["Persistence"], color=MC["Persistence"], lw=1.2, ls="--", label="Tomorrow = today")
        ax.plot(h.index, h[m], color=MC[m], lw=2, label=f"{m} prediction")
        for k in range(1, a.n_folds):                      # a faint line where the models were retrained
            ax.axvline(a.fold_ranges[k][0], color=T["border"], lw=1.2, ls=":")
        ax.legend(loc="upper left", ncol=3, bbox_to_anchor=(0, 1.1))
        date_axis(ax)
        Hover(card, ax, h.index, [("Actual", lambda i: f"{h['actual'].iloc[i]:.1f}°C"),
                                  (m, lambda i: f"{h[m].iloc[i]:.1f}°C"),
                                  ("Tomorrow = today", lambda i: f"{h['Persistence'].iloc[i]:.1f}°C")])

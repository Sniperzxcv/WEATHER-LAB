"""Workflow: background threads, toasts, refreshing data and (re)running the forecast analysis.
"""
from __future__ import annotations

import datetime as dt
import queue
import threading

import customtkinter as ctk
import pandas as pd

import weatherlab as wc
from .motion import Tween, ease_out
from .widgets import T, font


class WorkflowMixin:
    """Background work and the data -> analysis pipeline.

    Network fetches and model training run in threads; results come back through a queue that
    the Tk main loop drains, so widgets are only ever touched from the main thread.
    """

    def run_bg(self, fn, done, fail=None):
        def work():
            try:
                self.q.put(("done", done, fn()))
            except Exception as exc:  # noqa: BLE001
                self.q.put(("fail", fail or self._default_fail, exc))
        threading.Thread(target=work, daemon=True).start()

    def _default_fail(self, exc):
        self.toast(str(exc), "error")

    def _poll(self):
        try:
            while True:
                kind, *rest = self.q.get_nowait()
                if kind == "progress":
                    job, frac, msg = rest
                    if job == self.job:
                        self.progress.set(frac)
                        self.status.configure(text=msg)
                else:
                    cb, payload = rest
                    cb(payload)
        except queue.Empty:
            pass
        self.after(60, self._poll)

    def _build_toast(self):
        self._toast_tween = None
        self.toast_edge = ctk.CTkFrame(self, corner_radius=12, fg_color=T["border"])   # 1px outline made by padding
        self.toast_box = self.toast_edge
        self.toast_lbl = ctk.CTkLabel(self.toast_edge, text="", font=font(12, True), corner_radius=11, height=38,
                                      padx=16, text_color=T["text"], fg_color=T["surface"])
        self.toast_lbl.pack(padx=1, pady=1)

    def toast(self, msg, kind="info", ms=4200):
        colors = {"info": (T["surface"], T["text"], T["border"]), "ok": (T["ok_soft"], T["ok"], "#a9d9bb"),
                  "error": (T["danger_soft"], T["danger"], "#f0b4af"), "warn": (T["warn_soft"], T["warn"], "#ecce8a")}
        bg, fg, edge = colors[kind]
        icon = {"info": "ℹ", "ok": "✓", "error": "⚠", "warn": "⚠"}[kind]
        self.toast_lbl.configure(text=f"{icon}  {msg}", fg_color=bg, text_color=fg)
        self.toast_edge.configure(fg_color=edge)
        if self._toast_tween is not None:
            self._toast_tween.cancel()

        def slide(e):                      # rises 26px while settling into place
            self.toast_box.place(relx=1.0, rely=1.0, x=-28, y=-24 + 26 * (1 - e), anchor="se")

        self.toast_box.lift()
        self._toast_tween = Tween(self.ticker, 0.28, slide, ease=ease_out)
        if self._toast_after:
            self.after_cancel(self._toast_after)
        self._toast_after = self.after(ms, self.toast_box.place_forget)

    def reload_data(self):
        loc = self.current_loc()
        self.raw = self.store.list_readings(self.loc_id) if loc else pd.DataFrame()
        if loc:
            self.h_title.configure(text=loc["name"])
            sub = f"{loc['country'] + '  ·  ' if loc['country'] else ''}{loc['lat']:.2f}°, {loc['lon']:.2f}°"
            if not self.raw.empty:
                last = pd.Timestamp(self.raw["date"].iloc[-1])
                age = (pd.Timestamp(dt.date.today()) - last).days
                sub += f"\n{len(self.raw)} days of data · latest {last:%d %b %Y}" + (f" ({age} days ago)" if age > 2 else "")
            self.h_sub.configure(text=sub)
        self._update_badge()
        self.render_data()
        self.render_history()
        self.render_overview()
        self.render_models()

    def _update_badge(self):
        if self.raw.empty:
            self.badge.configure(text="", fg_color="transparent")
            return
        c = self.raw["source"].value_counts()
        major = c.idxmax()
        manual = int(c.get("manual", 0))
        if major == "api":
            txt, bg, fg = "●  Live · Open-Meteo", T["accent_soft"], T["accent_dim"]
        elif major == "synthetic":
            txt, bg, fg = "●  Demo data (offline)", T["warn_soft"], T["warn"]
        else:
            txt, bg, fg = "●  Manual data", T["surface2"], T["text"]
        if manual and major != "manual":
            txt += f"  +{manual} manual"
        self.badge.configure(text=txt, fg_color=bg, text_color=fg)
        self.badge_kind = major

    def refresh_data(self, auto=False):
        if self.busy_refresh or not self.loc_id:
            return
        self.busy_refresh = True
        self.refresh_btn.configure(state="disabled", text="Fetching…")
        self.status.configure(text="Contacting Open-Meteo…")
        self.progress.pack(side="left")
        self.progress.configure(mode="indeterminate")
        self.progress.start()
        loc_id = self.loc_id

        def done(res):
            self._end_busy()
            self.busy_refresh = False
            self.refresh_btn.configure(state="normal", text=" Refresh")
            if loc_id != self.loc_id:
                return
            if res["source"] == "api":
                ch = res.get("changed", res["rows"])
                self.toast(f"Open-Meteo: {res['rows']} days checked · {ch} new or revised" if ch else
                           f"Already up to date ({res['rows']} days checked)", "ok")
            elif res["source"] == "synthetic":
                self.toast("Offline - loaded clearly-labelled demo data so you can explore", "warn", 6500)
            else:
                self.toast("Couldn't reach Open-Meteo - keeping existing data", "warn", 5500)
            self.load_locations()
            self.reload_data()
            self.run_analysis()

        def fail(exc):
            self._end_busy()
            self.busy_refresh = False
            self.refresh_btn.configure(state="normal", text=" Refresh")
            self.toast(f"Refresh failed: {exc}", "error")

        self.run_bg(lambda: wc.refresh_location(self.store, loc_id), done, fail)

    def _end_busy(self):
        self.progress.stop()
        self.progress.configure(mode="determinate")
        self.progress.set(0)
        self.progress.pack_forget()
        self.status.configure(text="")

    def after_data_changed(self, msg):
        self.toast(msg, "ok")
        self.load_locations()
        self.reload_data()
        if self._analysis_after:
            self.after_cancel(self._analysis_after)
        self._analysis_after = self.after(700, self.run_analysis)

    def run_analysis(self):
        self.job += 1
        job = self.job
        self._empty_msg = ""
        if self.raw.empty:
            self.analysis = None
            self.render_overview()
            self.render_models()
            return
        try:
            wc.prepare(self.raw)
        except ValueError as exc:
            self.analysis = None
            self._set_empty_texts(str(exc))
            self.render_overview()
            self.render_models()
            return
        raw = self.raw.copy()
        self.progress.pack(side="left")
        self.progress.set(0.02)
        self.status.configure(text="Training models…")

        def progress(frac, msg):
            self.q.put(("progress", job, frac, msg))

        def done(res):
            if job != self.job:
                return
            self._end_busy()
            self.analysis = res
            self.render_overview()
            self.render_models()
            if not res.beats_persistence:
                self.toast("No model beat the 'tomorrow = today' baseline here - treat forecasts with caution", "warn", 7000)

        def fail(exc):
            if job != self.job:
                return
            self._end_busy()
            self.analysis = None
            self._set_empty_texts(f"Training failed: {exc}")
            self.render_overview()
            self.render_models()

        loc_id = self.loc_id
        live = str(raw["source"].iloc[-1]) != "synthetic"       # demo data is never logged or scored

        def work():
            res = wc.analyze(raw, progress=progress)
            if live:
                wc.log_forecasts(self.store, loc_id, res)        # remember what we predicted ...
            res.track = wc.track_record(self.store, loc_id)       # ... and score earlier predictions against reality
            res.track_live = live
            return res

        self.run_bg(work, done, fail)

    def _set_empty_texts(self, msg):
        self._empty_msg = msg

    def _placeholder(self):
        """(title, text, show_button) for the Overview / Models tabs while there is no analysis."""
        n = len(self.raw)
        if n == 0 and self.busy_refresh:
            return ("Fetching weather history…", "Contacting Open-Meteo. If you're offline, demo data is loaded instead "
                                                 "and clearly labelled.", False)
        if n == 0:
            return ("No data for this location yet",
                    "Fetch history from Open-Meteo, or add readings on the Data tab.", True)
        msg = getattr(self, "_empty_msg", "")
        if msg:
            return ("Can't forecast yet", msg, True)
        return ("Training models…", "Fitting 3 models for each of the next 7 days and back-testing them "
                                    "on held-out days.", False)

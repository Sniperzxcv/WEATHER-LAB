"""Data tab (the CRUD screen): reading dialog, table, filters and CSV import / export.
"""
from __future__ import annotations

import datetime as dt
import math
from tkinter import filedialog, ttk

import customtkinter as ctk
import pandas as pd

import weatherlab as wc
from .icons import ui_icon
from .widgets import T, font, family, Card, Dialog, confirm


class ReadingDialog(Dialog):
    FIELDS = [("temp_max", "High temp (°C)"), ("temp_min", "Low temp (°C)"), ("temp_mean", "Mean temp (°C) - blank = auto"),
              ("humidity", "Humidity (%)"), ("precip", "Rainfall (mm)"), ("wind", "Wind max (km/h)"),
              ("pressure", "Pressure (hPa)")]

    def __init__(self, app, reading=None):
        super().__init__(app, "Edit reading" if reading else "Add reading", 500, 600)
        self.reading = reading
        body = ctk.CTkFrame(self, fg_color="transparent")
        body.pack(fill="both", expand=True, padx=26, pady=22)
        ctk.CTkLabel(body, text="Edit reading" if reading else "Add a reading", font=font(17, True),
                     text_color=T["text"], anchor="w").pack(fill="x")
        form = ctk.CTkFrame(body, fg_color="transparent")
        form.pack(fill="both", expand=True, pady=(4, 0))
        form.grid_columnconfigure((0, 1), weight=1)
        default_date = reading["date"] if reading else (dt.date.today() - dt.timedelta(days=1)).isoformat()
        self.date = self.make_field(form, "Date (YYYY-MM-DD)", 0, 0, default_date, colspan=2)
        self.entries = {}
        for i, (k, label) in enumerate(self.FIELDS):
            v = reading.get(k) if reading else ""
            if v is not None and not (isinstance(v, float) and math.isnan(v)) and v != "":
                v = f"{float(v):.1f}"
            else:
                v = ""
            self.entries[k] = self.make_field(form, label, 1 + i // 2, i % 2, v)
        self.note = self.make_field(form, "Note (optional)", 5, 0, reading["note"] if reading else "", colspan=2)
        if reading and reading["source"] != "manual":
            ctk.CTkLabel(form, text="Saving marks this reading as manual, so data refreshes won't overwrite it.",
                         font=font(11), text_color=T["muted"], wraplength=420, justify="left", anchor="w").grid(
                row=12, column=0, columnspan=2, sticky="w", pady=(10, 0))
        self.footer(form, "Save" if reading else "Add reading", self.save, 13)

    def save(self):
        values = {k: e.get() for k, e in self.entries.items()}
        try:
            if self.reading:
                self.app.store.update_reading(self.reading["id"], self.date.get(), values, self.note.get())
            else:
                self.app.store.add_reading(self.app.loc_id, self.date.get(), values, self.note.get())
        except ValueError as exc:
            return self.fail(str(exc))
        self.destroy()
        self.app.after_data_changed("Reading saved")


class DataTabMixin:
    """Data tab: a table of readings with add / edit / delete, filters and CSV import / export."""

    SRC = {"All": None, "Live": "api", "Manual": "manual", "Demo": "synthetic"}

    def _build_data(self, tab):
        card = Card(tab)
        card.grid(row=0, column=0, sticky="nsew")
        card.grid_columnconfigure(0, weight=1)
        card.grid_rowconfigure(1, weight=1)
        bar = ctk.CTkFrame(card, fg_color="transparent")
        bar.grid(row=0, column=0, columnspan=2, sticky="ew", padx=16, pady=(14, 10))
        bar.grid_columnconfigure(3, weight=1)
        ctk.CTkButton(bar, text=" Add reading", image=ui_icon("plus", "white", 16), compound="left", height=32, fg_color=T["accent"], hover_color=T["accent_dim"],
                      text_color="#ffffff", font=font(12, True), command=self.add_reading).grid(row=0, column=0, padx=(0, 6))
        ctk.CTkButton(bar, text=" Edit", image=ui_icon("pencil", "ink", 15), compound="left", width=72, height=32, fg_color=T["surface"], hover_color=T["surface2"], border_width=1,
                      border_color=T["border"], text_color=T["text"], command=self.edit_reading).grid(row=0, column=1, padx=3)
        ctk.CTkButton(bar, text=" Delete", image=ui_icon("trash-2", "danger", 15), compound="left", width=80, height=32, fg_color=T["surface"], hover_color=T["danger_soft"], border_width=1,
                      border_color=T["border"], text_color=T["danger"], command=self.delete_readings).grid(row=0, column=2, padx=3)
        self.src_btn = ctk.CTkSegmentedButton(bar, values=list(self.SRC), command=lambda _v: self.render_data(), height=30,
                                              fg_color=T["surface2"], selected_color=T["accent_soft"], selected_hover_color=T["accent_soft"],
                                              unselected_color=T["surface2"], unselected_hover_color=T["border"],
                                              text_color=T["text"], font=font(11, True))
        self.src_btn.grid(row=0, column=4, padx=(0, 8))
        self.src_btn.set("All")
        self.search = ctk.CTkEntry(bar, width=150, height=32, placeholder_text="Filter date: 2026-11", fg_color=T["surface"],
                                   border_color=T["border"], font=font(12))
        self.search.grid(row=0, column=5, padx=(0, 8))
        self.search.bind("<KeyRelease>", lambda _e: self.render_data())
        ctk.CTkButton(bar, text=" Import CSV", image=ui_icon("upload", "ink", 15), compound="left", width=104, height=32, fg_color=T["surface"], hover_color=T["surface2"], border_width=1,
                      border_color=T["border"], text_color=T["text"], command=self.import_csv).grid(row=0, column=6, padx=3)
        ctk.CTkButton(bar, text=" Export CSV", image=ui_icon("download", "ink", 15), compound="left", width=104, height=32, fg_color=T["surface"], hover_color=T["surface2"], border_width=1,
                      border_color=T["border"], text_color=T["text"], command=self.export_csv).grid(row=0, column=7, padx=(3, 0))
        cols = [("date", "Date", 100), ("temp_max", "High °C", 76), ("temp_min", "Low °C", 76), ("temp_mean", "Mean °C", 80),
                ("humidity", "Humidity %", 90), ("precip", "Rain mm", 78), ("wind", "Wind km/h", 86),
                ("pressure", "Pressure hPa", 100), ("source", "Source", 80), ("note", "Note", 200)]
        self.tree = ttk.Treeview(card, columns=[c[0] for c in cols], show="headings", style="W.Treeview", selectmode="extended")
        for key, label, w in cols:
            self.tree.heading(key, text=label, anchor="w" if key in ("date", "source", "note") else "e")
            self.tree.column(key, width=w, minwidth=50, anchor="w" if key in ("date", "source", "note") else "e",
                             stretch=(key == "note"))
        self.tree.grid(row=1, column=0, sticky="nsew", padx=(16, 0), pady=(0, 6))
        sb = ctk.CTkScrollbar(card, command=self.tree.yview, button_color=T["border"], button_hover_color=T["faint"])
        sb.grid(row=1, column=1, sticky="ns", padx=(4, 8), pady=(0, 6))
        self.tree.configure(yscrollcommand=sb.set)
        self.tree.tag_configure("odd", background="#f7faf3")
        self.tree.tag_configure("manual", foreground=T["warn"])
        self.tree.tag_configure("synthetic", foreground=T["muted"])
        self.tree.bind("<Double-1>", lambda _e: self.edit_reading())
        self.tree.bind("<Delete>", lambda _e: self.delete_readings())
        self.count_lbl = ctk.CTkLabel(card, text="", font=font(11), text_color=T["muted"], anchor="w")
        self.count_lbl.grid(row=2, column=0, columnspan=2, sticky="ew", padx=18, pady=(0, 12))

    def _style_tree(self):
        st = ttk.Style()
        st.theme_use("clam")
        st.configure("W.Treeview", background=T["surface"], fieldbackground=T["surface"], foreground=T["text"],
                     rowheight=28, borderwidth=0, font=(family(), 10))
        st.configure("W.Treeview.Heading", background=T["surface2"], foreground=T["muted"], relief="flat",
                     font=(family(), 9, "bold"), padding=(8, 6))
        st.map("W.Treeview", background=[("selected", T["accent_soft"])], foreground=[("selected", T["text"])])
        st.map("W.Treeview.Heading", background=[("active", T["border"])])
        st.layout("W.Treeview", [("Treeview.treearea", {"sticky": "nswe"})])

    def render_data(self):
        self.tree.delete(*self.tree.get_children())
        if self.raw.empty:
            self.count_lbl.configure(text="No readings stored for this location.")
            return
        df = self.raw
        src = self.SRC[self.src_btn.get()]
        if src:
            df = df[df["source"] == src]
        q = self.search.get().strip()
        if q:
            df = df[df["date"].str.contains(q, regex=False)]
        total = len(df)
        df = df.iloc[::-1].head(1500)
        for i, r in enumerate(df.itertuples(index=False)):
            tags = ["odd"] if i % 2 else []
            if r.source in ("manual", "synthetic"):
                tags.append(r.source)
            label = {"api": "Live", "manual": "Manual", "synthetic": "Demo"}.get(r.source, r.source)
            vals = [r.date] + [("–" if pd.isna(getattr(r, k)) else f"{getattr(r, k):.1f}") for k in wc.VARS
                               if k in ("temp_max", "temp_min", "temp_mean", "humidity", "precip", "wind", "pressure")] + [label, r.note]
            self.tree.insert("", "end", iid=str(int(r.id)), values=vals, tags=tags)
        shown = len(df)
        self.count_lbl.configure(text=f"{total} reading{'s' if total != 1 else ''}"
                                      + (f" (showing newest {shown})" if shown < total else "")
                                      + "  ·  amber = edited by you (protected from refresh), grey = demo data")

    def _selected_ids(self):
        return [int(i) for i in self.tree.selection()]

    def add_reading(self):
        if self.loc_id:
            ReadingDialog(self)

    def edit_reading(self):
        ids = self._selected_ids()
        if not ids:
            return self.toast("Select a reading to edit", "info")
        r = self.store.get_reading(ids[0])
        if r:
            ReadingDialog(self, r)

    def delete_readings(self):
        ids = self._selected_ids()
        if not ids:
            return self.toast("Select one or more readings to delete", "info")
        if not confirm(self, f"Delete {len(ids)} reading{'s' if len(ids) > 1 else ''}?", "This can't be undone."):
            return
        n = self.store.delete_readings(ids)
        self.after_data_changed(f"Deleted {n} reading{'s' if n != 1 else ''}")

    def import_csv(self):
        if not self.loc_id:
            return
        path = filedialog.askopenfilename(title="Import readings", filetypes=[("CSV", "*.csv"), ("All files", "*.*")])
        if not path:
            return
        loc_id = self.loc_id
        self.status.configure(text="Importing…")

        def done(res):
            self.status.configure(text="")
            ok, bad = res
            self.after_data_changed(f"Imported {ok} rows" + (f" · skipped {bad} invalid" if bad else ""))

        self.run_bg(lambda: self.store.import_csv(loc_id, path), done)

    def export_csv(self):
        if not self.loc_id or self.raw.empty:
            return self.toast("Nothing to export", "info")
        loc = self.current_loc()
        path = filedialog.asksaveasfilename(title="Export readings", defaultextension=".csv",
                                            initialfile=f"{loc['name'].replace(' ', '_').lower()}_weather.csv",
                                            filetypes=[("CSV", "*.csv")])
        if path:
            n = self.store.export_csv(self.loc_id, path)
            self.toast(f"Exported {n} rows", "ok")

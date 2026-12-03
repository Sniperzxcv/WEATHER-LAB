"""Locations feature: the sidebar list, the add / edit dialog (with place search) and the
delete flow, plus the forecast-model picker that lives in the sidebar.
"""
from __future__ import annotations

import tkinter as tk

import customtkinter as ctk
import pandas as pd

import weatherlab as wc
from .foliage import Branch, draw_brand_mark
from .icons import ui_icon
from .widgets import T, font, Dialog, confirm


class LocationDialog(Dialog):
    def __init__(self, app, loc=None):
        super().__init__(app, "Edit location" if loc else "Add location", 500, 590 if not loc else 520)
        self.loc = loc
        body = ctk.CTkFrame(self, fg_color="transparent")
        body.pack(fill="both", expand=True, padx=26, pady=22)
        body.grid_columnconfigure((0, 1), weight=1)
        ctk.CTkLabel(body, text="Edit location" if loc else "Add a location", font=font(17, True),
                     text_color=T["text"], anchor="w").grid(row=0, column=0, columnspan=2, sticky="w")
        r = 1
        if not loc:
            ctk.CTkLabel(body, text="Search for a place to fill in the coordinates", font=font(11),
                         text_color=T["muted"], anchor="w").grid(row=r, column=0, columnspan=2, sticky="w", pady=(12, 2))
            self.q = ctk.CTkEntry(body, height=34, corner_radius=8, fg_color=T["surface"], border_color=T["border"],
                                  placeholder_text="e.g. Tokyo, Nairobi, Toronto…", font=font(12))
            self.q.grid(row=r + 1, column=0, sticky="ew", padx=(0, 10))
            self.q.bind("<Return>", lambda _e: self.search())
            ctk.CTkButton(body, text="Search", height=34, width=90, fg_color=T["accent"], hover_color=T["accent_dim"],
                          text_color="#ffffff", font=font(12, True), command=self.search).grid(row=r + 1, column=1, sticky="w")
            self.results = ctk.CTkFrame(body, fg_color="transparent", height=1)
            self.results.grid(row=r + 2, column=0, columnspan=2, sticky="ew", pady=(6, 0))
            r += 3
        form = ctk.CTkFrame(body, fg_color="transparent")
        form.grid(row=r, column=0, columnspan=2, sticky="ew", pady=(6, 0))
        form.grid_columnconfigure((0, 1), weight=1)
        self.name = self.make_field(form, "Name", 0, 0, loc["name"] if loc else "", colspan=1)
        self.country = self.make_field(form, "Country", 0, 1, loc["country"] if loc else "")
        self.lat = self.make_field(form, "Latitude", 1, 0, loc["lat"] if loc else "")
        self.lon = self.make_field(form, "Longitude", 1, 1, loc["lon"] if loc else "")
        self.notes = self.make_field(form, "Notes (optional)", 2, 0, loc["notes"] if loc else "", colspan=2)
        self.footer(form, "Save" if loc else "Add location", self.save, 6)

    def search(self):
        q = self.q.get().strip()
        if not q:
            return
        for w in self.results.winfo_children():
            w.destroy()
        ctk.CTkLabel(self.results, text="Searching…", font=font(11), text_color=T["muted"]).pack(anchor="w")

        def done(res):
            for w in self.results.winfo_children():
                w.destroy()
            if not res:
                ctk.CTkLabel(self.results, text="No matches.", font=font(11), text_color=T["muted"]).pack(anchor="w")
            for x in res[:4]:
                label = f"{x['name']}  ·  {', '.join(p for p in (x['admin1'], x['country']) if p)}"
                ctk.CTkButton(self.results, text=label, anchor="w", height=30, fg_color=T["surface"],
                              hover_color=T["surface2"], text_color=T["text"], border_width=1,
                              border_color=T["border"], font=font(11),
                              command=lambda x=x: self.pick(x)).pack(fill="x", pady=2)

        def failed(exc):
            for w in self.results.winfo_children():
                w.destroy()
            ctk.CTkLabel(self.results, text="Place search needs an internet connection - enter coordinates "
                         "manually below.", font=font(11), text_color=T["warn"], wraplength=430,
                         justify="left").pack(anchor="w")

        self.app.run_bg(lambda: wc.geocode(q), done, failed)

    def pick(self, x):
        for e, v in ((self.name, x["name"]), (self.country, x["country"]), (self.lat, f"{x['lat']:.4f}"),
                     (self.lon, f"{x['lon']:.4f}")):
            e.delete(0, "end")
            e.insert(0, v)

    def save(self):
        try:
            args = (self.name.get(), self.lat.get(), self.lon.get(), self.country.get(), self.notes.get())
            if self.loc:
                self.app.store.update_location(self.loc["id"], *args)
                new_id = self.loc["id"]
            else:
                new_id = self.app.store.add_location(*args)
        except ValueError as exc:
            return self.fail(str(exc))
        self.destroy()
        self.app.after_location_saved(new_id, created=self.loc is None)


class LocationRow(ctk.CTkFrame):
    def __init__(self, master, loc, selected, on_click):
        super().__init__(master, fg_color=T["surface"] if selected else "transparent", corner_radius=12, height=58,
                         border_width=1 if selected else 0, border_color=T["border"])
        self.selected = selected
        self.grid_propagate(False)
        self.grid_columnconfigure(1, weight=1)
        bar = ctk.CTkFrame(self, width=3, height=34, corner_radius=2, fg_color=T["accent"] if selected else "transparent")
        bar.grid(row=0, column=0, rowspan=2, sticky="ns", padx=(6, 8), pady=12)
        n = loc["n_readings"]
        sub = (f"{loc['country'] or '—'}  ·  {n} days" if n else f"{loc['country'] or '—'}  ·  no data yet")
        self.a = ctk.CTkLabel(self, text=loc["name"], font=font(13, True), text_color=T["text"], anchor="w")
        self.b = ctk.CTkLabel(self, text=sub, font=font(11), text_color=T["muted"], anchor="w")
        self.a.grid(row=0, column=1, sticky="sw", pady=(8, 0))
        self.b.grid(row=1, column=1, sticky="nw", pady=(0, 8))
        for w in (self, self.a, self.b, bar):
            w.bind("<Button-1>", lambda _e, i=loc["id"]: on_click(i))
            w.bind("<Enter>", lambda _e: self._hover(True))
            w.bind("<Leave>", lambda _e: self._hover(False))

    def _hover(self, on):
        if not self.selected:
            self.configure(fg_color=T["surface2"] if on else "transparent")


class LocationsMixin:
    """Sidebar: location list, add / edit / delete, and the forecast-model picker."""

    def _build_sidebar(self):
        sb = ctk.CTkFrame(self, width=288, corner_radius=0, fg_color=T["sidebar"], border_width=0)
        sb.grid(row=0, column=0, sticky="nsw")
        sb.grid_propagate(False)
        sb.grid_rowconfigure(2, weight=1)
        sb.grid_columnconfigure(0, weight=1)
        self.sidebar = sb
        brand = ctk.CTkFrame(sb, fg_color="transparent")
        brand.grid(row=0, column=0, sticky="ew", padx=22, pady=(24, 4))
        logo = tk.Canvas(brand, width=40, height=40, bg=T["sidebar"], highlightthickness=0, cursor="hand2")
        logo.pack(side="left")
        draw_brand_mark(logo, 20, 21, 26, "#3f9a3a", "#1f5a24")
        logo.bind("<Button-1>", lambda e: self.scene.burst(self.scene.W * 0.55, 100))     # tap the logo: a gust of leaves
        t = ctk.CTkFrame(brand, fg_color="transparent")
        t.pack(side="left", padx=12)
        ctk.CTkLabel(t, text="Weather Lab", font=font(17, True), text_color=T["text"], anchor="w").pack(anchor="w")
        ctk.CTkLabel(t, text="History in, forecasts out", font=font(11), text_color=T["muted"], anchor="w").pack(anchor="w")

        head = ctk.CTkFrame(sb, fg_color="transparent")
        head.grid(row=1, column=0, sticky="ew", padx=22, pady=(22, 6))
        ctk.CTkLabel(head, text="LOCATIONS", font=font(10, True), text_color=T["faint"]).pack(side="left")
        ctk.CTkButton(head, text=" Add", image=ui_icon("plus", "white", 14), compound="left", width=66, height=26, corner_radius=8, fg_color=T["accent"],
                      hover_color=T["accent_dim"], text_color="#ffffff", font=font(11, True),
                      command=lambda: LocationDialog(self)).pack(side="right")
        self.loc_list = ctk.CTkScrollableFrame(sb, fg_color="transparent", corner_radius=0)
        self.loc_list.grid(row=2, column=0, sticky="nsew", padx=(12, 6))
        self.loc_list.grid_columnconfigure(0, weight=1)

        actions = ctk.CTkFrame(sb, fg_color="transparent")
        actions.grid(row=3, column=0, sticky="ew", padx=22, pady=(8, 0))
        actions.grid_columnconfigure((0, 1), weight=1)
        ctk.CTkButton(actions, text=" Edit", image=ui_icon("pencil", "ink", 15), compound="left", height=32, fg_color=T["surface"], hover_color=T["panel"], border_width=1,
                      border_color=T["border"], text_color=T["text"], command=self.edit_location).grid(row=0, column=0, sticky="ew", padx=(0, 4))
        ctk.CTkButton(actions, text=" Delete", image=ui_icon("trash-2", "danger", 15), compound="left", height=32, fg_color=T["surface"], hover_color=T["danger_soft"],
                      border_width=1, border_color=T["border"], text_color=T["danger"], command=self.delete_location).grid(row=0, column=1, sticky="ew", padx=(4, 0))

        mdl = ctk.CTkFrame(sb, fg_color="transparent")
        mdl.grid(row=4, column=0, sticky="ew", padx=22, pady=(18, 0))
        ctk.CTkLabel(mdl, text="FORECAST MODEL", font=font(10, True), text_color=T["faint"]).pack(anchor="w")
        self.model_menu = ctk.CTkOptionMenu(
            mdl, values=["Auto", *wc.ALL_MODELS], height=34, fg_color=T["surface"], button_color=T["border"],
            button_hover_color="#c3d2b8", dropdown_fg_color=T["surface"], dropdown_hover_color=T["surface2"],
            text_color=T["text"], dropdown_text_color=T["text"], font=font(12), dropdown_font=font(12),
            command=self.on_model_change)
        self.model_menu.pack(fill="x", pady=(6, 4))
        self.model_hint = ctk.CTkLabel(mdl, text="Auto picks the model with the lowest back-test error.",
                                       font=font(11), text_color=T["muted"], wraplength=240, justify="left", anchor="w")
        self.model_hint.pack(fill="x")
        # a leafy sprig that sways with the weather and flutters when the pointer brushes it
        Branch(sb, self.theme, self.ticker, width=288, height=104, bg=T["sidebar"]).grid(row=5, column=0, sticky="sew", pady=(6, 0))

    def load_locations(self):
        for w in self.loc_list.winfo_children():
            w.destroy()
        for loc in self.store.list_locations():
            LocationRow(self.loc_list, loc, loc["id"] == self.loc_id, self.select_location).pack(fill="x", pady=2)

    def current_loc(self):
        return self.store.get_location(self.loc_id) if self.loc_id else None

    def select_location(self, loc_id):
        self.loc_id = loc_id
        self.analysis = None
        self.job += 1
        self.load_locations()
        self.reload_data()
        if self.raw.empty:
            self.refresh_data(auto=True)
        else:
            self.run_analysis()

    def after_location_saved(self, loc_id, created):
        self.toast("Location added" if created else "Location updated", "ok")
        if created or loc_id != self.loc_id:
            self.select_location(loc_id)
        else:
            self.load_locations()
            self.reload_data()

    def edit_location(self):
        loc = self.current_loc()
        if loc:
            LocationDialog(self, loc)

    def delete_location(self):
        loc = self.current_loc()
        if not loc:
            return
        if not confirm(self, f"Delete {loc['name']}?", "This permanently removes the location and all of its stored readings."):
            return
        self.store.delete_location(loc["id"])
        self.toast(f"Deleted {loc['name']}", "ok")
        self.loc_id = None
        locs = self.store.list_locations()
        if locs:
            self.select_location(locs[0]["id"])
        else:
            self.analysis, self.raw = None, pd.DataFrame()
            self.load_locations()
            self.h_title.configure(text="No locations")
            self.h_sub.configure(text="Add a location to get started")
            self.reload_data()

    def shown_model(self):
        a = self.analysis
        if not a:
            return None
        return a.best if self.model_choice == "Auto" else self.model_choice

    def on_model_change(self, choice):
        self.model_choice = choice
        a = self.analysis
        if choice == "Auto":
            self.model_hint.configure(text="Auto picks the model with the lowest back-test error." +
                                      (f" Currently: {a.best}." if a else ""))
        else:
            self.model_hint.configure(text=f"Showing {choice} forecasts everywhere.")
        self.render_overview()
        self.render_models()

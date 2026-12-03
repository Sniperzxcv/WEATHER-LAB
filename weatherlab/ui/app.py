"""Main window: the shell (header, tabs) that wires every feature mixin together."""
from __future__ import annotations

import queue

import customtkinter as ctk
import pandas as pd

import weatherlab as wc
from .widgets import T, font, init_theme
from .data_tab import DataTabMixin
from .hero import MoodMixin
from .history_models import HistoryMixin, ModelsMixin
from .locations import LocationsMixin
from .motion import Ticker
from .overview import OverviewMixin
from .theme import Theme
from .workflow import WorkflowMixin


class App(MoodMixin, LocationsMixin, DataTabMixin, OverviewMixin, HistoryMixin, ModelsMixin, WorkflowMixin, ctk.CTk):
    """Main window: lays out the shell and wires the feature mixins together."""

    TABS = ["Overview", "History", "Models", "Data"]

    def __init__(self, db_path=None):
        ctk.set_appearance_mode("light")
        super().__init__(fg_color=T["bg"])
        init_theme()
        self.title("Weather Lab")
        self.geometry("1380x900")
        self.minsize(1240, 780)
        self.ticker = Ticker(self, fps=30)           # the one animation loop
        self.theme = Theme(self.ticker, "sunny")     # weather mood -> colours
        self.theme.attach(self)
        self.theme.hidden = self._on_hidden_tab
        self.theme.add_listener(self._on_theme)
        self._theme_dirty = False
        self.protocol("WM_DELETE_WINDOW", self._close)
        self.store = wc.Store(db_path)
        self.loc_id = None
        self.raw = pd.DataFrame()
        self.analysis: wc.Analysis | None = None
        self.model_choice = "Auto"
        self.hist_var, self.hist_range = "temp_mean", 90
        self.q = queue.Queue()
        self.job = 0
        self.busy_refresh = False
        self._analysis_after = None
        self._toast_after = None
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)
        self._build_sidebar()
        self._build_main()
        self._style_tree()
        self._build_toast()
        self.after(60, self._poll)
        self.ticker.start()
        self.load_locations()
        locs = self.store.list_locations()
        if locs:
            self.select_location(locs[0]["id"])
        else:
            self.refresh_hero()

    def _close(self):
        self.ticker.stop()
        self.destroy()

    def _on_theme(self, _pal, final):
        """Matplotlib charts only pick up a new accent colour once the transition has settled."""
        if not final:
            return
        self._style_tree()                      # ttk styles don't follow the animation, so re-apply once it settles
        if not self.raw.empty and self.hist_var == "precip":
            self.render_history()

    def _on_hidden_tab(self, path):
        cur = getattr(self, "current_tab", None)
        return any(path == str(f) or path.startswith(str(f) + ".")
                   for name, f in getattr(self, "tabs", {}).items() if name != cur)

    def _build_main(self):
        main = ctk.CTkFrame(self, fg_color="transparent")
        main.grid(row=0, column=1, sticky="nsew", padx=(24, 24), pady=(20, 18))
        main.grid_columnconfigure(0, weight=1)
        main.grid_rowconfigure(2, weight=1)

        self._build_hero(main)
        main.grid_rowconfigure(2, weight=1)
        self.h_title.configure(text="Weather Lab")

        bar = ctk.CTkFrame(main, fg_color="transparent")
        bar.grid(row=1, column=0, sticky="ew", pady=(16, 12))
        bar.grid_columnconfigure(1, weight=1)
        self.tab_btn = ctk.CTkSegmentedButton(
            bar, values=self.TABS, command=self.show_tab, height=34, corner_radius=10, fg_color=T["surface"],
            selected_color=T["accent_soft"], selected_hover_color=T["accent_soft"], unselected_color=T["surface"],
            unselected_hover_color=T["surface2"], text_color=T["text"], font=font(12, True))
        self.tab_btn.grid(row=0, column=0, sticky="w")
        prog = ctk.CTkFrame(bar, fg_color="transparent")
        prog.grid(row=0, column=1, sticky="e")
        self.status = ctk.CTkLabel(prog, text="", font=font(11), text_color=T["muted"])
        self.status.pack(side="left", padx=(0, 10))
        self.progress = ctk.CTkProgressBar(prog, width=150, height=6, progress_color=T["accent"], fg_color=T["border"])
        self.progress.set(0)

        self.body = ctk.CTkFrame(main, fg_color="transparent")
        self.body.grid(row=2, column=0, sticky="nsew")
        self.body.grid_columnconfigure(0, weight=1)
        self.body.grid_rowconfigure(0, weight=1)
        self.tabs = {}
        for name in self.TABS:
            f = ctk.CTkFrame(self.body, fg_color="transparent")
            f.grid(row=0, column=0, sticky="nsew")
            f.grid_columnconfigure(0, weight=1)
            f.grid_rowconfigure(0, weight=1)
            self.tabs[name] = f
        self._build_overview(self.tabs["Overview"])
        self._build_history(self.tabs["History"])
        self._build_models(self.tabs["Models"])
        self._build_data(self.tabs["Data"])
        self.tab_btn.set("Overview")
        self.show_tab("Overview")

    def show_tab(self, name):
        self.tabs[name].lift()
        self.current_tab = name

    def empty_state(self, parent, title, text, button=None, command=None):
        f = ctk.CTkFrame(parent, fg_color=T["surface"], corner_radius=14, border_width=1, border_color=T["border"])
        inner = ctk.CTkFrame(f, fg_color="transparent")
        inner.place(relx=0.5, rely=0.45, anchor="center")
        ctk.CTkLabel(inner, text=title, font=font(18, True), text_color=T["text"]).pack()
        lab = ctk.CTkLabel(inner, text=text, font=font(12), text_color=T["muted"], wraplength=460, justify="center")
        lab.pack(pady=(6, 14))
        f.btn = ctk.CTkButton(inner, text=button or "", height=36, fg_color=T["accent"], hover_color=T["accent_dim"],
                              text_color="#ffffff", font=font(12, True), command=command)
        if button:
            f.btn.pack()
        f.title_lbl, f.text_lbl = inner.winfo_children()[0], lab
        return f

    @staticmethod
    def set_empty(f, title, text, show_btn):
        f.title_lbl.configure(text=title)
        f.text_lbl.configure(text=text)
        if show_btn:
            f.btn.pack()
        else:
            f.btn.pack_forget()
        f.lift()

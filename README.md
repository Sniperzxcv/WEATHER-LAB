# Weather Lab

Desktop weather app: shows past weather and forecasts the next 7 days with machine-learning models
(Ridge, Random Forest, Gradient Boosting and an Ensemble), back-tested against "tomorrow = today".

    pip install -r requirements.txt     # Linux may also need: sudo apt install python3-tk
    python main.py                      # data in ~/.weather_lab/weather.db  (or: --db my.db)

Live history comes from Open-Meteo (free, no key). Offline, the app loads clearly-labelled demo data.

**Optional LightGBM + "Why tomorrow looks like this".** If `lightgbm` is installed (`pip install lightgbm`) it joins the
line-up and the ensemble; without it the app uses the other three models and nothing breaks. On demo data it scores
about the same as scikit-learn's histogram boosting, so treat it as an extra voice, not an upgrade (it adds ~30% to
training time). Its real value is the explanation: the Models tab splits tomorrow's forecast of temperature, humidity,
rain, wind or pressure into the push from each group of inputs (exact TreeSHAP for LightGBM, exact linear contributions
for Ridge when LightGBM is absent). The pieces add up to that model's own forecast; the tests check it.

**Seasonal-normal features.** Weather is mostly "normal for the season plus a deviation that fades over a few days".
`forecasting.Climatology` fits a smooth yearly curve (mean + 2 harmonics) per variable, and every day gets three extra
inputs per variable: how far today is from normal (anomaly), how persistently (7-day anomaly) and how much the normal
itself moves by the forecast day. In the back-test the curve is fitted on the training days only. Whether they help is
data-dependent, so measure it: `python tools/compare_features.py weather.db` trains with and without them and prints
the error of each model both ways (set `USE_CLIMATOLOGY = False` in `constants.py` to drop them).

**Walk-forward validation.** The back-test is not one lucky split: the last 40% of the history is cut into 4 test
periods, and for each one the models are trained only on the days before it (an expanding window) and then forecast
every day inside it, exactly as the app does day to day. Errors are pooled for the scoreboard and for calibrating the ranges, and kept
per period on the Models tab ("Consistency across test periods"). A model only counts as better than "tomorrow = today"
if it wins overall *and* in at least half the periods. Folds run in parallel processes (serial fallback if that isn't
available). Under 200 days of history it falls back to a single 78/22 split.

**Calibrated ranges and a real chance of rain.** The 80% band used to be "forecast ± 1.28 × the typical error": the same
width every day, symmetric, and never checked. Now (`forecasting.py`, `_Quant` / `_calibrate_bands`):

- *Shape from quantile models.* Boosted quantile regressors (10% / 90%) learn how big and how lopsided the error of a Ridge
  baseline tends to be in the current situation (season, recent anomalies, ...), so the range can be wider on harder days.
  They model the error, not the weather, which keeps them stable. The edges are offsets, so they go around any model's own forecast.
- *Size from conformal calibration.* For every model, variable and forecast day, the back-test errors say how far each
  edge must move for exactly 80% of unseen days to land inside (the ceil((n+1) x 80%)-th smallest miss).
- *Rainfall is one-sided.* It can't go below 0 mm and ~70% of days are exactly 0, so its range is [0, the amount not exceeded
  on 80% of days]. A symmetric range wasted half its budget below zero (it covered ~91% of days instead of 80%).
- *Chance of rain.* A classifier (boosted trees + regularised logistic regression, averaged) says how likely a day is wet
  (>= `RAIN_MM` = 1 mm), then Platt scaling, fitted on the out-of-sample back-test days, makes "70%" mean 70%. The Overview shows
  it on every day card ("24% rain" above the amount), the rain chart plots it on a 0-100% axis, and a day with
  >= `RAIN_LIKELY` (60%) gets a rain icon and mood even if its average amount is small.
- *Everything is checked, not asserted.* The Models tab shows, for each variable, the share of unseen days inside the
  range before and now, plus the average width, and a reliability chart for the rain chance (stated chance vs how often it
  was wet) with its Brier score against "always say the usual share" and "wet if wet today". All of it is leave-one-fold-out:
  a test period's range is sized from the *other* periods' errors, so nothing is graded on its own answers. The live track
  record scores the chance of rain too, with the same Brier score.

What to expect. On the (random-noise) demo data the old ranges were already about right for temperature, humidity, wind
and pressure, so the new ones are not tighter there: they hit 80% like before and are ~4% wider (the price of
estimating the shape). They pay off when the error depends on the situation: with noise that is large in May-Oct and zero
otherwise, the old fixed range covered 95% of days in the quiet season and 64% in the noisy one, the new one 85% / 77%,
and its interval score is ~6% better (`tests/test_calibration.py`). Rainfall's range is genuinely better calibrated (80%
vs 91%) and ~60% narrower. The chance of rain only has skill where rain can be predicted: on demo data, whose rain is mostly
random, it beats "always the usual share" by ~4%; on a test series where rain follows humidity it is 17% better overall and
near-perfect for tomorrow. Judge it on your real data. Cost: ~30% more training time (the extra quantile and rain fits).
Coverage is a *marginal* guarantee: right on average, not guaranteed on every kind of day.

**Live track record.** Every time the models are retrained on live data, all their forecasts (every model, day and
variable, with the 80% band, and the chance of rain) are saved to the `forecasts` table (`tracking.py`). As real days arrive they are scored
against what happened, next to a "stays as it was" baseline on the very same days, and shown on the Models tab. This is
the honest accuracy number: the back-test replays the past, this is what was predicted *before* it happened. Demo data
is never logged or scored.

**History & storage.** A refresh keeps 5 years of daily history (`HISTORY_YEARS` in `constants.py`; Open-Meteo's ERA5
archive goes back to 1940). The first refresh downloads it in one-year requests; later refreshes fetch only the new
tail plus a 14-day overlap (recent days get revised) and rewrite only rows whose values changed. Every reading carries
an `updated_at` timestamp, manual edits are never overwritten, and the SQLite file runs in WAL mode so a refresh never
blocks the UI. Older databases are migrated automatically.

## The look: a light, leafy UI that follows the weather

The whole app is tinted by a **weather mood** - twelve of them:

| calm | windy | wet | severe |
|---|---|---|---|
| Sunny, Partly, Cloudy, Fog, Heat | Windy, Gale | Rain, Flood | Storm, Typhoon, Tornado |

The mood is always automatic: it follows tomorrow's forecast (rain, humidity, wind and max temperature). Changing mood cross-fades the page, sidebar, accent colour, sky, sun and
clouds over ~1 second, and each severe mood has its own scene: wind streaks (gale), a rotating spiral with an eye
(typhoon), a swaying funnel with spiralling debris (tornado), rising muddy water with floating leaves (flood), heat haze
and a bigger sun (heat), drifting mist banks (fog). A tornado cannot be read from daily weather data, so it is never
chosen.

The banner's left panel also shows **wind** (daily max, km/h, with a Beaufort-style word), **humidity**, the
**local time** at the selected location and the **moon** - phase name, how much of it is lit and which side (the lit
side flips between the northern and southern hemisphere). Wind and humidity describe the same day as the headline
temperature (tomorrow's forecast, or the last observation while the models train). The local time uses the location's real time zone (saved from Open-Meteo on the first refresh, so daylight saving
is handled; e.g. Tangub shows Manila time); the moon phase is computed offline.

Things to try:

* move the mouse over the banner - leaves and raindrops get pushed along, clouds drift with a parallax shift
* click the banner - a gust scatters the leaves; click the sun to make it pulse; click a cloud for a shower
  (in a storm it also flashes lightning)
* brush the leafy branch at the bottom of the sidebar; click the leaf logo for a gust
* every weather icon is a real animation (free Meteocons set); line icons on buttons come from Lucide
* hover a day in the 7-day forecast - the card lights up and its icon speeds up

## Layout

    main.py                      entry point
    weatherlab/
        constants.py             variables, units, model names, limits
        data.py                  validation, SQLite Store (CRUD), Open-Meteo + demo data
        forecasting.py           features, models, back-test, 7-day forecast, insights
        ui/
            app.py               main window: tabs, animation loop + theme, wires the mixins together
            theme.py             design tokens, the six weather moods, animated Theme (palette cross-fade)
            motion.py            colour maths, Ticker (the single frame loop), Tween, count-up numbers
            scene.py             banner canvas: sky, sun, clouds, rain, falling leaves, lightning, interaction
            foliage.py           leaf geometry, brand mark, the swaying sidebar branch
            icons.py             animated weather icons (Meteocons) + button/KPI icons (Lucide)
            astro.py             moon phase + shape, approximate local time, wind / humidity wording
            hero.py              banner widgets (badge, refresh, wind/humidity/time/moon) + automatic mood logic
            widgets.py           fonts, Matplotlib style, Hover, Card, ChartCard, Dialog, hover_card
            locations.py         sidebar, add/edit/delete location, model picker
            overview.py          KPI cards (count-up), 7-day strip, outlook + rainfall charts
            history_models.py    History tab and Models tab
            data_tab.py          readings table: add/edit/delete, filters, CSV import/export
            workflow.py          background threads, toasts, refresh + analysis pipeline
    assets/icons/                pre-rendered icon sprite sheets/PNGs + LICENSES.md (MIT / ISC)
    tools/build_icons.py         regenerates assets/icons from the free Meteocons + Lucide sets
    tests/
        test_core.py             no GUI needed:  python tests/test_core.py
        test_explain.py          no GUI: explanations add up exactly (Ridge, LightGBM TreeSHAP), works without LightGBM
        test_features.py         no GUI: seasonal-normal curve, anomaly features, causality
        test_validation.py       no GUI: walk-forward folds, no-leakage check, baseline rule, serial fallback
        test_tracking.py         no GUI: forecast log + live scoring with exact known errors
        test_calibration.py      no GUI: conformal ranges hold ~80%, right in both seasons, honest rain chance, edge cases, Brier scoring
        gui_calibration.py       Overview rain chances + Models-tab calibration table and reliability chart (xvfb-run -a ...; optional screenshot dir)
        gui_tracking.py          the Live track record card (also: demo data is never tracked)
        test_history.py          no GUI, no network (fake Open-Meteo): 5-year pull, incremental refresh, migration, offline
        test_theme.py            no GUI needed:  contrast (WCAG) of every mood, mood mapping
        gui_smoke.py             drives every CRUD flow (headless: xvfb-run -a python tests/gui_smoke.py)
        gui_theme.py             moods, transitions, scene interaction, hero stats (xvfb-run -a python tests/gui_theme.py)

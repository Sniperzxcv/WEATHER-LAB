"""
Shared constants: the weather variables, model names and the forecasting limits.

Units: temperature degC, humidity %, precipitation mm, wind km/h, pressure hPa.
Kept free of imports so every other module can depend on it without cycles.
"""
VARS = ["temp_max", "temp_min", "temp_mean", "humidity", "precip", "wind", "pressure"]
LABELS = {
    "temp_max": "High temp", "temp_min": "Low temp", "temp_mean": "Mean temp",
    "humidity": "Humidity", "precip": "Rainfall", "wind": "Wind (max)", "pressure": "Pressure",
}
UNITS = {
    "temp_max": "°C", "temp_min": "°C", "temp_mean": "°C",
    "humidity": "%", "precip": "mm", "wind": "km/h", "pressure": "hPa",
}
def _optional_models() -> list[str]:
    """Models that need an extra package; they join the line-up only if it imports (pip install lightgbm)."""
    try:
        __import__("lightgbm")
    except Exception:  # noqa: BLE001 - not installed, or its native library is missing
        return []
    return ["LightGBM"]


MODEL_NAMES = ["Ridge", "Random Forest", "Gradient Boosting", *_optional_models()]
EXPLAINER = "LightGBM" if "LightGBM" in MODEL_NAMES else "Ridge"   # exact per-input contributions (TreeSHAP / linear)
ENSEMBLE = "Ensemble"                      # simple average of all the models above
ALL_MODELS = [*MODEL_NAMES, ENSEMBLE]
HISTORY_YEARS = 5      # how much history a refresh keeps (Open-Meteo's ERA5 archive reaches back to 1940)
HISTORY_DAYS = 365 * HISTORY_YEARS
MIN_DAYS = 90          # minimum history needed to train + back-test
MAX_GAP_DAYS = 10      # a hole longer than this splits the history; only the latest part is used
USE_CLIMATOLOGY = True  # seasonal-normal / anomaly features (see forecasting.Climatology, tools/compare_features.py)
FOLDS = 4              # rolling (walk-forward) back-test folds on a long history
FOLD_START = 0.6       # the first fold's models are trained on the first 60% of the history ...
FOLD_MIN_DAYS = 200    # ... and below this many days there is one split (78/22) as before
HORIZON = 7            # forecast days
BAND = 0.80            # share of real days a forecast range should contain (the "80% range")
RAIN_MM = 1.0          # a "wet day" is one with at least this much rain (mm)
ONE_SIDED = ("precip",)   # ranges with a hard floor at 0: [0, upper edge], the whole miss budget on top
RAIN_LIKELY = 0.6      # at or above this chance of a wet day the icon / mood treat the day as rainy
DIRECT_VARS = {"precip"}  # modelled directly; everything else as day-to-day change

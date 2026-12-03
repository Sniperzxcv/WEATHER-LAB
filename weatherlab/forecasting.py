"""
Forecasting engine: feature engineering, the three regressors, back-testing and the 7-day forecast.

Strategy: one model per forecast day ("direct" multi-horizon) so errors don't compound the way
they do when a one-day model is fed its own output.

Back-test = walk-forward validation. The last 40% of the history is cut into FOLDS blocks. For each block the models
are trained only on the days *before* it (an expanding window), then forecast every day inside it, so each prediction is
out-of-sample and the models are retrained as time moves on - which is how the app really runs. Errors from all blocks
are pooled for the scoreboard and the 80% bands, and kept per block to show whether a model's edge is consistent or
just one lucky stretch. Short histories (< FOLD_MIN_DAYS) use a single 78/22 split. Final models are re-trained on
everything.

Uncertainty is calibrated, not assumed. Quantile models (10% / 90%) give every forecast an asymmetric range that
depends on the situation, and conformal calibration on the walk-forward errors sizes it so that ~80% of unseen days
really land inside (`_Quant`, `_calibrate_bands`). A classifier answers "will it rain (>= RAIN_MM)?" with a
probability that is Platt-calibrated on the same out-of-sample days (`_Rain`, `_rain_report`). Both are checked
leave-one-fold-out and reported on the Models tab, next to the old "1.28 x RMSE" ranges they replace.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from statistics import NormalDist

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .constants import (ALL_MODELS, BAND, DIRECT_VARS, ENSEMBLE, EXPLAINER, FOLD_MIN_DAYS, FOLD_START, FOLDS, HORIZON,
                        LABELS, MAX_GAP_DAYS, MIN_DAYS, MODEL_NAMES, ONE_SIDED, RAIN_MM, USE_CLIMATOLOGY, VARS)

# --------------------------------------------------------------------------- #
# Feature engineering
# --------------------------------------------------------------------------- #
def prepare(raw: pd.DataFrame) -> pd.DataFrame:
    """Turn stored readings into a gap-free daily frame indexed by date."""
    if raw is None or raw.empty:
        raise ValueError("No readings for this location yet")
    df = raw.copy()
    df.index = pd.to_datetime(df["date"])
    df = df[VARS].astype(float).sort_index()
    # Keep only the latest stretch without a big hole, so a stray old reading can't drag
    # months of interpolated filler into training.
    observed = df.index.to_series()
    gaps = observed.diff() > pd.Timedelta(days=MAX_GAP_DAYS)
    if gaps.any():
        df = df.loc[observed[gaps].iloc[-1]:]
    df = df.reindex(pd.date_range(df.index.min(), df.index.max(), freq="D"))
    df["temp_mean"] = df["temp_mean"].fillna((df["temp_max"] + df["temp_min"]) / 2)
    for k in VARS:
        if k == "precip":
            df[k] = df[k].fillna(0.0)
        else:
            df[k] = df[k].interpolate(limit=7, limit_direction="both").ffill().bfill()
    if df.isna().any(axis=None):
        raise ValueError("Readings are missing whole variables - nothing to train on")
    if len(df) < MIN_DAYS:
        raise ValueError(f"Need at least {MIN_DAYS} consecutive days of history (have {len(df)})")
    return df


class Climatology:
    """The seasonal normal of every variable: a smooth curve through the year (a mean plus two yearly harmonics),
    fitted to the history it is given. Weather is mostly "normal for the season, plus a deviation that fades over a
    few days", so the features below give the models both parts: the deviation (anomaly) and how much the normal
    itself will move by the forecast day. With under ~10 months of data the curve is just the mean (no seasonal shape
    can be learned yet)."""

    MIN_SPAN_DAYS = 300
    HARMONICS = 2

    def __init__(self, coefs: dict[str, np.ndarray], k: int):
        self.coefs, self.k = coefs, k

    @staticmethod
    def _design(index: pd.DatetimeIndex, k: int) -> np.ndarray:
        t = 2 * np.pi * index.day_of_year.to_numpy() / 365.25
        cols = [np.ones(len(index))]
        for j in range(1, k + 1):
            cols += [np.sin(j * t), np.cos(j * t)]
        return np.column_stack(cols)

    @classmethod
    def fit(cls, df: pd.DataFrame) -> "Climatology":
        k = cls.HARMONICS if (df.index[-1] - df.index[0]).days >= cls.MIN_SPAN_DAYS else 0
        coefs = {}
        for v in VARS:
            y = df[v].dropna()
            coefs[v] = np.linalg.lstsq(cls._design(y.index, k), y.to_numpy(float), rcond=None)[0]
        return cls(coefs, k)

    def at(self, index: pd.DatetimeIndex) -> pd.DataFrame:
        D = self._design(index, self.k)
        return pd.DataFrame({v: D @ c for v, c in self.coefs.items()}, index=index)


def make_features(df: pd.DataFrame, h: int = 1, clim=None) -> pd.DataFrame:
    """Features known at the end of day t, used to predict day t+h.

    `clim` is the Climatology to measure anomalies against: None fits one on `df` itself, False leaves the
    climatology features out. In a back-test it must be fitted on the training days only (see _backtest_fold)."""
    cols = {}
    for v in VARS:
        s = df[v]
        cols[f"{v}|today"] = s
        cols[f"{v}|yday"] = s.shift(1)
        cols[f"{v}|2d ago"] = s.shift(2)
        cols[f"{v}|6d ago"] = s.shift(6)
        cols[f"{v}|3d avg"] = s.rolling(3).mean()
        cols[f"{v}|7d avg"] = s.rolling(7).mean()
        cols[f"{v}|14d avg"] = s.rolling(14, min_periods=7).mean()
    cols["pressure|1d change"] = df["pressure"] - df["pressure"].shift(1)
    if clim is not False:
        clim = Climatology.fit(df) if clim is None else clim
        norm_now = clim.at(df.index)
        norm_then = clim.at(df.index + pd.Timedelta(days=h)).set_axis(df.index)      # the normal on day t+h, filed under day t
        anom = df[VARS] - norm_now
        for v in VARS:
            cols[f"{v}|anomaly"] = anom[v]                                  # how unusual today is for the season
            cols[f"{v}|anomaly 7d"] = anom[v].rolling(7, min_periods=4).mean()   # ... and how persistently so
            cols[f"{v}|season shift"] = norm_then[v] - norm_now[v]          # how much the normal moves by day t+h
    doy = (df.index + pd.Timedelta(days=h)).day_of_year.to_numpy()
    cols["season|sin"] = np.sin(2 * np.pi * doy / 365.25)
    cols["season|cos"] = np.cos(2 * np.pi * doy / 365.25)
    return pd.DataFrame(cols, index=df.index)


def _targets(df: pd.DataFrame, h: int) -> pd.DataFrame:
    """What to learn for horizon h: change vs. today (rainfall: the amount itself)."""
    nxt = df.shift(-h)
    y = nxt - df
    for v in DIRECT_VARS:
        y[v] = nxt[v]
    return y


def _clean_frame(f: pd.DataFrame) -> pd.DataFrame:
    f = f.copy()
    f["humidity"] = f["humidity"].clip(0, 100)
    f["precip"] = f["precip"].clip(lower=0)
    f["wind"] = f["wind"].clip(lower=0)
    f["temp_max"] = np.maximum(f["temp_max"], f["temp_mean"])
    f["temp_min"] = np.minimum(f["temp_min"], f["temp_mean"])
    return f


class _Reg:
    """Multi-output regressor with standardised targets, shared by all three model types."""

    def __init__(self, kind: str, seed: int = 7, n_jobs: int = -1):
        self.kind, self.seed, self.n_jobs = kind, seed, n_jobs

    def _make(self):
        if self.kind == "Ridge":
            return make_pipeline(StandardScaler(), Ridge(alpha=15.0))
        if self.kind == "Random Forest":
            return RandomForestRegressor(n_estimators=90, min_samples_leaf=4, max_features=0.5,
                                         n_jobs=self.n_jobs, random_state=self.seed)
        if self.kind == "LightGBM":
            import lightgbm as lgb
            return MultiOutputRegressor(lgb.LGBMRegressor(
                n_estimators=80, learning_rate=0.07, num_leaves=8, min_child_samples=15, subsample=0.8, subsample_freq=1,
                colsample_bytree=0.7, reg_lambda=1.0, n_jobs=1, verbosity=-1, random_state=self.seed))
        # histogram-based boosting: same idea as classic gradient boosting, ~20x faster on years of data
        return MultiOutputRegressor(HistGradientBoostingRegressor(
            max_iter=90, max_depth=3, learning_rate=0.06, min_samples_leaf=12, l2_regularization=1.0,
            random_state=self.seed))

    def fit(self, X: pd.DataFrame, Y: pd.DataFrame):
        self.mu, self.sd = Y.mean().to_numpy(), Y.std().to_numpy() + 1e-9
        self.model = self._make().fit(X.to_numpy(), (Y.to_numpy() - self.mu) / self.sd)
        return self

    def contributions(self, X: pd.DataFrame):
        """Exact additive explanation of the prediction for the single row X, in the units of the targets
        (change from today for most variables, the amount itself for rainfall). Returns (contrib, base) with
        contrib[output, feature] and base[output], so  prediction = base + contrib.sum(axis=1).
        Ridge: coefficient x standardised input. LightGBM: TreeSHAP (pred_contrib)."""
        x = X.to_numpy(float)
        if self.kind == "Ridge":
            scaler, ridge = self.model[0], self.model[1]
            c = ridge.coef_ * scaler.transform(x)                  # (outputs, features)
            return c * self.sd[:, None], np.asarray(ridge.intercept_) * self.sd + self.mu
        if self.kind == "LightGBM":
            parts = np.vstack([est.predict(x, pred_contrib=True)[0] for est in self.model.estimators_])
            return parts[:, :-1] * self.sd[:, None], parts[:, -1] * self.sd + self.mu
        raise ValueError(f"{self.kind} has no exact explanation")

    def predict(self, X: pd.DataFrame, cur: pd.DataFrame) -> pd.DataFrame:
        """Predicted weather h days after each row of X (cur = the values on those rows)."""
        y = self.model.predict(X.to_numpy()) * self.sd + self.mu
        out = pd.DataFrame(index=X.index, columns=VARS, dtype=float)
        for j, v in enumerate(VARS):
            out[v] = y[:, j] if v in DIRECT_VARS else cur[v].to_numpy() + y[:, j]
        return _clean_frame(out)


def _xy(df: pd.DataFrame, h: int, clim=None):
    """Training rows for horizon h: features known at the end of each day and what happened h days later."""
    X, Y = make_features(df, h, clim), _targets(df, h)
    ok = X.notna().all(axis=1) & Y.notna().all(axis=1)
    return X[ok], Y[ok]


def _fit_h(kind: str, df: pd.DataFrame, h: int, n_jobs: int = -1, clim=None) -> _Reg:
    X, Y = _xy(df, h, clim)
    return _Reg(kind, n_jobs=n_jobs).fit(X, Y)


# --------------------------------------------------------------------------- #
# Uncertainty: quantile ranges, conformal calibration, rain probability
# --------------------------------------------------------------------------- #
_ALPHA = 1.0 - BAND
_Q_LO, _Q_HI = _ALPHA / 2, 1.0 - _ALPHA / 2


class _Quant:
    """Quantile regressors for the lower and upper edge of the range (10% / 90%), one pair per variable. Unlike a fixed
    +-1.28 x RMSE they can be lopsided and wider on days that are harder to call.

    They model the *error*, not the weather: each is trained on what a plain Ridge model gets wrong in training (target
    minus its fitted value), so all the boosted trees have to learn is how big and how lopsided the error tends to be
    in this situation - a much easier, steadier job than predicting the weather itself, which keeps the ranges from
    getting noisy. The edges come out as offsets from the point forecast, so they can be put around any model's
    forecast. Rainfall is the exception: it cannot be below 0 and ~70% of days are exactly 0, so it is modelled directly
    and only has an upper edge, the amount not exceeded on BAND of days: its range is [0, that].

    This is only the first draft of the range; `_calibrate_bands` fixes its size."""

    PARAMS = dict(max_iter=40, max_depth=2, learning_rate=0.05, min_samples_leaf=60, l2_regularization=5.0)   # errors: little signal, keep it smooth
    PARAMS_DIRECT = dict(max_iter=60, max_depth=3, learning_rate=0.08, min_samples_leaf=20, l2_regularization=1.0)   # rainfall itself

    def __init__(self, seed: int = 7):
        self.seed = seed

    def _one(self, X, y, q, direct=False):
        return HistGradientBoostingRegressor(loss="quantile", quantile=q, random_state=self.seed,
                                             **(self.PARAMS_DIRECT if direct else self.PARAMS)).fit(X, y)

    def fit(self, X: pd.DataFrame, Y: pd.DataFrame):
        Xn = X.to_numpy()
        base = _Reg("Ridge")
        base.fit(X, Y)
        resid = Y.to_numpy() - (base.model.predict(Xn) * base.sd + base.mu)      # what Ridge gets wrong on its training days
        self.base = base
        self.models = {}
        for j, v in enumerate(VARS):
            if v in ONE_SIDED:
                self.models[v] = [None, self._one(Xn, Y[v].to_numpy(), BAND, direct=True)]
            else:
                self.models[v] = [self._one(Xn, resid[:, j], q) for q in (_Q_LO, _Q_HI)]
        return self

    def predict(self, X: pd.DataFrame, cur=None):
        """(lower, upper) edge frames: offsets from the point forecast (<= 0 and >= 0), in the variables' own units;
        for one-sided variables the upper edge is the absolute amount."""
        lo = pd.DataFrame(index=X.index, columns=VARS, dtype=float)
        hi = lo.copy()
        Xn = X.to_numpy()
        for v, (m_lo, m_hi) in self.models.items():
            if m_lo is None:
                lo[v], hi[v] = 0.0, np.maximum(m_hi.predict(Xn), 0.0)
                continue
            a, b = m_lo.predict(Xn), m_hi.predict(Xn)
            lo[v], hi[v] = np.minimum(np.minimum(a, b), 0.0), np.maximum(np.maximum(a, b), 0.0)
        return lo, hi


class _Rain:
    """P(wet day) for one horizon: histogram gradient boosting and a regularised logistic regression, averaged.
    Raw probabilities are a bit over- or under-confident; `_Platt` straightens them out afterwards."""

    def __init__(self, seed: int = 7):
        self.seed = seed

    def fit(self, X: pd.DataFrame, wet: pd.Series):
        wet = np.asarray(wet, dtype=int)
        self.p0, self.models = float(wet.mean()), []
        if wet.sum() < 5 or (1 - wet).sum() < 5:        # (almost) never or always wet in the training days: just the base rate
            return self
        Xn = X.to_numpy(float)
        self.models = [
            HistGradientBoostingClassifier(max_iter=60, max_depth=3, learning_rate=0.06, min_samples_leaf=20,
                                           l2_regularization=1.0, random_state=self.seed).fit(Xn, wet),
            make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=500)).fit(Xn, wet)]
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if not self.models:
            return np.full(len(X), self.p0)
        Xn = X.to_numpy(float)
        return np.mean([m.predict_proba(Xn)[:, 1] for m in self.models], axis=0)


def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


class _Platt:
    """Platt scaling: a 2-parameter logistic map from a raw probability to a calibrated one, fitted on out-of-sample
    forecasts. Needs enough days of both kinds, otherwise it is the identity."""

    def __init__(self, p, y):
        p, y = np.asarray(p, float), np.asarray(y, int)
        self.lr = None
        if len(y) >= 40 and y.sum() >= 5 and (1 - y).sum() >= 5:
            self.lr = LogisticRegression(C=100.0, max_iter=500).fit(_logit(p)[:, None], y)

    def __call__(self, p) -> np.ndarray:
        p = np.asarray(p, float)
        return p if self.lr is None else self.lr.predict_proba(_logit(p)[:, None])[:, 1]


def _conformal_q(scores: np.ndarray, level: float = BAND) -> float:
    """Split-conformal quantile: the ceil((n+1) x level)-th smallest score, so a new day's score is at or below it
    with probability >= level (if the new day resembles the calibration days)."""
    s = np.sort(np.asarray(scores, float)[~np.isnan(scores)])
    if len(s) == 0:
        return 0.0
    return float(s[min(len(s), int(np.ceil((len(s) + 1) * level))) - 1])


def _limit_band(v: str, lo, hi, point):
    """Keep the forecast inside its range and the range inside what the variable can physically be."""
    lo, hi = np.minimum(lo, point), np.maximum(hi, point)
    if v == "humidity":
        lo, hi = np.clip(lo, 0, 100), np.clip(hi, 0, 100)
    elif v in ("precip", "wind"):
        lo = np.maximum(lo, 0.0)
    return lo, hi


def _edges(v: str, point, ql, qh):
    """A model's draft range around its own forecast `point`: the quantile offsets added to it (rainfall: 0 up to the
    quantile amount, stretched to include the forecast itself)."""
    if v in ONE_SIDED:
        return np.zeros_like(point, dtype=float), np.maximum(qh, point)
    return point + ql, point + qh


def fold_edges(n: int) -> list[int]:
    """Cut-offs of the walk-forward folds: [e0, e1, ..., eK]. Fold k trains on days [0, e_k) and forecasts from the
    origins e_k-1 .. e_(k+1)-2, so consecutive folds tile the test period with no gaps and no overlap."""
    if n < FOLD_MIN_DAYS:
        return [int(n * 0.78), n]
    return [int(round(x)) for x in np.linspace(int(n * FOLD_START), n, FOLDS + 1)]


def beats_baseline(pooled_skill: float, fold_skill: list[float]) -> bool:
    """A model only counts as better than 'tomorrow = today' if it is better overall AND in at least half the folds -
    one lucky stretch isn't enough."""
    wins = sum(1 for x in fold_skill if x > 0)
    return bool(pooled_skill > 0 and (len(fold_skill) <= 1 or wins * 2 >= len(fold_skill)))


def _final_fit(kind: str, df: pd.DataFrame, h: int, x_last: pd.DataFrame, cur: pd.DataFrame, clim=None, explain: bool = False):
    """Final model for one (model, horizon) trained on all data: its forecast row and (Random Forest) importances."""
    m = _fit_h(kind, df, h, n_jobs=1, clim=clim)
    expl = m.contributions(x_last) if explain else None
    return m.predict(x_last, cur).iloc[0], (m.model.feature_importances_ if kind == "Random Forest" else None), expl


def _final_extra(df: pd.DataFrame, h: int, x_last: pd.DataFrame, cur: pd.DataFrame, clim=None):
    """Model-independent uncertainty pieces for one horizon, trained on all data: the quantile edges of every variable
    and the raw (uncalibrated) chance of a wet day."""
    X, Y = _xy(df, h, clim)
    lo, hi = _Quant().fit(X, Y).predict(x_last, cur)
    return lo.iloc[0], hi.iloc[0], float(_Rain().fit(X, Y["precip"] >= RAIN_MM).predict(x_last)[0])


def _backtest_fold(df: pd.DataFrame, cut: int, stop: int, h: int, use_clim: bool = True, models=None):
    """One fold at one horizon: train on df[:cut], forecast the origins cut-1 .. stop-2 (targets must exist).
    The seasonal normal is fitted on the training days only, so nothing after the cut-off leaks in.
    Returns (origins, values on those days, {model: forecast}, uncertainty) where `uncertainty` holds the quantile
    edges (`qlo`, `qhi`), the raw wet-day probability (`rain`) and the training base rate (`p0`)."""
    train = df.iloc[:cut]
    clim = Climatology.fit(train) if use_clim else False
    X = make_features(df, h, clim).iloc[cut - 1:min(stop - 1, len(df) - h)]
    if X.empty:
        return None
    cur = df.loc[X.index, VARS]
    models = tuple(models or MODEL_NAMES)          # passed in explicitly so worker processes use the caller's line-up
    hp = {kind: _fit_h(kind, train, h, n_jobs=1, clim=clim).predict(X, cur) for kind in models}
    hp[ENSEMBLE] = _clean_frame(sum(hp[k] for k in models) / len(models))
    Xtr, Ytr = _xy(train, h, clim)
    qlo, qhi = _Quant().fit(Xtr, Ytr).predict(X, cur)
    wet = Ytr["precip"] >= RAIN_MM
    unc = dict(qlo=qlo, qhi=qhi, rain=pd.Series(_Rain().fit(Xtr, wet).predict(X), index=X.index), p0=float(wet.mean()))
    return X.index, cur, hp, unc


# --------------------------------------------------------------------------- #
# Calibration reports (computed from the pooled out-of-sample back-test)
# --------------------------------------------------------------------------- #
@dataclass
class Calibration:
    """How the 80% ranges behave on days the models never saw. Every number is leave-one-fold-out: the range for a test
    period is sized from the errors of the *other* periods, so nothing is graded on its own answers. `coverage` is the
    share of unseen days that landed inside the range (target `target`); the `_old` tables are the previous
    fixed +-1.28 x RMSE ranges, for comparison. `score` is the interval score - width plus a penalty for every miss, so
    it rewards ranges that are narrow *and* right (lower is better). Rows: models, columns: variables."""
    target: float
    coverage: pd.DataFrame
    coverage_old: pd.DataFrame
    width: pd.DataFrame
    width_old: pd.DataFrame
    score: pd.DataFrame
    score_old: pd.DataFrame
    n: int                          # unseen days per forecast horizon behind the numbers


@dataclass
class RainReport:
    """How good the "chance of a wet day" is on unseen days (leave-one-fold-out calibration). Brier score: mean squared
    error of the probability, lower is better. `skill` is the Brier improvement over always saying the usual wet-day
    share (climatology). `reliability`: forecasts grouped by stated chance - did it rain that often?"""
    base_rate: float
    n: int
    brier: float
    brier_raw: float                # before calibration
    brier_clim: float
    brier_persist: float            # "it will be wet tomorrow if it is wet today"
    skill: float
    accuracy: float                 # share of days where "50% or more" matched what happened
    reliability: pd.DataFrame       # predicted / observed / n per bin
    by_horizon: pd.DataFrame        # brier / clim / persist per forecast day


def _acc(a: np.ndarray, y, lo, hi):
    miss = np.maximum(lo - y, 0.0) + np.maximum(y - hi, 0.0)
    a += [np.sum((y >= lo) & (y <= hi)), len(y), np.sum(hi - lo), np.sum(hi - lo + miss * 2.0 / _ALPHA)]


def _calibrate_bands(pool: dict, hs) -> tuple[dict, Calibration]:
    """Conformal calibration of the quantile ranges (rainfall: one-sided, see ONE_SIDED).

    For every model, variable and horizon the conformity score of a back-test day is how far the truth fell outside the
    draft range (negative when inside). The ceil((n+1) x 80%)-th smallest score is how far every edge must be pushed
    out (or in) for 80% of days to be covered. Returns that shift for the final forecast ({model: {var: array per
    horizon}}) and, from the same procedure run leave-one-fold-out, the honest coverage report."""
    hs = list(hs)
    z = NormalDist().inv_cdf(0.5 + BAND / 2)
    groups = sorted(set(np.concatenate([pool[h]["grp"] for h in hs]).tolist()))
    shift = {m: {v: np.zeros(len(hs)) for v in VARS} for m in ALL_MODELS}
    st = {kind: {m: {v: np.zeros(4) for v in VARS} for m in ALL_MODELS} for kind in ("new", "old")}
    for m in ALL_MODELS:
        for v in VARS:
            y = {h: pool[h]["y"][v].to_numpy() for h in hs}
            pt = {h: pool[h]["p"][m][v].to_numpy() for h in hs}
            for i, h in enumerate(hs):
                lo0, hi0 = _edges(v, pt[h], pool[h]["ql"][v].to_numpy(), pool[h]["qh"][v].to_numpy())
                score = y[h] - hi0 if v in ONE_SIDED else np.maximum(lo0 - y[h], y[h] - hi0)
                shift[m][v][i] = _conformal_q(score)
                for g in groups:
                    te = pool[h]["grp"] == g
                    if te.any() and not te.all():
                        q = _conformal_q(score[~te])
                        lo, hi = _limit_band(v, lo0[te] - (0 if v in ONE_SIDED else q), hi0[te] + q, pt[h][te])
                        _acc(st["new"][m][v], y[h][te], lo, hi)
            for g in groups:                       # the old range: +-z x RMSE (never shrinking with the horizon)
                rm = []
                for h in hs:
                    tr = pool[h]["grp"] != g
                    rm.append(np.sqrt(np.mean((pt[h][tr] - y[h][tr]) ** 2)) if tr.any() else np.nan)
                hw = z * np.maximum.accumulate(np.nan_to_num(rm))
                for i, h in enumerate(hs):
                    te = pool[h]["grp"] == g
                    if te.any() and not te.all():
                        lo, hi = _limit_band(v, pt[h][te] - hw[i], pt[h][te] + hw[i], pt[h][te])
                        _acc(st["old"][m][v], y[h][te], lo, hi)

    def table(kind, col):
        d = {"cover": lambda a: a[0] / a[1] if a[1] else np.nan, "width": lambda a: a[2] / a[1] if a[1] else np.nan,
             "score": lambda a: a[3] / a[1] if a[1] else np.nan}[col]
        return pd.DataFrame({v: {m: d(st[kind][m][v]) for m in ALL_MODELS} for v in VARS}).reindex(ALL_MODELS)

    n = int(np.mean([len(pool[h]["grp"]) for h in hs]))
    return shift, Calibration(BAND, table("new", "cover"), table("old", "cover"), table("new", "width"),
                              table("old", "width"), table("new", "score"), table("old", "score"), n)


def _rain_report(pool: dict, hs) -> tuple[dict, RainReport]:
    """Platt calibration of the wet-day probability, per forecast day, plus its leave-one-fold-out report.
    `pool[h]` holds the raw probability `p`, what happened `wet`, the fold base rate `p0`, whether it was wet on the
    forecast origin `now`, and the fold label `grp`. Returns ({horizon: calibrator}, report)."""
    hs = list(hs)
    cal = {h: _Platt(pool[h]["p"], pool[h]["wet"]) for h in hs}
    groups = sorted(set(np.concatenate([pool[h]["grp"] for h in hs]).tolist()))
    parts, by_h = [], {}
    for h in hs:
        R = pool[h]
        pc = R["p"].copy()
        for g in groups:
            te = R["grp"] == g
            if te.any() and not te.all():
                pc[te] = _Platt(R["p"][~te], R["wet"][~te])(R["p"][te])
        y = R["wet"].astype(float)
        parts.append((pc, R["p"], y, R["p0"], R["now"].astype(float)))
        by_h[h] = {"brier": np.mean((pc - y) ** 2), "clim": np.mean((R["p0"] - y) ** 2), "persist": np.mean((R["now"] - y) ** 2)}
    pc, raw, y, p0, now = (np.concatenate([x[i] for x in parts]) for i in range(5))
    brier, clim = float(np.mean((pc - y) ** 2)), float(np.mean((p0 - y) ** 2))
    bins = np.clip((pc * 10).astype(int), 0, 9)
    rel = pd.DataFrame({"predicted": pc, "observed": y, "bin": bins}).groupby("bin").agg(
        predicted=("predicted", "mean"), observed=("observed", "mean"), n=("observed", "size"))
    rep = RainReport(base_rate=float(np.mean(y)), n=len(y), brier=brier, brier_raw=float(np.mean((raw - y) ** 2)),
                     brier_clim=clim, brier_persist=float(np.mean((now - y) ** 2)),
                     skill=(1 - brier / clim) * 100 if clim > 0 else 0.0, accuracy=float(np.mean((pc >= 0.5) == (y > 0.5))),
                     reliability=rel.reset_index(drop=True), by_horizon=pd.DataFrame(by_h).T)
    return cal, rep


# --------------------------------------------------------------------------- #
# Analysis
# --------------------------------------------------------------------------- #
@dataclass
class Analysis:
    history: pd.DataFrame
    forecasts: dict                 # model -> DataFrame[VARS + _lo/_hi columns (calibrated 80% range) + rain_prob]
    scores: pd.DataFrame            # per model: MAE/skill for mean temperature
    mae: dict                       # model -> DataFrame (horizon x var), incl. "Persistence"
    holdout: pd.DataFrame           # 1-day-ahead holdout predictions (actual vs models)
    importances: pd.Series          # Random Forest importance grouped by driver
    best: str
    insights: list = field(default_factory=list)
    n_days: int = 0
    n_origins: int = 0
    holdout_start: pd.Timestamp | None = None
    filled_days: int = 0            # gaps (<= MAX_GAP_DAYS) interpolated
    skipped_old: int = 0            # older readings ignored because of a big hole
    beats_persistence: bool = True  # False -> forecasts are low-confidence
    climatology: bool = True        # seasonal-normal / anomaly features were used
    n_folds: int = 1                # walk-forward folds in the back-test
    fold_mae: pd.DataFrame | None = None       # fold x model: mean-temperature MAE (avg over horizons), incl. Persistence
    fold_ranges: list = field(default_factory=list)   # (first, last) forecast day of each fold's 1-day-ahead test
    explanation: object | None = None      # Explanation: why tomorrow's forecast is what it is
    calibration: Calibration | None = None   # how the 80% ranges held up on unseen days (new vs. the old fixed ranges)
    rain: RainReport | None = None           # how good the chance-of-rain is on unseen days
    track_live: bool = True         # False when the history is demo data (nothing is logged)
    track: object | None = None    # tracking.TrackRecord: how earlier forecasts fared (attached by the app)


def _group_name(col: str) -> str:
    g = col.split("|")[0]
    return "Season" if g == "season" else LABELS.get(g, g)


@dataclass
class Explanation:
    """Why tomorrow's forecast is what it is, for one explainable model (`model`). For every variable:
    today's value, the model's typical outcome (`base`), the push from each group of inputs (`parts`, in the
    variable's own units; they are changes from today except rainfall, which is the amount itself) and the
    resulting forecast. base + parts.sum() is the prediction (change from today for most variables)."""
    model: str
    today: dict
    base: dict
    parts: dict                      # var -> pd.Series (group label -> contribution), sorted by |size|
    forecast: dict
    direct: tuple


def _explain(df: pd.DataFrame, expl, columns) -> Explanation:
    contrib, base = expl
    today = df.iloc[-1]
    parts, fc, b = {}, {}, {}
    for j, v in enumerate(VARS):
        s = pd.Series(contrib[j], index=columns).groupby(_group_name).sum()
        parts[v] = s.reindex(s.abs().sort_values(ascending=False).index)
        b[v] = float(base[j])
        fc[v] = float(b[v] + s.sum() + (0.0 if v in DIRECT_VARS else today[v]))
    return Explanation(EXPLAINER, {v: float(today[v]) for v in VARS}, b, parts, fc, tuple(DIRECT_VARS))


def analyze(raw: pd.DataFrame, horizon: int = HORIZON, progress=None, climatology: bool | None = None) -> Analysis:
    """Train, back-test and forecast.

    Strategy: one model per forecast day ("direct" multi-horizon), so errors don't compound the
    way they do when a one-day model is fed its own output. The first 78% of history trains the
    back-test models; every day in the last 22% is an out-of-sample forecast origin. Final models
    are then re-trained on everything. `progress(fraction, message)` is optional; `climatology=False` leaves the
    seasonal-normal features out (used to measure what they add)."""
    def tick(f, msg):
        if progress:
            progress(f, msg)

    df = prepare(raw)
    n_raw_used = int((pd.to_datetime(raw["date"]) >= df.index[0]).sum())
    filled = int(len(df) - n_raw_used)
    skipped_before = int((pd.to_datetime(raw["date"]) < df.index[0]).sum())
    climatology = USE_CLIMATOLOGY if climatology is None else climatology
    n = len(df)
    edges = fold_edges(n)
    K = len(edges) - 1
    hs = range(1, horizon + 1)
    names = ["Persistence", *ALL_MODELS]
    mae = {k: pd.DataFrame(index=hs, columns=VARS, dtype=float) for k in names}

    # ---- walk-forward back-test: every (horizon, fold) is independent, so run them side by side ---- #
    todo = [(h, k) for h in hs for k in range(K)]
    results = {}
    jobs = (delayed(_backtest_fold)(df, edges[k], edges[k + 1], h, climatology, tuple(MODEL_NAMES)) for h, k in todo)
    try:                                   # several processes at once (loky); falls back to serial if that isn't possible
        gen = Parallel(n_jobs=-1, backend="loky", return_as="generator")(jobs)
        for i, ((h, k), r) in enumerate(zip(todo, gen), 1):
            results[(h, k)] = r
            tick(0.02 + 0.6 * i / len(todo), f"Back-testing fold {k + 1}/{K}, +{h}d ({i}/{len(todo)})…")
    except Exception:  # noqa: BLE001 - e.g. a locked-down environment without multiprocessing
        results.clear()
        for i, (h, k) in enumerate(todo, 1):
            results[(h, k)] = _backtest_fold(df, edges[k], edges[k + 1], h, climatology, tuple(MODEL_NAMES))
            tick(0.02 + 0.6 * i / len(todo), f"Back-testing fold {k + 1}/{K}, +{h}d ({i}/{len(todo)})…")

    fold_abs = {nm: np.full((K, horizon), np.nan) for nm in names}      # temp_mean MAE per fold and horizon
    preds_h1 = {nm: [] for nm in names}
    hold_parts, fold_ranges = [], []
    pool, rpool = {}, {}                  # out-of-sample pieces per horizon, for calibrating the ranges and the rain chance
    for h in hs:
        errs = {nm: [] for nm in names}
        acc = {"grp": [], "y": [], "ql": [], "qh": [], "p": {nm: [] for nm in ALL_MODELS},
               "rain": [], "wet": [], "p0": [], "now": []}
        for k in range(K):
            r = results[(h, k)]
            if r is None:
                continue
            idx, cur, hp, unc = r
            actual = df[VARS].shift(-h).loc[idx]
            acc["grp"].append(np.full(len(idx), k))
            acc["y"].append(actual)
            acc["ql"].append(unc["qlo"])
            acc["qh"].append(unc["qhi"])
            for nm in ALL_MODELS:
                acc["p"][nm].append(hp[nm])
            acc["rain"].append(unc["rain"].to_numpy())
            acc["wet"].append((actual["precip"] >= RAIN_MM).to_numpy())
            acc["p0"].append(np.full(len(idx), unc["p0"]))
            acc["now"].append((cur["precip"] >= RAIN_MM).to_numpy())
            for nm, err in {"Persistence": cur - actual, **{kd: pr - actual for kd, pr in hp.items()}}.items():
                errs[nm].append(err)
                fold_abs[nm][k, h - 1] = err["temp_mean"].abs().mean()
            if h == 1:
                hold_parts.append(idx + pd.Timedelta(days=1))
                fold_ranges.append((idx[0] + pd.Timedelta(days=1), idx[-1] + pd.Timedelta(days=1)))
                preds_h1["Persistence"].append(cur["temp_mean"].to_numpy())
                for kd, pr in hp.items():
                    preds_h1[kd].append(pr["temp_mean"].to_numpy())
        for nm in names:
            E = pd.concat(errs[nm])
            mae[nm].loc[h] = E.abs().mean()
        grp = np.concatenate(acc["grp"])
        if K == 1:                         # a single split: calibrate on one half of it and check on the other
            grp = (np.arange(len(grp)) >= len(grp) // 2).astype(int)
        pool[h] = {"grp": grp, "y": pd.concat(acc["y"]), "ql": pd.concat(acc["ql"]), "qh": pd.concat(acc["qh"]),
                   "p": {nm: pd.concat(v) for nm, v in acc["p"].items()}}
        rpool[h] = {"grp": grp, "p": np.concatenate(acc["rain"]), "wet": np.concatenate(acc["wet"]),
                    "p0": np.concatenate(acc["p0"]), "now": np.concatenate(acc["now"])}

    hold_idx = hold_parts[0].append(hold_parts[1:]) if len(hold_parts) > 1 else hold_parts[0]
    n_origins = len(hold_idx)
    preds_h1 = {nm: np.concatenate(v) for nm, v in preds_h1.items()}
    holdout = pd.DataFrame({"actual": df["temp_mean"].reindex(hold_idx).to_numpy(), **preds_h1}, index=hold_idx)
    fold_mae = pd.DataFrame({nm: np.nanmean(fold_abs[nm], axis=1) for nm in names}, index=range(1, K + 1))

    # ---- scores table (mean temperature) --------------------------------------------------- #
    h_cols = sorted({1, min(3, horizon), horizon})
    persist = mae["Persistence"]["temp_mean"]
    rows = {}
    for name in ["Persistence", *ALL_MODELS]:
        s = mae[name]["temp_mean"]
        row = {f"MAE {h}d": s.loc[h] for h in h_cols}
        row["Avg MAE"] = s.mean()
        row["Skill vs persistence"] = (1 - s.mean() / persist.mean()) * 100 if name != "Persistence" else 0.0
        a, p = holdout["actual"], holdout[name]
        row["R² (1-day)"] = 1 - ((a - p) ** 2).sum() / ((a - a.mean()) ** 2).sum()
        rows[name] = row
    scores = pd.DataFrame(rows).T
    best = scores.loc[ALL_MODELS, "Avg MAE"].idxmin()

    # ---- calibrate the ranges and the rain chance on the pooled out-of-sample days ---------- #
    shift, calibration = _calibrate_bands(pool, hs)
    rain_cal, rain_report = _rain_report(rpool, hs)
    tick(0.65, "Calibrating ranges and rain chances…")

    # ---- final models on all data + calibrated forecasts ----------------------------------- #
    clim_all = Climatology.fit(df) if climatology else False
    last_x = {h: make_features(df, h, clim_all).iloc[[-1]] for h in hs}
    last_cur = df.iloc[[-1]][VARS]
    f_idx = pd.date_range(df.index[-1] + pd.Timedelta(days=1), periods=horizon)
    fits = [(kind, h) for kind in MODEL_NAMES for h in hs]
    try:
        out = list(Parallel(n_jobs=-1, backend="loky")(delayed(_final_fit)(kind, df, h, last_x[h], last_cur, clim_all, kind == EXPLAINER and h == 1) for kind, h in fits))
    except Exception:  # noqa: BLE001
        out = [_final_fit(kind, df, h, last_x[h], last_cur, clim_all, kind == EXPLAINER and h == 1) for kind, h in fits]
    try:
        extra = list(Parallel(n_jobs=-1, backend="loky")(delayed(_final_extra)(df, h, last_x[h], last_cur, clim_all) for h in hs))
    except Exception:  # noqa: BLE001
        extra = [_final_extra(df, h, last_x[h], last_cur, clim_all) for h in hs]
    q_lo = {v: np.array([e[0][v] for e in extra]) for v in VARS}
    q_hi = {v: np.array([e[1][v] for e in extra]) for v in VARS}
    rain_p = np.array([float(rain_cal[h](np.array([e[2]]))[0]) for h, e in zip(hs, extra)])
    tick(0.95, "Final models trained")
    points, rf_imps, expl = {}, [], None
    for kind in MODEL_NAMES:
        pairs = [(pred, imp, ex) for (k_, _h), (pred, imp, ex) in zip(fits, out) if k_ == kind]
        pf = pd.DataFrame([p for p, _, _ in pairs])[VARS]
        pf.index = f_idx
        points[kind] = pf
        if kind == "Random Forest":
            rf_imps = [i for _, i, _ in pairs]
        if kind == EXPLAINER:
            expl = pairs[0][2]
    points[ENSEMBLE] = _clean_frame(sum(points[k] for k in MODEL_NAMES) / len(MODEL_NAMES))

    forecasts = {}
    for kind, fc in points.items():
        fc = fc.copy()
        for v in VARS:
            pt = fc[v].to_numpy()
            lo0, hi0 = _edges(v, pt, q_lo[v], q_hi[v])                  # quantile draft, then the conformal shift
            lo, hi = _limit_band(v, lo0 - (0 if v in ONE_SIDED else shift[kind][v]), hi0 + shift[kind][v], pt)
            fc[f"{v}_lo"], fc[f"{v}_hi"] = lo, hi
        fc["rain_prob"] = rain_p                                        # chance of a wet day (>= RAIN_MM), same for every model
        forecasts[kind] = fc

    imp = pd.Series(np.mean(rf_imps, axis=0), index=make_features(df, 1, clim_all).columns)
    groups = imp.groupby(lambda c: c.split("|")[0]).sum().sort_values(ascending=False)
    groups.index = [("Season" if g == "season" else LABELS.get(g, g)) for g in groups.index]

    explanation = _explain(df, expl, last_x[1].columns) if expl is not None else None
    tick(0.97, "Summarising…")
    res = Analysis(history=df, forecasts=forecasts, scores=scores, mae=mae, holdout=holdout,
                   importances=groups, best=best, n_days=n, n_origins=n_origins,
                   holdout_start=hold_idx[0], filled_days=max(filled, 0), skipped_old=skipped_before,
                   n_folds=K, fold_mae=fold_mae, fold_ranges=fold_ranges, climatology=climatology, explanation=explanation,
                   calibration=calibration, rain=rain_report)
    fold_skill = ((1 - fold_mae[best] / fold_mae["Persistence"]) * 100).dropna().tolist()
    res.beats_persistence = beats_baseline(float(scores.loc[best, "Skill vs persistence"]), fold_skill)
    res.insights = build_insights(df, forecasts[best])
    tick(1.0, "Done")
    return res


def build_insights(hist: pd.DataFrame, fc: pd.DataFrame) -> list[tuple[str, str]]:
    """Plain-language 'what is changing' bullets: (headline, detail)."""
    out = []
    last = hist.iloc[-1]
    d1 = fc["temp_mean"].iloc[0] - last["temp_mean"]
    out.append((f"{'Warmer' if d1 > 0.3 else 'Cooler' if d1 < -0.3 else 'Steady'} tomorrow",
                f"{fc['temp_mean'].iloc[0]:.1f}°C expected vs {last['temp_mean']:.1f}°C last observed ({d1:+.1f}°C)."))
    prev7, next7 = hist["temp_mean"].iloc[-7:].mean(), fc["temp_mean"].mean()
    out.append((f"Week ahead {next7 - prev7:+.1f}°C",
                f"Forecast average {next7:.1f}°C against {prev7:.1f}°C over the last 7 days."))
    rain_n, rain_p = fc["precip"].sum(), hist["precip"].iloc[-7:].sum()
    if "rain_prob" in fc:
        pr = fc["rain_prob"]
        top = pr.idxmax()
        likely = [f"{d:%a}" for d in pr.index[pr >= 0.5]]
        out.append((f"{rain_n:.0f} mm rain expected",
                    f"About {pr.sum():.1f} wet days (>= {RAIN_MM:g} mm). " +
                    (f"More likely than not on {', '.join(likely)}. " if likely else "No day is more likely wet than dry. ") +
                    f"Highest chance {pr.loc[top] * 100:.0f}% on {top:%a %d %b}; the last 7 days saw {rain_p:.0f} mm."))
    else:
        wet_days = int((fc["precip"] >= RAIN_MM).sum())
        out.append((f"{rain_n:.0f} mm rain expected",
                    f"{wet_days} day{'s' if wet_days != 1 else ''} with {RAIN_MM:g} mm or more; the last 7 days saw {rain_p:.0f} mm."))
    dp = fc["pressure"].iloc[min(2, len(fc) - 1)] - last["pressure"]
    out.append((f"Pressure {'falling' if dp < -1.5 else 'rising' if dp > 1.5 else 'steady'}",
                f"{dp:+.1f} hPa over 3 days" + (" - often a sign of unsettled weather." if dp < -1.5 else ".")))
    hot, cold = fc["temp_max"].idxmax(), fc["temp_min"].idxmin()
    out.append(("Extremes",
                f"Warmest {hot:%a %d %b} ({fc.loc[hot, 'temp_max']:.1f}°C), coolest night {cold:%a %d %b} ({fc.loc[cold, 'temp_min']:.1f}°C)."))
    return out

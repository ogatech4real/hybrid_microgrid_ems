from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple, Dict
import numpy as np
import pandas as pd

# Optional deps
try:
    from statsmodels.tsa.arima.model import ARIMA
except Exception:  # pragma: no cover
    ARIMA = None

try:
    from sklearn.ensemble import GradientBoostingRegressor
except Exception:  # pragma: no cover
    GradientBoostingRegressor = None


def _time_features(index: pd.DatetimeIndex) -> pd.DataFrame:
    # Minimal, robust calendar features
    return pd.DataFrame({
        "hour": index.hour,
        "dow": index.dayofweek,
        "month": index.month,
    }, index=index)


def _make_supervised(series: pd.Series, lags: int) -> pd.DataFrame:
    df = pd.DataFrame({"y": series})
    for k in range(1, lags + 1):
        df[f"lag_{k}"] = series.shift(k)
    df = df.dropna()
    return df


@dataclass
class ForecastConfig:
    method: str  # 'persistence' | 'arima' | 'gbm' | 'qgbm'
    window: int = 7 * 48  # default ~7 days @ 30-min
    lags: int = 48        # default 1 day of lags @ 30-min
    arima_order: Tuple[int,int,int] = (2, 0, 2)
    gbm_params: Optional[Dict] = None
    quantiles: Tuple[float, ...] = (0.1, 0.5, 0.9)


class BaseForecaster:
    def forecast(self, hist: pd.Series, horizon: int) -> np.ndarray:
        raise NotImplementedError


class PersistenceForecaster(BaseForecaster):
    def forecast(self, hist: pd.Series, horizon: int) -> np.ndarray:
        if len(hist) == 0:
            return np.zeros(horizon, dtype=float)
        last = float(hist.iloc[-1])
        return np.full(horizon, last, dtype=float)


class ARIMAForecaster(BaseForecaster):
    def __init__(self, order: Tuple[int,int,int] = (2,0,2)):
        if ARIMA is None:
            raise ImportError("statsmodels is required for ARIMA forecasting. Install 'statsmodels'.")
        self.order = order

    def forecast(self, hist: pd.Series, horizon: int) -> np.ndarray:
        if len(hist) < max(10, sum(self.order)+1):
            # fallback to persistence when too little data
            return PersistenceForecaster().forecast(hist, horizon)
        # statsmodels can be slow; keep it stable and deterministic
        model = ARIMA(hist.astype(float).to_numpy(), order=self.order)
        fit = model.fit()
        fc = fit.forecast(steps=horizon)
        return np.clip(np.asarray(fc, dtype=float), 0.0, None)


class GBMForecaster(BaseForecaster):
    def __init__(self, lags: int = 48, params: Optional[Dict] = None):
        if GradientBoostingRegressor is None:
            raise ImportError("scikit-learn is required for GBM forecasting. Install 'scikit-learn'.")
        self.lags = lags
        self.params = params or dict(
            n_estimators=250,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            random_state=42,
        )

    def _fit(self, series: pd.Series) -> Tuple[GradientBoostingRegressor, pd.DataFrame]:
        sup = _make_supervised(series, self.lags)
        X = sup.drop(columns=["y"])
        y = sup["y"].values
        # Add time features aligned with X index
        tf = _time_features(X.index)
        X = pd.concat([X, tf], axis=1)
        mdl = GradientBoostingRegressor(**self.params)
        mdl.fit(X.values, y)
        return mdl, sup

    def forecast(self, hist: pd.Series, horizon: int) -> np.ndarray:
        if len(hist) <= self.lags + 5:
            return PersistenceForecaster().forecast(hist, horizon)

        mdl, sup = self._fit(hist)
        # iterative multi-step forecast
        y_hist = hist.astype(float).copy()
        out = []
        for h in range(horizon):
            idx = y_hist.index[-1] + (y_hist.index[-1] - y_hist.index[-2])
            # Build one row of lag features
            row = {f"lag_{k}": float(y_hist.iloc[-k]) for k in range(1, self.lags + 1)}
            Xrow = pd.DataFrame([row], index=[idx])
            Xrow = pd.concat([Xrow, _time_features(Xrow.index)], axis=1)
            yhat = float(mdl.predict(Xrow.values)[0])
            yhat = max(0.0, yhat)
            out.append(yhat)
            y_hist.loc[idx] = yhat
        return np.asarray(out, dtype=float)


class QuantileGBMForecaster(BaseForecaster):
    """Quantile GBM forecaster producing point forecast and quantiles.
    For scenario generation in the manuscript, we primarily use point forecasts plus explicit error models;
    quantiles are provided as an additional option for uncertainty envelopes.
    """
    def __init__(self, lags: int = 48, quantiles: Tuple[float, ...] = (0.1, 0.5, 0.9), base_params: Optional[Dict]=None):
        if GradientBoostingRegressor is None:
            raise ImportError("scikit-learn is required for quantile GBM forecasting. Install 'scikit-learn'.")
        self.lags = lags
        self.quantiles = quantiles
        self.base_params = base_params or dict(
            n_estimators=300,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            random_state=42,
        )

    def _fit_models(self, series: pd.Series) -> Dict[float, GradientBoostingRegressor]:
        sup = _make_supervised(series, self.lags)
        X = sup.drop(columns=["y"])
        y = sup["y"].values
        tf = _time_features(X.index)
        X = pd.concat([X, tf], axis=1)
        models = {}
        for q in self.quantiles:
            params = dict(self.base_params)
            params.update(dict(loss="quantile", alpha=q))
            mdl = GradientBoostingRegressor(**params)
            mdl.fit(X.values, y)
            models[q] = mdl
        return models

    def forecast_quantiles(self, hist: pd.Series, horizon: int) -> Dict[float, np.ndarray]:
        if len(hist) <= self.lags + 5:
            base = PersistenceForecaster().forecast(hist, horizon)
            return {q: base.copy() for q in self.quantiles}

        models = self._fit_models(hist)
        y_hist = hist.astype(float).copy()
        # iterative forecast for each quantile separately
        outs = {q: [] for q in self.quantiles}
        for h in range(horizon):
            idx = y_hist.index[-1] + (y_hist.index[-1] - y_hist.index[-2])
            row = {f"lag_{k}": float(y_hist.iloc[-k]) for k in range(1, self.lags + 1)}
            Xrow = pd.DataFrame([row], index=[idx])
            Xrow = pd.concat([Xrow, _time_features(Xrow.index)], axis=1)
            for q, mdl in models.items():
                yhat = float(mdl.predict(Xrow.values)[0])
                yhat = max(0.0, yhat)
                outs[q].append(yhat)
            # for iterative lags, append median (or 0.5 quantile) as the evolving series
            qmed = 0.5 if 0.5 in outs else sorted(self.quantiles)[len(self.quantiles)//2]
            y_hist.loc[idx] = outs[qmed][-1]
        return {q: np.asarray(v, dtype=float) for q, v in outs.items()}

    def forecast(self, hist: pd.Series, horizon: int) -> np.ndarray:
        qs = self.forecast_quantiles(hist, horizon)
        if 0.5 in qs:
            return qs[0.5]
        return qs[sorted(qs.keys())[len(qs)//2]]


def make_forecaster(cfg: ForecastConfig) -> BaseForecaster:
    m = cfg.method.lower()
    if m == "persistence":
        return PersistenceForecaster()
    if m == "arima":
        return ARIMAForecaster(order=cfg.arima_order)
    if m == "gbm":
        return GBMForecaster(lags=cfg.lags, params=cfg.gbm_params)
    if m == "qgbm":
        return QuantileGBMForecaster(lags=cfg.lags, quantiles=cfg.quantiles, base_params=cfg.gbm_params)
    raise ValueError(f"Unknown forecasting method: {cfg.method}")

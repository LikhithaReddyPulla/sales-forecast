"""
Forecast Service
────────────────────────────────────────────────────────────────
Algorithms:
  • XGBoost    — gradient-boosted trees with calendar + lag features
  • Prophet    — Meta's additive decomposition model
  • ARIMA      — AutoRegressive Integrated Moving Average
  • SARIMA     — Seasonal ARIMA
  • Ensemble   — Weighted average of XGBoost + Prophet + ARIMA
────────────────────────────────────────────────────────────────
"""
import time
import json
import warnings
warnings.filterwarnings("ignore")

from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import pandas as pd
import joblib
import structlog

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit

import xgboost as xgb
from app.services.data_service import engineer_features, _safe

log = structlog.get_logger()


# ── Metrics ──────────────────────────────────────────────────────────────

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict:
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    mae  = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    # MAPE (avoid division by zero)
    mask = y_true != 0
    mape = float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100) if mask.any() else 0.0
    # SMAPE
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2
    smape = float(np.mean(np.where(denom == 0, 0, np.abs(y_true - y_pred) / denom)) * 100)
    r2 = float(1 - np.sum((y_true - y_pred)**2) / (np.sum((y_true - np.mean(y_true))**2) + 1e-9))
    return {"MAE":round(mae,4),"RMSE":round(rmse,4),"MAPE":round(mape,2),
            "SMAPE":round(smape,2),"R2":round(r2,4)}


# ── XGBoost ──────────────────────────────────────────────────────────────

def forecast_xgboost(
    df: pd.DataFrame,
    horizon: int = 30,
    params: Optional[Dict] = None,
) -> Dict:
    t0   = time.time()
    df   = engineer_features(df)
    FEAT = [c for c in df.columns if c not in ("ds","y")]

    cutoff     = int(len(df) * 0.8)
    train, test= df.iloc[:cutoff], df.iloc[cutoff:]

    X_tr, y_tr = train[FEAT], train["y"]
    X_te, y_te = test[FEAT],  test["y"]

    default_params = dict(
        n_estimators=500, learning_rate=0.05, max_depth=6,
        subsample=0.8, colsample_bytree=0.8, min_child_weight=3,
        reg_alpha=0.1, reg_lambda=1.0, random_state=42,
        tree_method="hist", eval_metric="rmse",
    )
    if params:
        default_params.update(params)

    model = xgb.XGBRegressor(**default_params)
    model.fit(
        X_tr, y_tr,
        eval_set=[(X_te, y_te)],
        verbose=False,
    )

    # Backtest metrics
    y_pred_test = np.maximum(0, model.predict(X_te))
    metrics     = compute_metrics(y_te.values, y_pred_test)

    # Multi-step recursive forecast
    last_df     = df.copy()
    future_preds= []
    last_date   = df["ds"].max()
    freq        = pd.infer_freq(df["ds"]) or "D"

    for step in range(horizon):
        next_date = last_date + pd.tseries.frequencies.to_offset(freq)
        new_row   = {"ds": next_date, "y": 0.0}
        last_df   = pd.concat([last_df, pd.DataFrame([new_row])], ignore_index=True)
        last_df   = engineer_features(last_df)
        X_new     = last_df.iloc[[-1]][FEAT]
        pred      = float(max(0, model.predict(X_new)[0]))
        last_df.at[last_df.index[-1], "y"] = pred
        future_preds.append({"ds": str(next_date.date()), "yhat": round(pred, 4)})
        last_date = next_date

    # Feature importance
    fi = dict(zip(FEAT, model.feature_importances_))
    fi_sorted = sorted(fi.items(), key=lambda x: x[1], reverse=True)[:20]

    return {
        "algorithm":   "xgboost",
        "metrics":     metrics,
        "forecast":    future_preds,
        "backtest": [{"ds": str(d.date()), "y_true": round(float(a),4), "y_pred": round(float(b),4)}
                      for d, a, b in zip(test["ds"], y_te.values, y_pred_test)],
        "feature_importance": [{"feature":k,"importance":round(float(v),6)} for k,v in fi_sorted],
        "training_time_s": round(time.time()-t0, 2),
    }


# ── Prophet ──────────────────────────────────────────────────────────────

def forecast_prophet(
    df: pd.DataFrame,
    horizon: int = 30,
    params: Optional[Dict] = None,
    freq: str = "D",
) -> Dict:
    try:
        from prophet import Prophet
    except ImportError:
        raise ImportError("prophet not installed. Run: pip install prophet")

    t0  = time.time()
    pdf = df[["ds","y"]].copy()
    pdf["ds"] = pd.to_datetime(pdf["ds"])

    cutoff   = int(len(pdf) * 0.8)
    train    = pdf.iloc[:cutoff]
    test     = pdf.iloc[cutoff:]

    default_params = dict(
        changepoint_prior_scale  = 0.05,
        seasonality_prior_scale  = 10.0,
        holidays_prior_scale     = 10.0,
        seasonality_mode         = "multiplicative",
        yearly_seasonality       = True,
        weekly_seasonality       = True,
        daily_seasonality        = False,
        interval_width           = 0.95,
    )
    if params:
        default_params.update(params)

    model = Prophet(**default_params)
    model.fit(train)

    # Backtest
    test_future = model.make_future_dataframe(periods=len(test), freq=freq, include_history=False)
    test_forecast = model.predict(test_future)
    y_pred_test = np.maximum(0, test_forecast["yhat"].values)
    metrics = compute_metrics(test["y"].values, y_pred_test)

    # Future forecast
    future = model.make_future_dataframe(periods=len(test)+horizon, freq=freq, include_history=False)
    forecast = model.predict(future)
    future_rows = forecast.tail(horizon)

    return {
        "algorithm": "prophet",
        "metrics":   metrics,
        "forecast":  [
            {
                "ds":   str(r["ds"].date()),
                "yhat": round(max(0, float(r["yhat"])), 4),
                "yhat_lower": round(max(0, float(r["yhat_lower"])), 4),
                "yhat_upper": round(max(0, float(r["yhat_upper"])), 4),
            }
            for _, r in future_rows.iterrows()
        ],
        "backtest": [
            {"ds": str(d.date()), "y_true": round(float(a),4), "y_pred": round(float(b),4)}
            for d, a, b in zip(test["ds"], test["y"].values, y_pred_test)
        ],
        "components": {
            "trend":  forecast["trend"].tolist()[-horizon:],
            "weekly": forecast.get("weekly", pd.Series([0]*len(forecast))).tolist()[-horizon:],
            "yearly": forecast.get("yearly", pd.Series([0]*len(forecast))).tolist()[-horizon:],
        },
        "training_time_s": round(time.time()-t0, 2),
    }


# ── ARIMA / SARIMA ────────────────────────────────────────────────────────

def forecast_arima(
    df: pd.DataFrame,
    horizon: int = 30,
    seasonal: bool = False,
    params: Optional[Dict] = None,
) -> Dict:
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    import warnings

    t0     = time.time()
    series = df.set_index("ds")["y"]
    series.index = pd.to_datetime(series.index)
    series = series.asfreq(pd.infer_freq(series.index) or "D", fill_value=0)

    cutoff = int(len(series) * 0.8)
    train  = series.iloc[:cutoff]
    test   = series.iloc[cutoff:]

    if seasonal:
        order         = tuple(params.get("order", [1,1,1]))         if params else (1,1,1)
        seasonal_order= tuple(params.get("seasonal_order",[1,1,1,7])) if params else (1,1,1,7)
        algo_name = "sarima"
    else:
        order         = tuple(params.get("order",[1,1,1])) if params else (1,1,1)
        seasonal_order= (0,0,0,0)
        algo_name = "arima"

    model = SARIMAX(
        train, order=order,
        seasonal_order=seasonal_order,
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fitted = model.fit(disp=False, maxiter=200)
    forecast_obj = fitted.get_forecast(steps=len(test)+horizon)
    all_preds    = np.maximum(0, forecast_obj.predicted_mean.values)
    conf_int     = forecast_obj.conf_int()

    test_preds   = all_preds[:len(test)]
    future_preds = all_preds[len(test):]
    metrics      = compute_metrics(test.values, test_preds)

    last_date  = df["ds"].max()
    freq_str   = pd.infer_freq(df["ds"]) or "D"
    future_dates = pd.date_range(start=last_date + pd.tseries.frequencies.to_offset(freq_str),
                                  periods=horizon, freq=freq_str)

    return {
        "algorithm": algo_name,
        "metrics":   metrics,
        "forecast":  [{"ds": str(d.date()), "yhat": round(float(v),4),
                       "yhat_lower": round(max(0,float(conf_int.iloc[len(test)+i,0])),4),
                       "yhat_upper": round(max(0,float(conf_int.iloc[len(test)+i,1])),4)}
                      for i,(d,v) in enumerate(zip(future_dates, future_preds))],
        "backtest":  [{"ds": str(d.date()), "y_true": round(float(a),4), "y_pred": round(float(b),4)}
                      for d,a,b in zip(test.index, test.values, test_preds)],
        "training_time_s": round(time.time()-t0, 2),
        "aic": round(float(fitted.aic), 4),
        "bic": round(float(fitted.bic), 4),
    }


# ── Ensemble ──────────────────────────────────────────────────────────────

def forecast_ensemble(
    df: pd.DataFrame,
    horizon: int = 30,
    freq: str = "D",
    weights: Optional[Dict[str,float]] = None,
) -> Dict:
    """Weighted average of XGBoost + Prophet + ARIMA."""
    t0 = time.time()
    results = {}

    try:
        results["xgboost"] = forecast_xgboost(df, horizon)
    except Exception as e:
        log.warning("xgboost_failed", error=str(e))

    try:
        results["prophet"] = forecast_prophet(df, horizon, freq=freq)
    except Exception as e:
        log.warning("prophet_failed", error=str(e))

    try:
        results["arima"] = forecast_arima(df, horizon)
    except Exception as e:
        log.warning("arima_failed", error=str(e))

    if not results:
        raise ValueError("All sub-models failed in ensemble")

    active = list(results.keys())
    if not weights:
        # Weight by inverse MAPE
        w = {}
        for k in active:
            mape = results[k]["metrics"].get("MAPE", 100) + 1e-9
            w[k] = 1.0 / mape
        total = sum(w.values())
        weights = {k: v/total for k,v in w.items()}

    # Ensemble forecast
    dates   = [r["ds"] for r in results[active[0]]["forecast"]]
    ensemble_yhat = []
    for i, ds in enumerate(dates):
        val = 0.0
        for k in active:
            fc = results[k]["forecast"]
            if i < len(fc):
                val += weights.get(k, 1/len(active)) * fc[i]["yhat"]
        ensemble_yhat.append(round(max(0,val), 4))

    # Ensemble backtest
    bt_dates = [r["ds"] for r in results[active[0]]["backtest"]]
    ens_bt   = []
    for i, ds in enumerate(bt_dates):
        y_true = results[active[0]]["backtest"][i]["y_true"]
        y_pred = 0.0
        for k in active:
            bt = results[k]["backtest"]
            if i < len(bt):
                y_pred += weights.get(k, 1/len(active)) * bt[i]["y_pred"]
        ens_bt.append({"ds":ds,"y_true":y_true,"y_pred":round(max(0,y_pred),4)})

    ens_metrics = compute_metrics(
        [r["y_true"] for r in ens_bt],
        [r["y_pred"] for r in ens_bt]
    )

    # Collect per-model best metrics for display
    model_breakdown = {k: results[k]["metrics"] for k in active}

    return {
        "algorithm":        "ensemble",
        "metrics":          ens_metrics,
        "forecast":         [{"ds":ds,"yhat":v} for ds,v in zip(dates, ensemble_yhat)],
        "backtest":         ens_bt,
        "weights":          weights,
        "model_breakdown":  model_breakdown,
        "sub_models":       {k: results[k]["forecast"] for k in active},
        "training_time_s":  round(time.time()-t0, 2),
    }


# ── Master dispatcher ────────────────────────────────────────────────────

def run_forecast(
    df: pd.DataFrame,
    algorithm: str,
    horizon: int = 30,
    freq: str = "D",
    hyperparams: Optional[Dict] = None,
) -> Dict:
    algo = algorithm.lower()
    if algo == "xgboost":
        return forecast_xgboost(df, horizon, hyperparams)
    elif algo == "prophet":
        return forecast_prophet(df, horizon, hyperparams, freq)
    elif algo == "arima":
        return forecast_arima(df, horizon, seasonal=False, params=hyperparams)
    elif algo == "sarima":
        return forecast_arima(df, horizon, seasonal=True, params=hyperparams)
    elif algo == "ensemble":
        return forecast_ensemble(df, horizon, freq)
    else:
        raise ValueError(f"Unknown algorithm: {algo}")

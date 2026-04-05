"""
Data Service — ingestion, cleaning, feature engineering for sales forecasting
"""
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pandas as pd
import structlog

log = structlog.get_logger()

# ── Known column name aliases ─────────────────────────────────────────────
DATE_ALIASES    = {"date","Date","DATE","order_date","sale_date","trans_date","week","month","ds"}
STORE_ALIASES   = {"store","Store","STORE","store_id","StoreID","store_nbr","branch","location"}
PRODUCT_ALIASES = {"product","Product","item","Item","sku","SKU","family","category","dept","department","product_id"}
SALES_ALIASES   = {"sales","Sales","SALES","revenue","Revenue","amount","Amount","quantity","qty","units","transactions","target","y"}


def load_file(filepath: str) -> pd.DataFrame:
    p = Path(filepath)
    ext = p.suffix.lower()
    for enc in ("utf-8","latin-1","cp1252"):
        try:
            if ext == ".csv":
                df = pd.read_csv(p, encoding=enc, low_memory=False)
                log.info("csv_loaded", rows=len(df), cols=len(df.columns))
                return df
        except UnicodeDecodeError:
            continue
    if ext in (".xlsx",".xls"):
        return pd.read_excel(p)
    raise ValueError(f"Unsupported file type: {ext}")


def auto_detect_columns(df: pd.DataFrame) -> Dict[str,str]:
    """Return {role: actual_col_name} for date/store/product/sales."""
    cols = set(df.columns)
    mapping: Dict[str,str] = {}

    for col in df.columns:
        if col in DATE_ALIASES    and "date"    not in mapping: mapping["date"]    = col
        if col in STORE_ALIASES   and "store"   not in mapping: mapping["store"]   = col
        if col in PRODUCT_ALIASES and "product" not in mapping: mapping["product"] = col
        if col in SALES_ALIASES   and "sales"   not in mapping: mapping["sales"]   = col

    # Fallback: try to detect by dtype
    if "date" not in mapping:
        for col in df.columns:
            try:
                pd.to_datetime(df[col].head(20))
                mapping["date"] = col
                break
            except Exception:
                pass

    if "sales" not in mapping:
        num_cols = df.select_dtypes(include="number").columns
        if len(num_cols):
            mapping["sales"] = num_cols[-1]

    return mapping


def compute_dataset_stats(df: pd.DataFrame, col_map: Dict[str,str]) -> Dict:
    stats: Dict[str,Any] = {
        "total_rows":   len(df),
        "total_columns":len(df.columns),
        "columns":      df.columns.tolist(),
        "missing_total":int(df.isnull().sum().sum()),
    }

    date_col    = col_map.get("date")
    store_col   = col_map.get("store")
    product_col = col_map.get("product")
    sales_col   = col_map.get("sales")

    if date_col and date_col in df.columns:
        dates = pd.to_datetime(df[date_col], errors="coerce")
        stats["date_range"] = {
            "start": str(dates.min().date()) if not dates.isna().all() else None,
            "end":   str(dates.max().date()) if not dates.isna().all() else None,
            "days":  int((dates.max()-dates.min()).days) if not dates.isna().all() else 0,
        }

    if store_col and store_col in df.columns:
        stats["stores"]        = sorted(df[store_col].dropna().astype(str).unique().tolist())
        stats["total_stores"]  = len(stats["stores"])

    if product_col and product_col in df.columns:
        stats["products"]       = sorted(df[product_col].dropna().astype(str).unique().tolist())[:50]
        stats["total_products"] = df[product_col].nunique()

    if sales_col and sales_col in df.columns:
        s = pd.to_numeric(df[sales_col], errors="coerce").dropna()
        stats["sales_stats"] = {
            "total":  round(float(s.sum()), 2),
            "mean":   round(float(s.mean()), 2),
            "median": round(float(s.median()), 2),
            "std":    round(float(s.std()), 2),
            "min":    round(float(s.min()), 2),
            "max":    round(float(s.max()), 2),
        }

    return _safe(stats)


def prepare_timeseries(
    df: pd.DataFrame,
    col_map: Dict[str,str],
    store_id: Optional[str] = None,
    product_id: Optional[str] = None,
    freq: str = "D",
) -> pd.DataFrame:
    """
    Return a clean time-series DataFrame with columns: [ds, y, store, product]
    ds = datetime, y = sales
    """
    df = df.copy()
    date_col    = col_map.get("date")
    store_col   = col_map.get("store")
    product_col = col_map.get("product")
    sales_col   = col_map.get("sales")

    if not date_col or not sales_col:
        raise ValueError("date and sales columns are required")

    df[date_col]  = pd.to_datetime(df[date_col], errors="coerce")
    df[sales_col] = pd.to_numeric(df[sales_col], errors="coerce").fillna(0)
    df = df.dropna(subset=[date_col])

    if store_col and store_col in df.columns and store_id:
        df = df[df[store_col].astype(str) == str(store_id)]

    if product_col and product_col in df.columns and product_id:
        df = df[df[product_col].astype(str) == str(product_id)]

    group_cols = [date_col]
    df = df.groupby(group_cols)[sales_col].sum().reset_index()
    df.columns = ["ds", "y"]
    df = df.sort_values("ds")

    # Resample to desired frequency, fill gaps with 0
    df = df.set_index("ds").resample(freq)["y"].sum().fillna(0).reset_index()
    df.columns = ["ds", "y"]
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add calendar + lag + rolling features for XGBoost."""
    df = df.copy()
    df["ds"] = pd.to_datetime(df["ds"])
    df = df.sort_values("ds").reset_index(drop=True)

    # Calendar
    df["dayofweek"]   = df["ds"].dt.dayofweek
    df["dayofmonth"]  = df["ds"].dt.day
    df["dayofyear"]   = df["ds"].dt.dayofyear
    df["weekofyear"]  = df["ds"].dt.isocalendar().week.astype(int)
    df["month"]       = df["ds"].dt.month
    df["quarter"]     = df["ds"].dt.quarter
    df["year"]        = df["ds"].dt.year
    df["is_weekend"]  = df["dayofweek"].isin([5,6]).astype(int)
    df["is_monthend"] = df["ds"].dt.is_month_end.astype(int)
    df["is_monthstart"]= df["ds"].dt.is_month_start.astype(int)

    # Lag features
    for lag in [1,2,3,7,14,21,28]:
        df[f"lag_{lag}"] = df["y"].shift(lag)

    # Rolling statistics
    for win in [7,14,21,28]:
        df[f"rolling_mean_{win}"] = df["y"].shift(1).rolling(win, min_periods=1).mean()
        df[f"rolling_std_{win}"]  = df["y"].shift(1).rolling(win, min_periods=1).std().fillna(0)
        df[f"rolling_max_{win}"]  = df["y"].shift(1).rolling(win, min_periods=1).max()
        df[f"rolling_min_{win}"]  = df["y"].shift(1).rolling(win, min_periods=1).min()

    # Exponential weighted
    df["ewm_7"]  = df["y"].shift(1).ewm(span=7,  adjust=False).mean()
    df["ewm_28"] = df["y"].shift(1).ewm(span=28, adjust=False).mean()

    df = df.fillna(0)
    return df


def _safe(obj):
    if isinstance(obj, dict):  return {k: _safe(v) for k, v in obj.items()}
    if isinstance(obj, list):  return [_safe(v) for v in obj]
    if isinstance(obj, np.integer): return int(obj)
    if isinstance(obj, np.floating):return float(obj) if not np.isnan(obj) else None
    if isinstance(obj, np.ndarray): return obj.tolist()
    return obj

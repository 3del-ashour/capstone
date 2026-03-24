"""
Rolling-origin evaluation for Global LightGBM vs Prophet.

Goal:
- Simulate business reality: repeatedly train on history up to time t,
  forecast the next H weeks, score, then roll forward.

This script is a "sanity + comparability" tool:
- Ensures shapes are correct
- Prints summary metrics + win-rate
"""

from __future__ import annotations

import inspect
import logging
import os
from dataclasses import dataclass
from typing import Iterable, Optional

import numpy as np
import pandas as pd

# ---------------------------------------
# Logging control (set BEFORE Prophet import)
# ---------------------------------------
os.environ.setdefault("CMDSTANPY_LOG_LEVEL", "WARNING")
logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
logging.getLogger("prophet").setLevel(logging.WARNING)

from capstone_ai.models.lgbm_global_model import GlobalLightGBMModel  # noqa: E402
from capstone_ai.models.prophet_model import ProphetModel  # noqa: E402
from capstone_ai.pipelines.selection import select_series  # noqa: E402


# ---------------------------------------
# Helpers
# ---------------------------------------
@dataclass
class RollResult:
    branch_id: str
    item_code: str
    cut_ds: pd.Timestamp
    horizon: int
    wape_prophet: float
    wape_global_lgbm: float
    mae_prophet: float
    mae_global_lgbm: float


def wape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = float(np.sum(np.abs(y_true)))
    if denom <= 1e-12:
        return float(np.sum(np.abs(y_true - y_pred)))
    return float(np.sum(np.abs(y_true - y_pred)) / denom)


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def normalize_selection_output(result):
    """
    Accept both:
      - DataFrame (selected rows only)
      - tuple(selected_df, stats_df, ...)
    Return: (selected_df, stats_df with MultiIndex [branch_id, item_code])
    """
    if isinstance(result, pd.DataFrame):
        selected = result
        stats = (
            selected.groupby(["branch_id", "item_code"])
            .agg(weeks=("ds", "count"), total_y=("y", "sum"))
            .sort_values("total_y", ascending=False)
        )
        return selected, stats

    if isinstance(result, tuple) and len(result) >= 2:
        selected, stats = result[0], result[1]
        if not isinstance(selected, pd.DataFrame) or not isinstance(stats, pd.DataFrame):
            raise TypeError("select_series() tuple must contain DataFrames in first two positions.")
        if not isinstance(stats.index, pd.MultiIndex):
            if {"branch_id", "item_code"}.issubset(stats.columns):
                stats = stats.set_index(["branch_id", "item_code"])
        return selected, stats

    raise TypeError(
        f"select_series() must return a DataFrame or a tuple(selected, stats, ...). Got: {type(result)}"
    )


def extract_forecast_df(obj) -> pd.DataFrame:
    """
    Accept either:
      - DataFrame with ds,yhat
      - wrapper object holding a DataFrame under common names

    Returns df with at least ['ds','yhat'].
    """
    if isinstance(obj, pd.DataFrame):
        if {"ds", "yhat"}.issubset(obj.columns):
            return obj[["ds", "yhat"]].copy()
        raise KeyError(f"Got DataFrame but missing ds/yhat. Columns={list(obj.columns)}")

    candidates = ["predictions", "forecast_df", "yhat_df", "pred_df", "df", "forecast"]
    for attr in candidates:
        df = getattr(obj, attr, None)
        if isinstance(df, pd.DataFrame) and {"ds", "yhat"}.issubset(df.columns):
            return df[["ds", "yhat"]].copy()

    raise AttributeError(f"Could not extract forecast df from object. Tried attrs={candidates}.")


def _infer_weekly_freq(ds: pd.Series) -> str:
    """
    Your weekly_demand dates look like Sundays (W-SUN).
    If not, fallback to 7D.
    """
    # try to detect weekday of last date
    last = pd.to_datetime(ds.max())
    # Sunday = 6 in pandas weekday (Mon=0..Sun=6)
    if last.weekday() == 6:
        return "W-SUN"
    return "7D"


def prophet_forecast(train_df: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """
    Robust adapter: calls ProphetModel regardless of its predict() signature.
    Returns DataFrame with ds,yhat for the next `horizon` weeks.
    """
    train_xy = train_df[["ds", "y"]].copy()
    train_xy["ds"] = pd.to_datetime(train_xy["ds"])

    model = ProphetModel()

    # Fit if supported
    if hasattr(model, "fit"):
        model.fit(train_xy)

    # Build future dates (weekly)
    freq = _infer_weekly_freq(train_xy["ds"])
    last_ds = train_xy["ds"].max()
    if freq == "W-SUN":
        future_ds = pd.date_range(last_ds + pd.Timedelta(days=7), periods=horizon, freq="W-SUN")
    else:
        future_ds = pd.date_range(last_ds + pd.Timedelta(days=7), periods=horizon, freq="7D")

    future_df = pd.DataFrame({"ds": future_ds})

    # Inspect signature to choose correct call pattern
    sig = None
    try:
        sig = inspect.signature(model.predict)  # type: ignore[attr-defined]
        param_names = list(sig.parameters.keys())
    except Exception:
        param_names = []

    # 1) predict takes future dataframe
    if any(p in param_names for p in ["future_df", "future", "df", "data"]):
        for key in ["future_df", "future", "df", "data"]:
            if key in param_names:
                out = model.predict(**{key: future_df})
                return extract_forecast_df(out)

    # 2) predict takes series_df + horizon
    # (some wrappers do predict(series_df=..., horizon=...))
    if "series_df" in param_names:
        # try common horizon parameter names
        for hkey in ["horizon", "steps", "periods", "n_periods", "n_steps", "n_weeks"]:
            if hkey in param_names:
                out = model.predict(series_df=train_xy, **{hkey: horizon})
                return extract_forecast_df(out)
        # fallback: series_df + positional horizon
        try:
            out = model.predict(train_xy, horizon)
            return extract_forecast_df(out)
        except Exception:
            out = model.predict(series_df=train_xy)
            return extract_forecast_df(out)

    # 3) predict takes numeric horizon (positional or named)
    for hkey in ["horizon", "steps", "periods", "n_periods", "n_steps", "weeks"]:
        if hkey in param_names:
            out = model.predict(**{hkey: horizon})
            return extract_forecast_df(out)

    # 4) positional horizon
    try:
        out = model.predict(horizon)
        return extract_forecast_df(out)
    except TypeError:
        pass

    # 5) last resort: maybe predict() returns full in-sample+future; then slice last horizon
    out = model.predict()
    df_out = extract_forecast_df(out).sort_values("ds")
    return df_out.tail(horizon).reset_index(drop=True)


def extract_global_pred_df(global_result) -> pd.DataFrame:
    """
    GlobalLightGBMModel.predict_next_horizon(...) returns a GlobalForecastResult-like object.
    Accept several attribute names for the forecast df. Must include 'yhat'.
    """
    if isinstance(global_result, pd.DataFrame):
        if "yhat" in global_result.columns:
            return global_result.copy()
        raise KeyError("Global result is DataFrame but missing 'yhat'.")

    candidates = ["predictions", "forecast_df", "yhat_df", "pred_df", "df"]
    for attr in candidates:
        obj = getattr(global_result, attr, None)
        if isinstance(obj, pd.DataFrame) and "yhat" in obj.columns:
            return obj.copy()
    raise AttributeError(f"Could not find Global LGBM forecast df in result. Tried {candidates}")


def make_cut_dates(series: pd.DataFrame, min_train_weeks: int, horizon: int, n_cuts: int) -> list[pd.Timestamp]:
    """
    Train ends at cut_ds (inclusive)
    Test is next `horizon` observations after cut_ds
    """
    series = series.sort_values("ds").reset_index(drop=True)
    ds_vals = series["ds"].tolist()

    max_cut_idx = len(ds_vals) - horizon - 1
    min_cut_idx = min_train_weeks - 1
    if max_cut_idx <= min_cut_idx:
        return []

    cuts = []
    idx = max_cut_idx
    while idx >= min_cut_idx and len(cuts) < n_cuts:
        cuts.append(ds_vals[idx])
        idx -= horizon

    return sorted(pd.to_datetime(cuts))


def evaluate_one_series(
    series: pd.DataFrame,
    *,
    global_model: GlobalLightGBMModel,
    horizon: int,
    min_train_weeks: int,
    n_cuts: int,
) -> Iterable[RollResult]:
    series = series.sort_values("ds").reset_index(drop=True)
    cuts = make_cut_dates(series, min_train_weeks=min_train_weeks, horizon=horizon, n_cuts=n_cuts)
    if not cuts:
        return []

    out: list[RollResult] = []

    for cut_ds in cuts:
        train_df = series[series["ds"] <= cut_ds].copy()
        test_df = series[series["ds"] > cut_ds].head(horizon).copy()

        if len(train_df) < min_train_weeks or len(test_df) < horizon:
            continue

        # Prophet forecast
        prophet_pred = prophet_forecast(train_df, horizon=horizon)

        # Global forecast
        global_result = global_model.predict_next_horizon(history_df=train_df, horizon_weeks=horizon)
        global_pred = extract_global_pred_df(global_result)[["ds", "yhat"]].copy()

        # Align on ds
        merged = (
            test_df[["ds", "y"]]
            .merge(prophet_pred, on="ds", how="left")
            .rename(columns={"yhat": "yhat_prophet"})
            .merge(global_pred, on="ds", how="left")
            .rename(columns={"yhat": "yhat_global_lgbm"})
        )

        if merged[["yhat_prophet", "yhat_global_lgbm"]].isna().any().any():
            continue  # skip if any model didn't produce a prediction

        y_true = merged["y"].to_numpy(float)
        yhat_p = merged["yhat_prophet"].to_numpy(float)
        yhat_g = merged["yhat_global_lgbm"].to_numpy(float)

        out.append(
            RollResult(
                branch_id=str(series["branch_id"].iloc[0]),
                item_code=str(series["item_code"].iloc[0]),
                cut_ds=pd.to_datetime(cut_ds),
                horizon=horizon,
                wape_prophet=wape(y_true, yhat_p),
                wape_global_lgbm=wape(y_true, yhat_g),
                mae_prophet=mae(y_true, yhat_p),
                mae_global_lgbm=mae(y_true, yhat_g),
            )
        )

    return out


# ---------------------------------------
# Main
# ---------------------------------------
if __name__ == "__main__":
    INPUT = "data/processed/weekly_demand.csv"

    HORIZON = 8
    MIN_WEEKS = 20
    TOP_K = 20
    N_CUTS_PER_SERIES = 3  # keeps runtime reasonable

    df = pd.read_csv(INPUT, parse_dates=["ds"])

    result = select_series(df, min_weeks=MIN_WEEKS, top_k=TOP_K)
    selected, stats = normalize_selection_output(result)

    selected["branch_id"] = selected["branch_id"].astype(str)
    selected["item_code"] = selected["item_code"].astype(str)

    print("\n=== Selected Top-20 Series (by total demand) ===")
    print(stats.head(20))

    # Fit global model once on all selected points
    global_lgbm_model = GlobalLightGBMModel()
    global_lgbm_model.fit(selected)

    roll_rows: list[RollResult] = []

    for (branch_id, item_code), _ in stats.head(TOP_K).iterrows():
        series = (
            selected[
                (selected["branch_id"] == str(branch_id))
                & (selected["item_code"] == str(item_code))
            ][["ds", "branch_id", "item_code", "y"]]
            .sort_values("ds")
            .reset_index(drop=True)
        )

        roll_rows.extend(
            evaluate_one_series(
                series,
                global_model=global_lgbm_model,
                horizon=HORIZON,
                min_train_weeks=MIN_WEEKS,
                n_cuts=N_CUTS_PER_SERIES,
            )
        )

    if not roll_rows:
        raise SystemExit("No rolling results produced. Check MIN_WEEKS/HORIZON and your data coverage.")

    res = pd.DataFrame([r.__dict__ for r in roll_rows])

    print("\n=== Rolling results (sample) ===")
    print(res.head(10))

    print("\n=== Rolling averages ===")
    print("Prophet    WAPE avg:", res["wape_prophet"].mean())
    print("GlobalLGBM  WAPE avg:", res["wape_global_lgbm"].mean())
    print("Prophet    MAE avg :", res["mae_prophet"].mean())
    print("GlobalLGBM  MAE avg :", res["mae_global_lgbm"].mean())

    wins = int((res["wape_global_lgbm"] < res["wape_prophet"]).sum())
    total = int(len(res))
    print("\nWAPE win-rate (GlobalLGBM):", f"{wins}/{total}", f"= {wins/total:.1%}")
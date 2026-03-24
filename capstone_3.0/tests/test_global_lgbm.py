from __future__ import annotations

import os
import logging

# ============================================================
# HARD SILENCE: cmdstanpy + prophet (must happen BEFORE imports)
# ============================================================
os.environ["CMDSTANPY_LOG_LEVEL"] = "WARNING"
os.environ["CMDSTANPY_SHOW_PROGRESS"] = "false"


def _silence_logger_tree(prefix: str) -> None:
    """
    Disable a logger and all its children (e.g., 'cmdstanpy', 'cmdstanpy.*').
    Also remove handlers that may have been attached by libraries.
    """
    parent = logging.getLogger(prefix)
    parent.handlers.clear()
    parent.addHandler(logging.NullHandler())
    parent.setLevel(logging.CRITICAL)
    parent.propagate = False
    parent.disabled = True

    # Silence already-created children
    for name in list(logging.root.manager.loggerDict.keys()):
        if name == prefix or name.startswith(prefix + "."):
            lg = logging.getLogger(name)
            lg.handlers.clear()
            lg.addHandler(logging.NullHandler())
            lg.setLevel(logging.CRITICAL)
            lg.propagate = False
            lg.disabled = True


# Keep console clean (warnings+ only)
logging.basicConfig(level=logging.WARNING)

_silence_logger_tree("cmdstanpy")
_silence_logger_tree("prophet")

# ============================================================
# Imports (after silencing)
# ============================================================
import pandas as pd

from capstone_ai.models.lgbm_global_model import GlobalLightGBMModel
from capstone_ai.models.prophet_model import ProphetModel
from capstone_ai.pipelines.backtest_pipeline import run_backtest
from capstone_ai.pipelines.selection import select_series


def _normalize_selection_output(result):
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


def _extract_pred_df(global_result):
    """
    GlobalLightGBMModel.predict_next_horizon(...) returns a GlobalForecastResult-like object.
    Different implementations may store the forecast df under different attribute names.

    We accept:
      - result.predictions  (preferred)
      - result.forecast_df
      - result.yhat_df
      - result.pred_df
      - result.df  (legacy)

    Returns a DataFrame that MUST include 'yhat'.
    """
    candidates = ["predictions", "forecast_df", "yhat_df", "pred_df", "df"]
    for attr in candidates:
        obj = getattr(global_result, attr, None)
        if isinstance(obj, pd.DataFrame):
            if "yhat" not in obj.columns:
                raise KeyError(
                    f"Forecast df found at '{attr}' but missing 'yhat'. Columns: {list(obj.columns)}"
                )
            return obj

    raise AttributeError(
        "Could not find a forecast DataFrame inside GlobalForecastResult. "
        f"Tried attrs={candidates}. Available attrs: {dir(global_result)}"
    )


def main() -> None:
    # --------------------------------------------------
    # Load weekly demand
    # --------------------------------------------------
    df = pd.read_csv("data/processed/weekly_demand.csv", parse_dates=["ds"])

    # --------------------------------------------------
    # Select top-k series
    # --------------------------------------------------
    result = select_series(df, min_weeks=20, top_k=20)
    selected, stats = _normalize_selection_output(result)

    # Safety: ensure types match model expectations (categorical stability)
    selected["branch_id"] = selected["branch_id"].astype(str)
    selected["item_code"] = selected["item_code"].astype(str)

    print("\n=== Selected Top-20 Series (by total demand) ===")
    print(stats.head(20))

    # --------------------------------------------------
    # Fit GLOBAL LightGBM on ALL selected points
    # --------------------------------------------------
    global_lgbm = GlobalLightGBMModel()
    global_lgbm.fit(selected)

    HORIZON = 8
    rows = []

    # --------------------------------------------------
    # Compare Prophet (local) vs Global LightGBM
    # --------------------------------------------------
    for (branch_id, item_code), row in stats.head(20).iterrows():
        series = (
            selected[
                (selected["branch_id"] == str(branch_id))
                & (selected["item_code"] == str(item_code))
            ][["ds", "branch_id", "item_code", "y"]]
            .sort_values("ds")
            .reset_index(drop=True)
        )

        # Need enough points for train + horizon
        if len(series) < (HORIZON + 10):
            continue

        # Prophet (local) uses only ds,y
        prophet = ProphetModel()
        prophet_result = run_backtest(
            model=prophet,
            series_df=series[["ds", "y"]],
            horizon_weeks=HORIZON,
        )

        # Global LGBM prediction (train = all but last HORIZON)
        split_point = len(series) - HORIZON
        train_df = series.iloc[:split_point]
        test_df = series.iloc[split_point:]

        preds = global_lgbm.predict_next_horizon(
            history_df=train_df,
            horizon_weeks=HORIZON,
        )

        pred_df = _extract_pred_df(preds)

        y_true = test_df["y"].to_numpy()
        y_pred = pred_df["yhat"].to_numpy()

        # Metrics
        wape = abs(y_true - y_pred).sum() / max(1.0, y_true.sum())
        mae = abs(y_true - y_pred).mean()

        rows.append(
            {
                "branch_id": str(branch_id),
                "item_code": str(item_code),
                "weeks": int(row["weeks"]),
                "total_y": float(row["total_y"]),
                "prophet_wape": float(prophet_result.metrics.wape),
                "global_lgbm_wape": float(wape),
                "prophet_mae": float(prophet_result.metrics.mae),
                "global_lgbm_mae": float(mae),
                "winner": "Global_LGBM" if wape < prophet_result.metrics.wape else "Prophet",
            }
        )

    results = pd.DataFrame(rows).sort_values("total_y", ascending=False)

    print("\n=== Per-series results (Global LGBM vs Prophet) ===")
    print(
        results[
            [
                "branch_id",
                "item_code",
                "weeks",
                "total_y",
                "prophet_wape",
                "global_lgbm_wape",
                "winner",
            ]
        ]
    )

    print("\n=== Averages (Top-20) ===")
    print("Prophet WAPE avg     :", results["prophet_wape"].mean())
    print("Global LGBM WAPE avg :", results["global_lgbm_wape"].mean())
    print("Prophet MAE avg      :", results["prophet_mae"].mean())
    print("Global LGBM MAE avg  :", results["global_lgbm_mae"].mean())

    print("\nWAPE wins count:")
    print(results["winner"].value_counts())


if __name__ == "__main__":
    main()
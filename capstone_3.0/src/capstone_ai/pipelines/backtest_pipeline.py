"""
Backtesting pipeline (time-series evaluation).

Responsibility:
- Provide a clean, model-agnostic backtesting routine for a single series
- Enforce chronological splitting (no leakage)
- Compute MAE / RMSE / WAPE using models.metrics

This module does NOT implement models.
It only defines contracts + evaluation orchestration.

Models (Prophet/LightGBM) will plug into the ForecastModel interface.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Optional

import numpy as np
import pandas as pd

from capstone_ai.models.metrics import MetricsResult, compute_metrics


# -----------------------------
# Model Contract
# -----------------------------
class ForecastModel(Protocol):
    """
    Minimal contract any forecasting model must implement.
    """

    def fit(self, train_df: pd.DataFrame) -> None:
        """
        Train on a dataframe with columns: ds, y
        """
        ...

    def predict(self, future_df: pd.DataFrame) -> pd.DataFrame:
        """
        Predict for a dataframe with column: ds
        Returns a dataframe containing: ds, yhat
        """
        ...


# -----------------------------
# Results / Output contracts
# -----------------------------
@dataclass(frozen=True)
class BacktestSplit:
    train_df: pd.DataFrame
    valid_df: pd.DataFrame


@dataclass(frozen=True)
class BacktestResult:
    metrics: MetricsResult
    predictions: pd.DataFrame  # ds, y_true, yhat
    n_train: int
    n_valid: int
    horizon_weeks: int


# -----------------------------
# Helpers
# -----------------------------
def chronological_split(
    series_df: pd.DataFrame,
    horizon_weeks: int,
) -> BacktestSplit:
    """
    Chronological split for time series backtesting.

    Parameters
    ----------
    series_df : pd.DataFrame
        Must include: ds, y
        Must be sorted by ds (we will enforce sorting anyway)
    horizon_weeks : int
        Validation horizon length in weeks

    Returns
    -------
    BacktestSplit
        train_df, valid_df
    """
    if horizon_weeks <= 0:
        raise ValueError("horizon_weeks must be > 0")

    required = {"ds", "y"}
    missing = required - set(series_df.columns)
    if missing:
        raise ValueError(f"series_df missing required columns: {missing}")

    df = series_df.copy()
    df = df.sort_values("ds").reset_index(drop=True)

    if len(df) <= horizon_weeks:
        raise ValueError(
            f"Not enough data points ({len(df)}) for horizon {horizon_weeks}. "
            "Need more history."
        )

    split_idx = len(df) - horizon_weeks
    train_df = df.iloc[:split_idx].copy()
    valid_df = df.iloc[split_idx:].copy()

    return BacktestSplit(train_df=train_df, valid_df=valid_df)


def run_backtest(
    model: ForecastModel,
    series_df: pd.DataFrame,
    horizon_weeks: int,
    clip_negative_preds: bool = True,
) -> BacktestResult:
    """
    Run a single backtest on one series.

    Parameters
    ----------
    model : ForecastModel
        Prophet or LightGBM wrapper implementing fit/predict
    series_df : pd.DataFrame
        Must include ds, y
    horizon_weeks : int
        Validation length
    clip_negative_preds : bool
        If True, negative yhat values are clipped to 0 (valid for demand)

    Returns
    -------
    BacktestResult
        metrics + prediction table
    """
    split = chronological_split(series_df, horizon_weeks=horizon_weeks)

    # Fit model on training period
    model.fit(split.train_df[["ds", "y"]])

    # Predict on validation ds
    pred_df = model.predict(split.valid_df[["ds"]])

    if "yhat" not in pred_df.columns:
        raise ValueError("Model predict() must return a dataframe with column: yhat")

    # Align predictions with validation truth
    merged = split.valid_df[["ds", "y"]].merge(pred_df[["ds", "yhat"]], on="ds", how="left")

    if merged["yhat"].isna().any():
        raise ValueError("Model predict() returned missing predictions for some ds values")

    if clip_negative_preds:
        merged["yhat"] = merged["yhat"].clip(lower=0)

    y_true = merged["y"].to_numpy(dtype=float)
    y_pred = merged["yhat"].to_numpy(dtype=float)

    metrics = compute_metrics(y_true=y_true, y_pred=y_pred)

    out = merged.rename(columns={"y": "y_true"})
    return BacktestResult(
        metrics=metrics,
        predictions=out,
        n_train=len(split.train_df),
        n_valid=len(split.valid_df),
        horizon_weeks=horizon_weeks,
    )
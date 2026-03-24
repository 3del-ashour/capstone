# src/capstone_ai/uncertainty/residual_intervals.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class IntervalConfig:
    """
    Residual-based prediction intervals.

    We compute horizon-specific absolute error quantiles from a calibration set,
    then apply them to future point forecasts.

    Example: q_low=0.1, q_high=0.9 -> 80% central interval.
    """
    q_low: float = 0.10
    q_high: float = 0.90
    min_width: float = 0.0  # enforce minimum half-width if desired (usually 0)


def _validate_quantiles(q_low: float, q_high: float) -> None:
    if not (0.0 < q_low < 0.5):
        raise ValueError(f"q_low must be in (0, 0.5). Got {q_low}")
    if not (0.5 < q_high < 1.0):
        raise ValueError(f"q_high must be in (0.5, 1). Got {q_high}")
    if q_low >= q_high:
        raise ValueError(f"q_low must be < q_high. Got {q_low} >= {q_high}")


def build_horizon_abs_error_table(
    residuals_df: pd.DataFrame,
    *,
    horizon_col: str = "horizon",
    y_true_col: str = "y_true",
    y_pred_col: str = "y_pred",
    config: IntervalConfig = IntervalConfig(),
) -> pd.DataFrame:
    """
    Build horizon-specific abs error quantiles from rolling backtest residuals.

    residuals_df must contain:
      - horizon (int >= 1)
      - y_true
      - y_pred

    Returns DataFrame:
      horizon | ae_q_low | ae_q_high | n
    """
    _validate_quantiles(config.q_low, config.q_high)

    required = {horizon_col, y_true_col, y_pred_col}
    missing = required - set(residuals_df.columns)
    if missing:
        raise ValueError(f"residuals_df missing required columns: {sorted(missing)}")

    df = residuals_df[[horizon_col, y_true_col, y_pred_col]].copy()
    df[horizon_col] = df[horizon_col].astype(int)
    df["abs_error"] = (df[y_true_col].astype(float) - df[y_pred_col].astype(float)).abs()

    # Drop any invalid horizons
    df = df[df[horizon_col] >= 1].copy()
    if df.empty:
        raise ValueError("No valid residual rows found after filtering horizon >= 1.")

    def _agg(g: pd.Series) -> tuple[float, float]:
        ae_low = float(np.quantile(g.to_numpy(), config.q_low))
        ae_high = float(np.quantile(g.to_numpy(), config.q_high))
        return ae_low, ae_high

    rows: list[dict] = []
    for h, g in df.groupby(horizon_col, sort=True)["abs_error"]:
        ae_low, ae_high = _agg(g)
        # Optional: enforce minimum half-width
        ae_low = max(ae_low, config.min_width)
        ae_high = max(ae_high, config.min_width)
        rows.append(
            {
                "horizon": int(h),
                "ae_q_low": ae_low,
                "ae_q_high": ae_high,
                "n": int(g.shape[0]),
            }
        )

    out = pd.DataFrame(rows).sort_values("horizon").reset_index(drop=True)
    return out


def apply_horizon_abs_error_intervals(
    forecast_df: pd.DataFrame,
    ae_table: pd.DataFrame,
    *,
    horizon_col: str = "horizon",
    yhat_col: str = "yhat",
    low_col: str = "yhat_low",
    high_col: str = "yhat_high",
    clamp_nonneg: bool = True,
) -> pd.DataFrame:
    """
    Apply horizon-specific abs error quantiles to point forecasts.

    forecast_df must contain: horizon, yhat
    ae_table must contain: horizon, ae_q_low, ae_q_high

    Returns forecast_df with yhat_low/yhat_high.
    """
    required_f = {horizon_col, yhat_col}
    missing_f = required_f - set(forecast_df.columns)
    if missing_f:
        raise ValueError(f"forecast_df missing required columns: {sorted(missing_f)}")

    required_t = {"horizon", "ae_q_low", "ae_q_high"}
    missing_t = required_t - set(ae_table.columns)
    if missing_t:
        raise ValueError(f"ae_table missing required columns: {sorted(missing_t)}")

    f = forecast_df.copy()
    f[horizon_col] = f[horizon_col].astype(int)

    t = ae_table[["horizon", "ae_q_low", "ae_q_high"]].copy()
    t["horizon"] = t["horizon"].astype(int)

    merged = f.merge(t, how="left", left_on=horizon_col, right_on="horizon", suffixes=("", "_t"))

    # If a horizon is missing in calibration, fall back to overall median error
    if merged["ae_q_high"].isna().any():
        overall_abs_err = None
        # Try a conservative fallback
        overall_abs_err = float(np.nanmedian(t["ae_q_high"].to_numpy()))
        merged["ae_q_low"] = merged["ae_q_low"].fillna(overall_abs_err)
        merged["ae_q_high"] = merged["ae_q_high"].fillna(overall_abs_err)

    yhat = merged[yhat_col].astype(float)
    merged[low_col] = yhat - merged["ae_q_high"].astype(float)   # conservative (wider)
    merged[high_col] = yhat + merged["ae_q_high"].astype(float)

    if clamp_nonneg:
        merged[low_col] = merged[low_col].clip(lower=0.0)
        merged[high_col] = merged[high_col].clip(lower=0.0)

    merged = merged.drop(columns=["horizon_t", "ae_q_low", "ae_q_high"], errors="ignore")
    return merged
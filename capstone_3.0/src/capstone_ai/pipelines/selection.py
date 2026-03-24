"""
Series selection logic for forecasting and backtesting.

Responsibility:
- Select valid (branch_id, item_code) time series from weekly demand
- Enforce minimum history requirements
- Optionally prioritize high-volume items

This module prevents running models on garbage or insufficient data.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import pandas as pd


@dataclass(frozen=True)
class SeriesInfo:
    branch_id: str
    item_code: str
    n_weeks: int
    total_demand: float


def select_series(
    weekly_df: pd.DataFrame,
    min_weeks: int = 12,
    min_total_demand: float = 0.0,
    top_k: Optional[int] = None,
) -> pd.DataFrame:
    """
    Select valid time series for modeling.

    Parameters
    ----------
    weekly_df : pd.DataFrame
        Must contain columns: ds, branch_id, item_code, y
    min_weeks : int
        Minimum number of historical weeks required
    min_total_demand : float
        Minimum total demand over history (filters dead items)
    top_k : Optional[int]
        If provided, return only top-K series by total demand

    Returns
    -------
    pd.DataFrame
        Subset of weekly_df containing only selected series
    """
    required = {"ds", "branch_id", "item_code", "y"}
    missing = required - set(weekly_df.columns)
    if missing:
        raise ValueError(f"weekly_df missing required columns: {missing}")

    stats = (
        weekly_df.groupby(["branch_id", "item_code"])
        .agg(
            n_weeks=("ds", "count"),
            total_demand=("y", "sum"),
        )
        .reset_index()
    )

    # Apply filters
    stats = stats[stats["n_weeks"] >= min_weeks]
    stats = stats[stats["total_demand"] >= min_total_demand]

    if stats.empty:
        raise ValueError(
            "No series satisfy selection criteria. "
            "Consider lowering min_weeks or min_total_demand."
        )

    # Rank by demand
    stats = stats.sort_values("total_demand", ascending=False)

    if top_k is not None:
        stats = stats.head(top_k)

    selected = weekly_df.merge(
        stats[["branch_id", "item_code"]],
        on=["branch_id", "item_code"],
        how="inner",
    )

    return selected.reset_index(drop=True)
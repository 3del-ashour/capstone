"""
Weekly demand builder.

Responsibility:
- Convert cleaned transaction-level sales into weekly demand per (branch_id, item_code)
- Fill missing weeks with zero demand
- Produce canonical time-series table: ds, branch_id, item_code, y
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import pandas as pd


@dataclass(frozen=True)
class WeeklyDemandResult:
    weekly: pd.DataFrame
    unique_branches: int
    unique_items: int
    start_ds: str
    end_ds: str
    rows: int


def build_weekly_demand(
    cleaned_sales: pd.DataFrame,
    week_ending: str = "SUN",
    fill_missing_weeks: bool = True,
) -> WeeklyDemandResult:
    """
    Build weekly demand from cleaned sales transactions.

    Parameters
    ----------
    cleaned_sales : pd.DataFrame
        Output of load_and_clean_sales(). Must include: date, branch_id, item_code, qty
    week_ending : str
        Week ending day (default: SUN). Uses pandas period alias "W-<DAY>".
    fill_missing_weeks : bool
        If True, fills missing weeks between min/max per series with y=0.

    Returns
    -------
    WeeklyDemandResult
        Contains weekly dataframe plus metadata summary.
    """
    required = {"date", "branch_id", "item_code", "qty"}
    missing = required - set(cleaned_sales.columns)
    if missing:
        raise ValueError(f"cleaned_sales missing required columns: {missing}")

    df = cleaned_sales.copy()
        # --------------------------------------------------
    # Business rule: Branch 1 in SALES data represents WH1 sales counter
    # (warehouse movements come from stock_movement file, not sales)
    # Keep column name "branch_id" for downstream compatibility.
    # --------------------------------------------------
    df["branch_id"] = df["branch_id"].astype(str)
    df["item_code"] = df["item_code"].astype(str)

    # Split Branch 1 sales into a separate logical node
    df.loc[df["branch_id"] == "1", "branch_id"] = "WH1_SALES"

    # Aggregate to weekly totals
    period_rule = f"W-{week_ending}"
    df["week"] = df["date"].dt.to_period(period_rule).apply(lambda p: p.end_time.date())

    weekly = (
        df.groupby(["branch_id", "item_code", "week"], as_index=False)
        .agg(y=("qty", "sum"))
        .rename(columns={"week": "ds"})
    )

    if not fill_missing_weeks:
        weekly = weekly.sort_values(["branch_id", "item_code", "ds"]).reset_index(drop=True)
        return WeeklyDemandResult(
            weekly=weekly,
            unique_branches=weekly["branch_id"].nunique(),
            unique_items=weekly["item_code"].nunique(),
            start_ds=str(weekly["ds"].min()),
            end_ds=str(weekly["ds"].max()),
            rows=len(weekly),
        )

    # Fill missing weeks per (branch_id, item_code) series
    series_frames: list[pd.DataFrame] = []
    for (branch, item), g in weekly.groupby(["branch_id", "item_code"]):
        g = g.sort_values("ds")
        full_weeks = pd.date_range(
            start=pd.to_datetime(g["ds"].min()),
            end=pd.to_datetime(g["ds"].max()),
            freq=period_rule,
        ).date

        tmp = pd.DataFrame({"ds": full_weeks})
        tmp["branch_id"] = branch
        tmp["item_code"] = item
        tmp = tmp.merge(g, on=["ds", "branch_id", "item_code"], how="left")
        tmp["y"] = tmp["y"].fillna(0)
        series_frames.append(tmp)

    weekly_full = pd.concat(series_frames, ignore_index=True)
    weekly_full = weekly_full.sort_values(["branch_id", "item_code", "ds"]).reset_index(drop=True)

    return WeeklyDemandResult(
        weekly=weekly_full,
        unique_branches=weekly_full["branch_id"].nunique(),
        unique_items=weekly_full["item_code"].nunique(),
        start_ds=str(weekly_full["ds"].min()),
        end_ds=str(weekly_full["ds"].max()),
        rows=len(weekly_full),
    )
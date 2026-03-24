from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd


DemandDetailType = Literal["STABLE", "INTERMITTENT", "ERRATIC", "LUMPY", "NO_DEMAND"]
DemandType = Literal["STABLE", "INTERMITTENT", "VOLATILE", "NO_DEMAND"]


@dataclass(frozen=True)
class DemandClassificationResult:
    table: pd.DataFrame


def classify_weekly_demand(
    weekly_df: pd.DataFrame,
    *,
    y_col: str = "y",
    ds_col: str = "ds",
    branch_col: str = "branch_id",
    item_col: str = "item_code",
    adi_threshold: float = 1.32,
    cv2_threshold: float = 0.49,
) -> DemandClassificationResult:
    """
    Classify each (branch_id, item_code) series using ADI + CV^2 rules.

    Expected weekly_df columns:
      - ds (datetime-like)
      - branch_id
      - item_code
      - y (weekly demand)

    Outputs per series:
      - total_weeks, non_zero_weeks
      - adi, cv2
      - detail_type: STABLE / INTERMITTENT / ERRATIC / LUMPY / NO_DEMAND
      - demand_type: STABLE / INTERMITTENT / VOLATILE / NO_DEMAND
        (VOLATILE = ERRATIC or LUMPY)
    """
    required = {ds_col, branch_col, item_col, y_col}
    missing = required - set(weekly_df.columns)
    if missing:
        raise ValueError(f"weekly_df missing required columns: {sorted(missing)}")

    df = weekly_df.copy()
    df[ds_col] = pd.to_datetime(df[ds_col])
    df[branch_col] = df[branch_col].astype(str)
    df[item_col] = df[item_col].astype(str)
    df[y_col] = pd.to_numeric(df[y_col], errors="coerce").fillna(0.0).astype(float)

    g = df.groupby([branch_col, item_col], sort=False)

    total_weeks = g[ds_col].count().rename("total_weeks")

    # ✅ Pandas-safe: apply on Series, not full DataFrame groupby.apply
    non_zero_weeks = g[y_col].apply(lambda s: int((s > 0).sum())).rename("non_zero_weeks")

    # Mean/std only on non-zero demand weeks (common approach for intermittent demand)
    mean_nz = g[y_col].apply(
        lambda s: float(s[s > 0].mean()) if (s > 0).any() else 0.0
    ).rename("mean_nonzero")

    std_nz = g[y_col].apply(
        lambda s: float(s[s > 0].std(ddof=0)) if (s > 0).sum() > 1 else 0.0
    ).rename("std_nonzero")

    out = pd.concat([total_weeks, non_zero_weeks, mean_nz, std_nz], axis=1).reset_index()

    # ADI
    out["adi"] = out["total_weeks"] / out["non_zero_weeks"].replace(0, np.nan)

    # CV^2 computed on non-zero weeks
    out["cv2"] = (out["std_nonzero"] / out["mean_nonzero"].replace(0, np.nan)) ** 2

    # Handle NO_DEMAND
    out["detail_type"] = "NO_DEMAND"
    out.loc[out["non_zero_weeks"] > 0, "detail_type"] = "STABLE"  # default, overwritten below

    # Classification rules (Syntetos-Boylan style)
    has_demand = out["non_zero_weeks"] > 0
    adi_hi = out["adi"] > adi_threshold
    cv2_hi = out["cv2"] > cv2_threshold

    # STABLE: low ADI, low CV^2
    out.loc[has_demand & (~adi_hi) & (~cv2_hi), "detail_type"] = "STABLE"
    # INTERMITTENT: high ADI, low CV^2
    out.loc[has_demand & (adi_hi) & (~cv2_hi), "detail_type"] = "INTERMITTENT"
    # ERRATIC: low ADI, high CV^2
    out.loc[has_demand & (~adi_hi) & (cv2_hi), "detail_type"] = "ERRATIC"
    # LUMPY: high ADI, high CV^2
    out.loc[has_demand & (adi_hi) & (cv2_hi), "detail_type"] = "LUMPY"

    # Business-friendly grouping
    out["demand_type"] = out["detail_type"]
    out.loc[out["detail_type"].isin(["ERRATIC", "LUMPY"]), "demand_type"] = "VOLATILE"

    # Clean up NaNs for readability
    out["adi"] = out["adi"].replace([np.inf, -np.inf], np.nan)
    out["cv2"] = out["cv2"].replace([np.inf, -np.inf], np.nan)

    cols = [
        branch_col,
        item_col,
        "total_weeks",
        "non_zero_weeks",
        "adi",
        "cv2",
        "detail_type",
        "demand_type",
        "mean_nonzero",
        "std_nonzero",
    ]
    out = out[cols].sort_values(
        ["demand_type", "total_weeks"], ascending=[True, False]
    ).reset_index(drop=True)

    return DemandClassificationResult(table=out)
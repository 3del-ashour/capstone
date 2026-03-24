from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Literal

import numpy as np
import pandas as pd


DemandType = Literal["STABLE", "INTERMITTENT", "VOLATILE", "NO_DEMAND"]


@dataclass(frozen=True)
class ReplenishmentConfig:
    # Horizon weighting: closer horizons are more trusted for decisions
    # Must cover at least up to max horizon (we default to 8)
    horizon_weights: Dict[int, float]

    # Safety buffer: convert forecast uncertainty to extra stock
    # Practical approach: safety = z * wape_proxy * demand_over_cover_window
    # Default z ~ 1.28 is roughly 90% one-sided service level (business-friendly)
    z_value: float = 1.28

    # Proxy for forecast error when you don't have per-series residuals yet.
    # Use your rolling avg WAPE for GlobalLGBM (~0.74 from your output), but we can start lower to avoid overstock.
    # Business tip: start conservative (0.35-0.50) then calibrate using real outcomes.
    wape_proxy: float = 0.45

    # Clamp negative or extreme forecasts
    clamp_min: float = 0.0
    clamp_max_multiplier: float = 5.0  # cap forecast spikes vs baseline demand

    # Decision thresholds
    review_risk_threshold: float = 0.25  # if stockout risk is high, flag REVIEW even if qty small

    # Demand-type multipliers (business realism)
    # These increase buffer/order quantities for harder-to-forecast items
    demand_type_multipliers: Dict[str, float] = None  # set in default_replenishment_config


def _round_to_pack(qty: float, pack_size: int) -> int:
    if pack_size <= 1:
        return int(np.ceil(qty))
    return int(np.ceil(qty / pack_size) * pack_size)


def _safe_int(x, default=0) -> int:
    try:
        if pd.isna(x):
            return default
        return int(x)
    except Exception:
        return default


def _ensure_columns(df: pd.DataFrame, required: Iterable[str], name: str) -> None:
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f"{name} missing required columns: {sorted(missing)}")


def build_replenishment_recommendations(
    forecasts_df: pd.DataFrame,
    inventory_df: pd.DataFrame,
    config: ReplenishmentConfig,
    demand_types_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Input:
      forecasts_df columns: ds, branch_id, item_code, yhat, horizon (int)
      inventory_df columns: branch_id, item_code, on_hand, on_order, lead_time_weeks, review_weeks, pack_size, min_order_qty
      demand_types_df columns (optional): branch_id, item_code, demand_type (STABLE/INTERMITTENT/VOLATILE/NO_DEMAND)
                                         (detail_type optional)

    Output:
      recommendations per (branch_id, item_code)
    """
    _ensure_columns(forecasts_df, ["branch_id", "item_code", "yhat", "horizon"], "forecasts_df")
    _ensure_columns(
        inventory_df,
        ["branch_id", "item_code", "on_hand", "on_order", "lead_time_weeks", "review_weeks", "pack_size", "min_order_qty"],
        "inventory_df",
    )

    f = forecasts_df.copy()
    inv = inventory_df.copy()

    # Normalize IDs to string for safe joins (your pipeline uses strings)
    f["branch_id"] = f["branch_id"].astype(str)
    f["item_code"] = f["item_code"].astype(str)
    inv["branch_id"] = inv["branch_id"].astype(str)
    inv["item_code"] = inv["item_code"].astype(str)

    # Clean horizon
    f["horizon"] = f["horizon"].astype(int)
    f["yhat"] = pd.to_numeric(f["yhat"], errors="coerce").fillna(0.0)

    # Baseline per series (use mean of horizons as a sanity cap reference)
    base = (
        f.groupby(["branch_id", "item_code"], as_index=False)["yhat"]
        .mean()
        .rename(columns={"yhat": "baseline_weekly_demand"})
    )
    f = f.merge(base, on=["branch_id", "item_code"], how="left")
    f["baseline_weekly_demand"] = f["baseline_weekly_demand"].fillna(0.0)

    # Clamp extreme spikes to reduce “model noise => bad business orders”
    # cap = clamp_max_multiplier * baseline
    cap = config.clamp_max_multiplier * f["baseline_weekly_demand"].replace(0.0, np.nan)
    f["yhat_clamped"] = f["yhat"].clip(lower=config.clamp_min, upper=cap)
    f["yhat_clamped"] = f["yhat_clamped"].fillna(f["yhat"].clip(lower=config.clamp_min))

    # Apply horizon weights
    def weight_for(h: int) -> float:
        return float(config.horizon_weights.get(h, 0.0))

    f["weight"] = f["horizon"].map(weight_for).fillna(0.0)
    f["weighted_y"] = f["yhat_clamped"] * f["weight"]

    # Join inventory rules
    df = inv.merge(
        f,
        on=["branch_id", "item_code"],
        how="left",
        suffixes=("", "_f"),
    )

    # If a SKU has no forecasts (not in top-k), we still output a row with HOLD/REVIEW
    df["yhat_clamped"] = df["yhat_clamped"].fillna(0.0)
    df["weighted_y"] = df["weighted_y"].fillna(0.0)
    df["horizon"] = df["horizon"].fillna(0).astype(int)

    # -----------------------------
    # Optional: merge demand types
    # -----------------------------
    dt_map: dict[tuple[str, str], str] = {}
    if demand_types_df is not None and not demand_types_df.empty:
        _ensure_columns(demand_types_df, ["branch_id", "item_code", "demand_type"], "demand_types_df")
        dt = demand_types_df.copy()
        dt["branch_id"] = dt["branch_id"].astype(str)
        dt["item_code"] = dt["item_code"].astype(str)
        dt["demand_type"] = dt["demand_type"].astype(str)
        dt = dt.drop_duplicates(subset=["branch_id", "item_code"])
        dt_map = {(r["branch_id"], r["item_code"]): r["demand_type"] for _, r in dt.iterrows()}

    mult_map = config.demand_type_multipliers or {
        "STABLE": 1.00,
        "INTERMITTENT": 1.20,
        "VOLATILE": 1.40,
        "NO_DEMAND": 0.00,
    }

    rows = []

    for (b, item), g in df.groupby(["branch_id", "item_code"], sort=False):
        on_hand = float(pd.to_numeric(g["on_hand"].iloc[0], errors="coerce") or 0.0)
        on_order = float(pd.to_numeric(g["on_order"].iloc[0], errors="coerce") or 0.0)

        lead_time = _safe_int(g["lead_time_weeks"].iloc[0], default=4)
        review_weeks = _safe_int(g["review_weeks"].iloc[0], default=1)
        pack_size = _safe_int(g["pack_size"].iloc[0], default=1)
        min_order_qty = _safe_int(g["min_order_qty"].iloc[0], default=0)

        cover_window = max(1, lead_time + review_weeks)  # order should cover until next review + lead time

        # Demand over cover window:
        demand_weighted = g.loc[g["horizon"].between(1, cover_window), "weighted_y"].sum()
        demand_raw = g.loc[g["horizon"].between(1, cover_window), "yhat_clamped"].sum()

        # Demand type multiplier (business realism)
        demand_type: DemandType = dt_map.get((b, item), "STABLE")  # default if missing
        demand_factor = float(mult_map.get(demand_type, 1.00))

        # Safety stock from uncertainty proxy (scaled by demand type)
        safety = config.z_value * config.wape_proxy * demand_factor * max(0.0, demand_raw)

        # Target stock position (what we want available/on-order now)
        target_stock_position = demand_weighted + safety

        # Current stock position
        stock_position = on_hand + on_order

        # Net requirement
        net_needed = target_stock_position - stock_position

        # Recommended order qty
        if net_needed <= 0:
            rec_qty = 0
        else:
            rec_qty = _round_to_pack(net_needed, pack_size)
            if rec_qty < min_order_qty:
                rec_qty = min_order_qty

        # Risk indicator: if on_hand < near-term demand (next 2 weeks) => stockout risk
        near_window = min(2, cover_window)
        near_demand = g.loc[g["horizon"].between(1, near_window), "yhat_clamped"].sum()
        stockout_risk = 0.0 if near_demand <= 0 else float(max(0.0, near_demand - on_hand) / near_demand)

        # Decision label
        if g["horizon"].max() == 0:
            decision = "REVIEW"  # no forecasts available
            reason = "No forecast found for this series (not in top-k selection)."
        elif rec_qty > 0:
            decision = "ORDER"
            reason = (
                f"Stock position below target for cover window {cover_window}w "
                f"(LT={lead_time}, review={review_weeks})."
            )
        else:
            if stockout_risk >= config.review_risk_threshold:
                decision = "REVIEW"
                reason = f"High stockout risk ({stockout_risk:.0%}) despite zero order — check inventory/lead time."
            else:
                decision = "HOLD"
                reason = "Stock position meets target + safety."

        # Add demand type context to reason (business transparency)
        reason = f"{reason} | demand_type={demand_type} factor={demand_factor:.2f}"

        rows.append(
            {
                "branch_id": b,
                "item_code": item,
                "decision": decision,
                "recommended_order_qty": int(rec_qty),
                "pack_size": int(pack_size),
                "min_order_qty": int(min_order_qty),
                "on_hand": float(on_hand),
                "on_order": float(on_order),
                "lead_time_weeks": int(lead_time),
                "review_weeks": int(review_weeks),
                "cover_window_weeks": int(cover_window),
                "demand_raw_cover": float(demand_raw),
                "demand_weighted_cover": float(demand_weighted),
                "safety_stock": float(safety),
                "target_stock_position": float(target_stock_position),
                "current_stock_position": float(stock_position),
                "net_needed": float(net_needed),
                "near_term_demand_1_2w": float(near_demand),
                "stockout_risk": float(stockout_risk),
                "demand_type": demand_type,
                "demand_factor": float(demand_factor),
                "reason": reason,
            }
        )

    out = pd.DataFrame(rows).sort_values(["decision", "stockout_risk"], ascending=[True, False])
    return out


def default_replenishment_config(max_horizon: int = 8) -> ReplenishmentConfig:
    # Stronger weight for near horizons. Adjust later based on real outcomes.
    # Example weights (h=1..8): 1.00, 0.95, 0.90, 0.80, 0.70, 0.55, 0.40, 0.30
    weights = {}
    curve = [1.00, 0.95, 0.90, 0.80, 0.70, 0.55, 0.40, 0.30]
    for i in range(1, max_horizon + 1):
        weights[i] = curve[i - 1] if i - 1 < len(curve) else 0.25

    # Demand-type multipliers (business defaults)
    demand_type_multipliers = {
        "STABLE": 1.00,
        "INTERMITTENT": 1.20,
        "VOLATILE": 1.40,
        "NO_DEMAND": 0.00,
    }

    return ReplenishmentConfig(horizon_weights=weights, demand_type_multipliers=demand_type_multipliers)
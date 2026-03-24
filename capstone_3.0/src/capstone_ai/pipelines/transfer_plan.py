from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class TransferPlanResult:
    transfers: pd.DataFrame
    system: pd.DataFrame


def _ensure_cols(df: pd.DataFrame, required: list[str], name: str) -> None:
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f"{name} missing required columns: {sorted(missing)}")


def _default_horizon_weights(max_h: int) -> Dict[int, float]:
    base = [1.00, 0.95, 0.90, 0.80, 0.70, 0.55]
    w: Dict[int, float] = {}
    for h in range(1, max_h + 1):
        if h <= len(base):
            w[h] = base[h - 1]
        else:
            w[h] = 0.50 * (0.97 ** (h - len(base)))
    return w


def build_step2_transfer_plan(
    *,
    forecasts_df: pd.DataFrame,
    inventory_df: pd.DataFrame,
    demand_to_stock_map: Dict[str, str] | None = None,
    warehouse_branch_id: str = "1",
    exclude_receivers: Tuple[str, ...] = ("WH1_SALES",),
    reliability_weeks: int = 6,
    horizon_weights: Dict[int, float] | None = None,
) -> TransferPlanResult:
    """
    STEP-2 (Business-first):
    - Transfers first (redistribute inventory)
    - Korea order only if SYSTEM stock < SYSTEM target (system_shortage > 0)

    Key Alkhayar rule:
    - WH1_SALES is a demand node, not a stock node.
      WH1_SALES demand pulls from stock node branch_id=1.

    IMPORTANT:
    - We do NOT sum all 24 horizons as "target demand".
      We use a planning cover window:
        cover_window_weeks = min(reliability_weeks, lead_time_weeks + review_weeks)
      If lead/review are not present, fallback to reliability_weeks.

    Inputs:
      forecasts_df: branch_id,item_code,horizon,yhat
      inventory_df: branch_id,item_code,on_hand,on_order
                    (optional: safety_stock_level, lead_time_weeks, review_weeks)

    Outputs:
      transfers per (from_branch_id,to_branch_id,item_code)
      system per item_code: system_stock, system_target, system_shortage, order_korea_qty
    """

    _ensure_cols(forecasts_df, ["branch_id", "item_code", "horizon", "yhat"], "forecasts_df")
    _ensure_cols(inventory_df, ["branch_id", "item_code", "on_hand", "on_order"], "inventory_df")

    f = forecasts_df.copy()
    inv = inventory_df.copy()

    # Normalize IDs
    f["branch_id"] = f["branch_id"].astype(str).str.strip()
    f["item_code"] = f["item_code"].astype(str).str.strip()
    inv["branch_id"] = inv["branch_id"].astype(str).str.strip()
    inv["item_code"] = inv["item_code"].astype(str).str.strip()

    f["horizon"] = pd.to_numeric(f["horizon"], errors="coerce").fillna(0).astype(int)
    f["yhat"] = pd.to_numeric(f["yhat"], errors="coerce").fillna(0.0).astype(float)

    # Demand -> Stock mapping (WH1_SALES demand belongs to warehouse stock node "1")
    if demand_to_stock_map is None:
        demand_to_stock_map = {"WH1_SALES": warehouse_branch_id}
    f["stock_branch_id"] = f["branch_id"].map(demand_to_stock_map).fillna(f["branch_id"])

    # Inventory stock position
    inv["on_hand"] = pd.to_numeric(inv["on_hand"], errors="coerce").fillna(0.0)
    inv["on_order"] = pd.to_numeric(inv["on_order"], errors="coerce").fillna(0.0)
    inv["stock_position"] = (inv["on_hand"] + inv["on_order"]).astype(float)

    # OPTIONAL: safety buffer
    if "safety_stock_level" in inv.columns:
        inv["safety_stock_level"] = pd.to_numeric(inv["safety_stock_level"], errors="coerce").fillna(0.0)
    else:
        inv["safety_stock_level"] = 0.0

    # OPTIONAL: lead/review if present (to compute cover window)
    has_lead = "lead_time_weeks" in inv.columns
    has_review = "review_weeks" in inv.columns
    if has_lead:
        inv["lead_time_weeks"] = pd.to_numeric(inv["lead_time_weeks"], errors="coerce").fillna(0).astype(int)
    else:
        inv["lead_time_weeks"] = 0
    if has_review:
        inv["review_weeks"] = pd.to_numeric(inv["review_weeks"], errors="coerce").fillna(0).astype(int)
    else:
        inv["review_weeks"] = 0

    reliability_weeks = int(reliability_weeks)
    if reliability_weeks <= 0:
        raise ValueError("reliability_weeks must be >= 1")

    if horizon_weights is None:
        horizon_weights = _default_horizon_weights(max_h=reliability_weeks)
    horizon_weights = {int(k): float(v) for k, v in horizon_weights.items()}

    # ---- cover window per node (kept as a temp column in inv only for filtering forecasts) ----
    if has_lead or has_review:
        inv["_cover_window_weeks"] = (inv["lead_time_weeks"] + inv["review_weeks"]).clip(lower=1)
    else:
        inv["_cover_window_weeks"] = reliability_weeks

    inv["_cover_window_weeks"] = inv["_cover_window_weeks"].apply(lambda x: int(min(int(x), reliability_weeks)))

    # ---- compute target demand for horizons <= cover window ----
    fw = f.merge(
        inv[["branch_id", "item_code", "_cover_window_weeks"]].rename(columns={"branch_id": "stock_branch_id"}),
        on=["stock_branch_id", "item_code"],
        how="left",
    )

    fw["_cover_window_weeks"] = fw["_cover_window_weeks"].fillna(reliability_weeks).astype(int)
    fw = fw[(fw["horizon"] >= 1) & (fw["horizon"] <= fw["_cover_window_weeks"])].copy()

    fw["h_weight"] = fw["horizon"].map(horizon_weights).fillna(0.0)
    fw["yhat_weighted"] = fw["yhat"] * fw["h_weight"]

    demand_target = (
        fw.groupby(["stock_branch_id", "item_code"], as_index=False)
        .agg(
            target_demand=("yhat_weighted", "sum"),
            raw_demand_unweighted=("yhat", "sum"),
            cover_window_weeks=("_cover_window_weeks", "max"),
        )
        .rename(columns={"stock_branch_id": "branch_id"})
    )

    # ---- join target to inventory nodes ----
    # IMPORTANT: drop the temp column before merge to avoid column name collision
    inv2 = inv.drop(columns=["_cover_window_weeks"], errors="ignore")

    node = inv2.merge(demand_target, on=["branch_id", "item_code"], how="left")
    node["target_demand"] = node["target_demand"].fillna(0.0)
    node["raw_demand_unweighted"] = node["raw_demand_unweighted"].fillna(0.0)
    node["cover_window_weeks"] = node["cover_window_weeks"].fillna(reliability_weeks).astype(int)

    # ---- need qty (integer units) ----
    need_raw = (node["target_demand"] - node["stock_position"]).astype(float)
    node["need_qty"] = np.ceil(need_raw.clip(lower=0.0)).astype(int)

    # ---- donor availability ----
    node["available_to_transfer"] = (node["stock_position"] - node["safety_stock_level"]).clip(lower=0.0)

    # ---- system totals ----
    system_stock = (
        node.groupby(["item_code"], as_index=False)["stock_position"]
        .sum()
        .rename(columns={"stock_position": "system_stock_position"})
    )
    system_target = (
        demand_target.groupby(["item_code"], as_index=False)["target_demand"]
        .sum()
        .rename(columns={"target_demand": "system_target_demand"})
    )
    system = system_stock.merge(system_target, on="item_code", how="outer").fillna(0.0)
    system["system_shortage"] = (system["system_target_demand"] - system["system_stock_position"]).astype(float)

    # ---- transfers (warehouse first) ----
    transfers_rows: list[dict] = []

    receivers = node[~node["branch_id"].isin(exclude_receivers)].copy()
    receivers = receivers[receivers["need_qty"] > 0].copy()

    donors = node[node["available_to_transfer"] > 0].copy()
    donors["donor_priority"] = np.where(donors["branch_id"] == warehouse_branch_id, 0, 1)
    donors = donors.sort_values(["donor_priority", "branch_id", "item_code"]).reset_index(drop=True)

    for (to_branch, item), g_need in receivers.groupby(["branch_id", "item_code"], sort=False):
        need_left = int(g_need["need_qty"].iloc[0])
        if need_left <= 0:
            continue

        donors_item_idx = donors.index[donors["item_code"] == item].tolist()
        if not donors_item_idx:
            continue

        for idx in donors_item_idx:
            if need_left <= 0:
                break

            from_branch = str(donors.loc[idx, "branch_id"])
            if from_branch == to_branch:
                continue

            avail = float(donors.loc[idx, "available_to_transfer"])
            if avail <= 0:
                continue

            take = int(min(avail, need_left))
            if take <= 0:
                continue

            donors.loc[idx, "available_to_transfer"] = avail - take
            need_left -= take

            transfers_rows.append(
                {
                    "from_branch_id": from_branch,
                    "to_branch_id": to_branch,
                    "item_code": item,
                    "need_qty": int(g_need["need_qty"].iloc[0]),
                    "transfer_qty": int(take),
                    "remaining_need_after_transfer": int(need_left),
                }
            )

    transfers = pd.DataFrame(transfers_rows)
    if transfers.empty:
        transfers = pd.DataFrame(
            columns=[
                "from_branch_id",
                "to_branch_id",
                "item_code",
                "need_qty",
                "transfer_qty",
                "remaining_need_after_transfer",
            ]
        )

    # ---- system order AFTER transfers ----
    transfer_out = transfers.groupby(["item_code"], as_index=False)["transfer_qty"].sum().rename(
        columns={"transfer_qty": "total_transfer_qty"}
    )
    system = system.merge(transfer_out, on="item_code", how="left").fillna({"total_transfer_qty": 0.0})

    # Korea order allowed only if system_shortage > 0
    system["order_korea_qty"] = system["system_shortage"].clip(lower=0.0)

    # attach system_shortage to transfer rows
    if not transfers.empty:
        transfers = transfers.merge(system[["item_code", "system_shortage"]], on="item_code", how="left")
        transfers["system_shortage"] = transfers["system_shortage"].fillna(0.0)

    system = system.sort_values("order_korea_qty", ascending=False).reset_index(drop=True)
    transfers = transfers.sort_values(["item_code", "to_branch_id", "from_branch_id"]).reset_index(drop=True)

    # Ensure integer outputs
    for c in ["need_qty", "transfer_qty", "remaining_need_after_transfer"]:
        if c in transfers.columns:
            transfers[c] = pd.to_numeric(transfers[c], errors="coerce").fillna(0).astype(int)

    return TransferPlanResult(transfers=transfers, system=system)
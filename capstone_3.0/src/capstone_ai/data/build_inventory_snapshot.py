"""
Inventory snapshot builder.

Responsibility:
- Convert current_stock.csv (raw operational stock) into inventory_snapshot.csv
  used by replenishment engine.

Input (current_stock.csv) expected columns (flexible):
  BranchID, ItemCode, CurrentQuantity, ReservedQuantity, SafetyStockLevel, LastUpdatedAt
  (BranchName, ItemName are optional)

NOTE:
- Real files often come with tab/semicolon delimiters AND messy headers (spaces/BOM/case).
- This builder is robust: it normalizes headers and accepts common variants.

IMPORTANT (Alkhayar reality):
- BranchID=1 in current_stock is the MAIN WAREHOUSE stock node (keep it as "1").
- WH1_SALES is a SALES/DEMAND node created only in sales_transactions/weekly_demand,
  not a stock node. So we DO NOT remap BranchID=1 -> WH1_SALES here.

Output (inventory_snapshot.csv) columns:
  branch_id,item_code,on_hand,on_order,lead_time_weeks,review_weeks,pack_size,min_order_qty,safety_stock_level,last_updated_at
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class InventorySnapshotResult:
    snapshot: pd.DataFrame
    rows: int
    branches: int
    items: int


def build_inventory_snapshot_from_current_stock(
    current_stock_df: pd.DataFrame,
    *,
    korea_lead_time_weeks: int = 17,
    review_weeks: int = 1,
    default_pack_size: int = 1,
    default_min_order_qty: int = 0,
    split_branch1_sales_id: str = "WH1_SALES",  # kept for compatibility, not used here
) -> InventorySnapshotResult:
    df = current_stock_df.copy()

    # -----------------------------
    # Robust header normalization
    # -----------------------------
    df.columns = [str(c).replace("\ufeff", "").strip() for c in df.columns]
    df.columns = (
        df.columns.astype(str)
        .str.replace("\ufeff", "", regex=False)  # remove BOM if exists
        .str.strip()
    )

    # Case-insensitive rename for common variants
    lower_to_actual = {c.lower(): c for c in df.columns}

    def _rename_if_present(*candidates: str, target: str) -> None:
        for cand in candidates:
            k = cand.lower()
            if k in lower_to_actual:
                df.rename(columns={lower_to_actual[k]: target}, inplace=True)
                return

    _rename_if_present("BranchID", "BranchId", "branch_id", "branchid", target="BranchID")
    _rename_if_present("ItemCode", "Item_Code", "item_code", "itemcode", target="ItemCode")
    _rename_if_present(
        "CurrentQuantity", "CurrentQty", "current_quantity", "qty", "quantity", target="CurrentQuantity"
    )
    _rename_if_present(
        "ReservedQuantity", "ReservedQty", "reserved_quantity", "reserved", target="ReservedQuantity"
    )
    _rename_if_present("SafetyStockLevel", "SafetyStock", "safety_stock_level", target="SafetyStockLevel")
    _rename_if_present("LastUpdatedAt", "LastUpdate", "updated_at", "last_updated_at", target="LastUpdatedAt")

    # Required check AFTER normalization
    required = {"BranchID", "ItemCode", "CurrentQuantity", "ReservedQuantity"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            "current_stock_df missing required columns after normalization: "
            f"{sorted(missing)}. Found columns: {list(df.columns)}"
        )

    # -----------------------------
    # Normalize types
    # -----------------------------
    df["BranchID"] = df["BranchID"].astype(str).str.strip()
    df["ItemCode"] = df["ItemCode"].astype(str).str.strip()

    # Guard: current_stock must NOT contain demand-only nodes
    df = df[df["BranchID"] != "WH1_SALES"].copy()

    df["CurrentQuantity"] = pd.to_numeric(df["CurrentQuantity"], errors="coerce").fillna(0.0)
    df["ReservedQuantity"] = pd.to_numeric(df["ReservedQuantity"], errors="coerce").fillna(0.0)

    # IMPORTANT (fixed):
    # DO NOT remap BranchID=1 to WH1_SALES. BranchID=1 is your MAIN WAREHOUSE inventory.
    # WH1_SALES exists only on the demand/forecast side.
    # If you ever need a mapping, do it later in the replenishment/transfer logic layer.

    # Business rule: available stock for planning
    df["on_hand"] = (df["CurrentQuantity"] - df["ReservedQuantity"]).clip(lower=0.0)

    # Optional columns
    if "SafetyStockLevel" in df.columns:
        df["SafetyStockLevel"] = pd.to_numeric(df["SafetyStockLevel"], errors="coerce").fillna(0.0)
    else:
        df["SafetyStockLevel"] = 0.0

    if "LastUpdatedAt" in df.columns:
        df["LastUpdatedAt"] = df["LastUpdatedAt"].astype(str)
    else:
        df["LastUpdatedAt"] = ""

    out = pd.DataFrame(
        {
            "branch_id": df["BranchID"],
            "item_code": df["ItemCode"],
            "on_hand": df["on_hand"].astype(float),
            "on_order": 0.0,  # until we integrate PO/open orders data
            "lead_time_weeks": int(korea_lead_time_weeks),
            "review_weeks": int(review_weeks),
            "pack_size": int(default_pack_size),
            "min_order_qty": int(default_min_order_qty),
            "safety_stock_level": df["SafetyStockLevel"].astype(float),
            "last_updated_at": df["LastUpdatedAt"],
        }
    )

    # Aggregate in case current_stock has duplicates per BranchID+ItemCode
    out = (
        out.groupby(["branch_id", "item_code"], as_index=False)
        .agg(
            on_hand=("on_hand", "sum"),
            on_order=("on_order", "sum"),
            lead_time_weeks=("lead_time_weeks", "max"),
            review_weeks=("review_weeks", "max"),
            pack_size=("pack_size", "max"),
            min_order_qty=("min_order_qty", "max"),
            safety_stock_level=("safety_stock_level", "max"),
            last_updated_at=("last_updated_at", "max"),
        )
    )

    return InventorySnapshotResult(
        snapshot=out,
        rows=len(out),
        branches=out["branch_id"].nunique(),
        items=out["item_code"].nunique(),
    )
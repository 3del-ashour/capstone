"""
Sales data cleaning module.

Responsibility:
- Load raw sales transactions (read-only)
- Apply strict data validation and business rules
- Output a clean, deduplicated transaction dataset
- Does NOT aggregate (aggregation is a separate step)

This module is Phase-1 critical and Phase-2 safe.
"""

from __future__ import annotations

from pathlib import Path
from datetime import datetime

import pandas as pd


REQUIRED_COLUMNS = {
    "Date",
    "BranchID",
    "BranchName",
    "InvoiceNumber",
    "ItemCode",
    "ItemName",
    "QuantitySold",
}


def load_and_clean_sales(raw_path: Path) -> pd.DataFrame:
    """
    Load and clean raw sales transactions.

    Business rules enforced:
    - Invalid dates are dropped
    - Negative quantities (returns) are removed
    - Future-dated transactions are removed
    - Duplicate invoice lines are consolidated

    Parameters
    ----------
    raw_path : Path
        Path to sales_transactions.csv

    Returns
    -------
    pd.DataFrame
        Cleaned transaction-level dataset
    """
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw sales file not found: {raw_path}")

    df = pd.read_csv(raw_path, sep=";")

    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # Rename to internal canonical names
    df = df.rename(
        columns={
            "Date": "date",
            "BranchID": "branch_id",
            "BranchName": "branch_name",
            "InvoiceNumber": "invoice_no",
            "ItemCode": "item_code",
            "ItemName": "item_name",
            "QuantitySold": "qty",
        }
    )

    # Type normalization
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["branch_id"] = df["branch_id"].astype(str)
    df["item_code"] = df["item_code"].astype(str)
    df["invoice_no"] = df["invoice_no"].astype(str)
    df["qty"] = pd.to_numeric(df["qty"], errors="coerce")

    # Drop structurally invalid rows
    df = df.dropna(subset=["date", "branch_id", "item_code", "qty"])

    # Business filters
    df = df[df["qty"] >= 0]
    df = df[df["date"] <= datetime.today()]

    # Deduplicate invoice lines (safe consolidation)
    df = (
        df.groupby(
            ["date", "branch_id", "branch_name", "invoice_no", "item_code", "item_name"],
            as_index=False,
        )["qty"]
        .sum()
    )

    df = df.sort_values("date").reset_index(drop=True)

    return df
from __future__ import annotations
import pandas as pd

WH_BRANCH_ID = 1

def map_location_id(df: pd.DataFrame, branch_col: str, source: str) -> pd.DataFrame:
    """
    source:
      - "sales"   -> branch_id=1 becomes WH1_SALES
      - "movement"-> branch_id=1 becomes WH1
    """
    out = df.copy()
    out[branch_col] = out[branch_col].astype(str)

    if source == "sales":
        out["location_id"] = out[branch_col].where(out[branch_col] != str(WH_BRANCH_ID), "WH1_SALES")
        out["location_type"] = "store"
    elif source == "movement":
        out["location_id"] = out[branch_col].where(out[branch_col] != str(WH_BRANCH_ID), "WH1")
        out["location_type"] = out["location_id"].apply(lambda x: "warehouse" if x == "WH1" else "store")
    else:
        raise ValueError("source must be 'sales' or 'movement'")

    return out
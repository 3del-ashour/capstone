from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from capstone_ai.analysis.demand_classification import classify_weekly_demand


def main() -> None:
    p = argparse.ArgumentParser(description="Classify demand type per (branch_id, item_code) using ADI + CV^2.")
    p.add_argument("--input", required=True, help="Path to weekly_demand.csv (ds, branch_id, item_code, y)")
    p.add_argument("--out", required=True, help="Output CSV path (e.g., data/outputs/demand_types.csv)")
    p.add_argument("--adi-threshold", type=float, default=1.32, help="ADI threshold (default 1.32)")
    p.add_argument("--cv2-threshold", type=float, default=0.49, help="CV^2 threshold (default 0.49)")
    args = p.parse_args()

    in_path = Path(args.input)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(in_path, parse_dates=["ds"])
    res = classify_weekly_demand(df, adi_threshold=args.adi_threshold, cv2_threshold=args.cv2_threshold)

    res.table.to_csv(out_path, index=False)

    print("\n=== Demand classification summary ===")
    print("input:", str(in_path))
    print("out  :", str(out_path))
    print("series:", len(res.table))
    print("\nCounts by demand_type:")
    print(res.table["demand_type"].value_counts())
    print("\nCounts by detail_type:")
    print(res.table["detail_type"].value_counts())
    print("\nSample (top 10):")
    print(res.table.head(10))


if __name__ == "__main__":
    main()
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from capstone_ai.data.build_inventory_snapshot import build_inventory_snapshot_from_current_stock


def main() -> None:
    p = argparse.ArgumentParser(description="Build inventory_snapshot.csv from current_stock.csv")
    p.add_argument("--input", required=True, help="Path to current_stock.csv")
    p.add_argument("--out", required=True, help="Output path for inventory_snapshot.csv")
    p.add_argument("--lead-time-weeks", type=int, default=17, help="Default lead time weeks (Korea ~ 17)")
    p.add_argument("--review-weeks", type=int, default=1, help="Review cadence in weeks (default 1)")
    p.add_argument("--pack-size", type=int, default=1, help="Default pack size (until supplier rules are integrated)")
    p.add_argument("--min-order-qty", type=int, default=0, help="Default MOQ (until supplier rules are integrated)")
    p.add_argument("--branch1-sales-id", default="WH1_SALES", help='Mapping for BranchID=1 sales node (default "WH1_SALES")')

    args = p.parse_args()

    in_path = Path(args.input)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Auto-detect delimiter (handles comma, tab, semicolon, etc.)
    df = pd.read_csv(in_path, sep=None, engine="python")
    # Strip UTF-8 BOM from headers (common in exported CSVs)
    df.columns = [c.replace("\ufeff", "").strip() for c in df.columns]

    res = build_inventory_snapshot_from_current_stock(
        df,
        korea_lead_time_weeks=args.lead_time_weeks,
        review_weeks=args.review_weeks,
        default_pack_size=args.pack_size,
        default_min_order_qty=args.min_order_qty,
        split_branch1_sales_id=args.branch1_sales_id,
    )

    res.snapshot.to_csv(out_path, index=False)

    print("\n=== Inventory snapshot summary ===")
    print("input :", str(in_path))
    print("out   :", str(out_path))
    print("rows  :", res.rows)
    print("branches:", res.branches)
    print("items :", res.items)
    print("\nSample:")
    print(res.snapshot.head(10))


if __name__ == "__main__":
    main()
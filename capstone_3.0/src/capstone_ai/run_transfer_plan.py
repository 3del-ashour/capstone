from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from capstone_ai.pipelines.transfer_plan import build_step2_transfer_plan


def main() -> None:
    p = argparse.ArgumentParser(description="Step-2: Transfer plan + system shortages from forecasts and inventory.")
    p.add_argument("--forecasts", required=True, help="Forecast CSV path (data/outputs/forecasts.csv)")
    p.add_argument("--inventory", required=True, help="Inventory snapshot CSV path (data/processed/inventory_snapshot.csv)")
    p.add_argument("--out", required=True, help="Output transfers CSV (data/outputs/plan_step2_transfers.csv)")
    p.add_argument("--out-system", required=True, help="Output system CSV (data/outputs/plan_step2_system.csv)")
    args = p.parse_args()

    f_path = Path(args.forecasts)
    i_path = Path(args.inventory)
    out_t = Path(args.out)
    out_s = Path(args.out_system)

    out_t.parent.mkdir(parents=True, exist_ok=True)
    out_s.parent.mkdir(parents=True, exist_ok=True)

    f = pd.read_csv(f_path)
    inv = pd.read_csv(i_path)

    res = build_step2_transfer_plan(
        forecasts_df=f,
        inventory_df=inv,
        demand_to_stock_map={"WH1_SALES": "1"},  # critical business rule
        warehouse_branch_id="1",
        exclude_receivers=("WH1_SALES",),        # demand-only node
    )

    res.transfers.to_csv(out_t, index=False)
    res.system.to_csv(out_s, index=False)

    print("\n=== Step-2 Transfer Plan ===")
    print("out:", str(out_t))
    print("rows:", len(res.transfers))
    if len(res.transfers):
        print(res.transfers.head(10))

    print("system summary:", str(out_s))


if __name__ == "__main__":
    main()
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from capstone_ai.pipelines.replenishment import (
    build_replenishment_recommendations,
    default_replenishment_config,
)


def main() -> None:
    p = argparse.ArgumentParser(description="Generate inventory replenishment recommendations from forecasts.")
    p.add_argument("--forecasts", required=True, help="Forecast CSV path (e.g., data/outputs/forecasts.csv)")
    p.add_argument(
        "--inventory",
        required=True,
        help="Inventory snapshot CSV (e.g., data/processed/inventory_snapshot.csv)",
    )
    p.add_argument("--out", required=True, help="Output recommendations CSV (e.g., data/outputs/recommendations.csv)")
    p.add_argument(
        "--demand-types",
        default=None,
        help=(
            "Optional demand classification CSV (from run_demand_classification). "
            "If provided, replenishment can apply demand_type-aware rules."
        ),
    )

    p.add_argument("--max-horizon", type=int, default=8, help="Max horizon expected in forecasts.")
    p.add_argument("--wape-proxy", type=float, default=0.45, help="Uncertainty proxy for safety stock.")
    p.add_argument("--z", type=float, default=1.28, help="Service level z-value (1.28 ~ 90% one-sided).")

    args = p.parse_args()

    forecasts_path = Path(args.forecasts)
    inv_path = Path(args.inventory)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    f = pd.read_csv(forecasts_path)
    inv = pd.read_csv(inv_path)

    demand_types_df = None
    if args.demand_types:
        demand_types_df = pd.read_csv(args.demand_types)

    cfg = default_replenishment_config(max_horizon=args.max_horizon)
    cfg = cfg.__class__(  # keep dataclass frozen, recreate
        horizon_weights=cfg.horizon_weights,
        z_value=args.z,
        wape_proxy=args.wape_proxy,
        clamp_min=cfg.clamp_min,
        clamp_max_multiplier=cfg.clamp_max_multiplier,
        review_risk_threshold=cfg.review_risk_threshold,
    )

    rec = build_replenishment_recommendations(
        forecasts_df=f,
        inventory_df=inv,
        config=cfg,
        demand_types_df=demand_types_df,
    )
    rec.to_csv(out_path, index=False)

    print("\n=== Replenishment summary ===")
    print("forecasts:", str(forecasts_path))
    print("inventory:", str(inv_path))
    print("demand_types:", str(Path(args.demand_types)) if args.demand_types else "None")
    print("out:", str(out_path))
    print("rows:", len(rec))

    if "decision" in rec.columns:
        print("\nDecision counts:")
        print(rec["decision"].value_counts())

    print("\nTop risk items:")
    cols = ["branch_id", "item_code", "decision", "recommended_order_qty", "stockout_risk", "reason"]
    cols = [c for c in cols if c in rec.columns]
    if cols:
        print(rec.sort_values("stockout_risk", ascending=False)[cols].head(10))
    else:
        print(rec.head(10))


if __name__ == "__main__":
    main()
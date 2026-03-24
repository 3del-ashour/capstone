import pandas as pd
import numpy as np

from capstone_ai.models.lgbm_global_model import GlobalLightGBMModel
from capstone_ai.pipelines.selection import select_series


def wape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = max(1.0, float(np.sum(y_true)))
    return float(np.sum(np.abs(y_true - y_pred)) / denom)


def main():
    # Settings
    TOP_K = 200
    MIN_WEEKS = 20
    HORIZON = 24

    # Rolling cuts:
    # We'll evaluate multiple cut dates near the end of history.
    # Using last N cuts so we have SOME truth for horizons.
    NUM_CUTS = 6  # adjust later if you want

    df = pd.read_csv("data/processed/weekly_demand.csv", parse_dates=["ds"])

    # Select stable series
    selected = select_series(df, min_weeks=MIN_WEEKS, top_k=TOP_K)
    if isinstance(selected, tuple):
        selected = selected[0]

    selected["branch_id"] = selected["branch_id"].astype(str)
    selected["item_code"] = selected["item_code"].astype(str)
    selected = selected.sort_values(["branch_id", "item_code", "ds"]).reset_index(drop=True)

    # Global model trained on ALL selected history (this mirrors production)
    model = GlobalLightGBMModel()
    model.fit(selected)

    # Get candidate cut dates from the global timeline (weekly Sundays)
    all_ds = sorted(pd.to_datetime(selected["ds"].unique()))
    if len(all_ds) < (MIN_WEEKS + 5):
        raise SystemExit("Not enough dates to run rolling evaluation.")

    # Choose last NUM_CUTS cut dates, but not the very last date
    # (we need some future truth)
    cut_dates = all_ds[-(NUM_CUTS + 1) : -1]

    rows = []

    # Evaluate per cut date
    for cut_ds in cut_dates:
        # Train history is <= cut date, truth is > cut date
        hist = selected[selected["ds"] <= cut_ds].copy()
        truth = selected[selected["ds"] > cut_ds].copy()

        # Forecast from this cut
        preds = model.predict_next_horizon(history_df=hist, horizon_weeks=HORIZON).predictions.copy()

        # Join forecast with truth
        merged = preds.merge(
            truth.rename(columns={"y": "y_true"}),
            on=["ds", "branch_id", "item_code"],
            how="inner",
        )

        # Compute WAPE by horizon for this cut
        for h in range(1, HORIZON + 1):
            mh = merged[merged["horizon"] == h]
            if len(mh) == 0:
                continue
            y_t = mh["y_true"].to_numpy(dtype=float)
            y_p = mh["yhat"].to_numpy(dtype=float)
            rows.append(
                {
                    "cut_ds": pd.to_datetime(cut_ds).date(),
                    "horizon": h,
                    "rows": len(mh),
                    "wape": wape(y_t, y_p),
                    "mae": float(np.mean(np.abs(y_t - y_p))),
                }
            )

    out = pd.DataFrame(rows)
    if out.empty:
        raise SystemExit("No joined truth rows. Increase history or reduce horizon/cuts.")

    # Aggregate across cuts
    agg = (
        out.groupby("horizon", as_index=False)
        .agg(
            cuts=("cut_ds", "nunique"),
            rows=("rows", "sum"),
            wape_mean=("wape", "mean"),
            wape_median=("wape", "median"),
            mae_mean=("mae", "mean"),
        )
        .sort_values("horizon")
    )

    print("\n=== Horizon decay (Global LGBM) ===")
    print(agg.to_string(index=False))

    # Quick “usable horizon” heuristic: where wape_mean stays under thresholds
    for thr in [0.6, 0.8, 1.0]:
        ok = agg[agg["wape_mean"] <= thr]
        if len(ok) == 0:
            print(f"\nNo horizons have mean WAPE <= {thr}.")
        else:
            print(f"\nMax horizon with mean WAPE <= {thr}: {int(ok['horizon'].max())}")

    # Save detailed + aggregated
    out_path_detail = "data/outputs/horizon_decay_detail.csv"
    out_path_agg = "data/outputs/horizon_decay_agg.csv"
    Path = __import__("pathlib").Path
    Path("data/outputs").mkdir(parents=True, exist_ok=True)

    out.to_csv(out_path_detail, index=False)
    agg.to_csv(out_path_agg, index=False)
    print("\nSaved:")
    print(" -", out_path_detail)
    print(" -", out_path_agg)


if __name__ == "__main__":
    main()
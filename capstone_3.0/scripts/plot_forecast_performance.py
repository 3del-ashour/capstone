# scripts/plot_forecast_performance.py

import os
import pandas as pd
import matplotlib.pyplot as plt


OUT_DIR = "artifacts/charts"
os.makedirs(OUT_DIR, exist_ok=True)

AGG_PATH = "data/outputs/horizon_decay_agg.csv"
OUT_PATH = os.path.join(OUT_DIR, "forecast_error_by_horizon.png")


def main() -> None:
    print("PWD:", os.getcwd())
    print("OUT_DIR:", os.path.abspath(OUT_DIR))
    print("Looking for:", os.path.abspath(AGG_PATH))

    if not os.path.exists(AGG_PATH):
        print(f"SKIP: {AGG_PATH} not found. Run: python3 tests/eval_horizon_decay.py")
        return

    df = pd.read_csv(AGG_PATH)
    print("Loaded:", AGG_PATH, "rows=", len(df), "cols=", list(df.columns))

    # Normalize / validate required columns
    if "horizon" not in df.columns:
        raise ValueError(f"Missing required column 'horizon' in {AGG_PATH}")

    # Use wape_mean if present (your file has it)
    wape_col = None
    for cand in ["wape_mean", "wape", "wape_avg", "wapeMean"]:
        if cand in df.columns:
            wape_col = cand
            break
    if wape_col is None:
        raise ValueError(
            f"Missing WAPE column in {AGG_PATH}. Found columns: {list(df.columns)} "
            f"(expected one of: wape_mean, wape, wape_avg)"
        )

    # Clean / sort
    df["horizon"] = pd.to_numeric(df["horizon"], errors="coerce")
    df[wape_col] = pd.to_numeric(df[wape_col], errors="coerce")
    df = df.dropna(subset=["horizon", wape_col]).copy()
    df = df.sort_values("horizon")

    # --- Plot: match the old “small” plot (WAPE mean only) ---
    plt.figure(figsize=(6, 4))
    plt.plot(df["horizon"], df[wape_col], marker="o")
    plt.title("Forecast Error vs Horizon (Backtest WAPE Mean)")
    plt.xlabel("Forecast Horizon (weeks ahead)")
    plt.ylabel("Mean WAPE (lower is better)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_PATH, dpi=160)
    plt.close()

    print("Saved:", OUT_PATH)


if __name__ == "__main__":
    main()
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from capstone_ai.models.lgbm_global_model import GlobalLightGBMModel
from capstone_ai.pipelines.selection import select_series


def _normalize_selection_output(result):
    """
    Accept both:
      - DataFrame (selected rows only)
      - tuple(selected_df, stats_df, ...)
    Return: (selected_df, stats_df with MultiIndex [branch_id, item_code])
    """
    if isinstance(result, pd.DataFrame):
        selected = result
        stats = (
            selected.groupby(["branch_id", "item_code"])
            .agg(weeks=("ds", "count"), total_y=("y", "sum"))
            .sort_values("total_y", ascending=False)
        )
        return selected, stats

    if isinstance(result, tuple) and len(result) >= 2:
        selected, stats = result[0], result[1]
        if not isinstance(selected, pd.DataFrame) or not isinstance(stats, pd.DataFrame):
            raise TypeError("select_series() tuple must contain DataFrames in first two positions.")
        if not isinstance(stats.index, pd.MultiIndex):
            if {"branch_id", "item_code"}.issubset(stats.columns):
                stats = stats.set_index(["branch_id", "item_code"])
        return selected, stats

    raise TypeError(f"select_series() must return a DataFrame or a tuple(selected, stats, ...). Got: {type(result)}")


def _extract_pred_df(global_result) -> pd.DataFrame:
    """
    Accept different result attribute names (future-proof).
    Must return a DataFrame that includes yhat.
    """
    candidates = ["predictions", "forecast_df", "yhat_df", "pred_df", "df"]
    for attr in candidates:
        obj = getattr(global_result, attr, None)
        if isinstance(obj, pd.DataFrame):
            if "yhat" not in obj.columns:
                raise KeyError(
                    f"Forecast df found at '{attr}' but missing 'yhat'. Columns: {list(obj.columns)}"
                )
            return obj
    raise AttributeError(
        "Could not find a forecast DataFrame inside GlobalForecastResult. "
        f"Tried attrs={candidates}. Available attrs: {dir(global_result)}"
    )


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train global LGBM and export forecasts.")
    p.add_argument("--input", required=True, help="Path to weekly_demand.csv (must include ds, branch_id, item_code, y)")
    p.add_argument("--out", required=True, help="Output forecast file path (.csv or .parquet)")
    p.add_argument("--horizon", type=int, default=8, help="Forecast horizon in weeks (default: 8)")
    p.add_argument("--min-weeks", type=int, default=20, help="Minimum weeks per series to be eligible (default: 20)")
    p.add_argument("--top-k", type=int, default=200, help="Number of top series to include (default: 200)")
    return p


def main() -> int:
    args = build_arg_parser().parse_args()

    input_path = Path(args.input)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # 1) Load
    df = pd.read_csv(input_path, parse_dates=["ds"])

    required = {"ds", "branch_id", "item_code", "y"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Input missing required columns: {sorted(missing)}")

    # Keep things consistent (same as your test script)
    df["branch_id"] = df["branch_id"].astype(str)
    df["item_code"] = df["item_code"].astype(str)
    df["y"] = df["y"].astype(float)

    # 2) Select series
    result = select_series(df, min_weeks=args.min_weeks, top_k=args.top_k)
    selected, stats = _normalize_selection_output(result)

    # Safety: enforce expected dtypes for the model
    selected["branch_id"] = selected["branch_id"].astype(str)
    selected["item_code"] = selected["item_code"].astype(str)
    selected["y"] = selected["y"].astype(float)

    if selected.empty:
        raise RuntimeError("No series selected. Try lowering --min-weeks or increasing data coverage.")

    # 3) Train global model
    model = GlobalLightGBMModel()
    model.fit(selected)

    # 4) Predict horizon for ALL selected series using FULL history
    result_obj = model.predict_next_horizon(history_df=selected, horizon_weeks=args.horizon)
    pred_df = _extract_pred_df(result_obj)

    # 5) Add metadata
    created_at = datetime.now(timezone.utc).isoformat()
    pred_df = pred_df.copy()
    pred_df["model"] = "global_lgbm"
    pred_df["created_at"] = created_at

    # enforce consistent output types
    pred_df["branch_id"] = pred_df["branch_id"].astype(str)
    pred_df["item_code"] = pred_df["item_code"].astype(str)

    # 6) Save
    if out_path.suffix.lower() == ".csv":
        pred_df.to_csv(out_path, index=False)
    elif out_path.suffix.lower() in {".parquet", ".pq"}:
        pred_df.to_parquet(out_path, index=False)
    else:
        raise ValueError("Unsupported output format. Use .csv or .parquet")

    # 7) Print a clean summary (helps demo + debugging)
    print("\n=== Selection summary ===")
    print(f"input: {input_path}")
    print(f"selected points: {len(selected):,}")
    print(f"unique series: {selected.groupby(['branch_id','item_code']).ngroups:,}")
    print("\nTop-10 by total demand:")
    print(stats.head(10))

    print("\n=== Forecast summary ===")
    print(f"out: {out_path}")
    print(f"rows: {len(pred_df):,}")
    print(pred_df.head(10))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
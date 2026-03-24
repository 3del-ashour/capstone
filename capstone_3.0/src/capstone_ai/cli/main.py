from __future__ import annotations

import os
from pathlib import Path

from capstone_ai.data.clean_sales import load_and_clean_sales
from capstone_ai.data.build_weekly import build_weekly_demand


def _get_data_dir() -> Path:
    # 1) Docker/runtime override
    env_dir = os.getenv("CAPSTONE_DATA_DIR")
    if env_dir:
        return Path(env_dir)

    # 2) Default: project root relative to this file (src layout)
    # src/capstone_ai/cli/main.py -> project_root/data
    return Path(__file__).resolve().parents[3] / "data"


def main() -> None:
    data_dir = _get_data_dir()

    raw_data_path = data_dir / "raw" / "sales_transactions.csv"
    out_weekly_path = data_dir / "processed" / "weekly_demand.csv"

    print("🔹 Starting Phase-1 data pipeline")
    print(f"🔹 Raw data: {raw_data_path}")

    cleaned_sales = load_and_clean_sales(raw_data_path)
    weekly = build_weekly_demand(cleaned_sales)

    out_weekly_path.parent.mkdir(parents=True, exist_ok=True)
    weekly.to_csv(out_weekly_path, index=False)

    print("✅ Phase-1 data pipeline completed")
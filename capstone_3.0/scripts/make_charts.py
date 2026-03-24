import os
import pandas as pd
import matplotlib.pyplot as plt

# -----------------------
# Paths (FINAL REPORT OUTPUT)
# -----------------------
OUTPUT_DIR = "artifacts/charts"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# -----------------------
# 1. Demand Type Distribution
# -----------------------
demand_types = pd.read_csv("data/outputs/demand_types.csv")

plt.figure(figsize=(8, 6))
demand_types["demand_type"].value_counts().plot(kind="bar")
plt.title("Demand Type Distribution")
plt.xlabel("Demand Type")
plt.ylabel("Number of SKU-Series")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "demand_type_distribution.png"), dpi=200, bbox_inches="tight")
plt.close()

# -----------------------
# 2. Forecast Horizon Coverage
# -----------------------
forecasts = pd.read_csv("data/outputs/forecasts.csv")

plt.figure(figsize=(10, 6))
forecasts["horizon"].value_counts().sort_index().plot(kind="bar")
plt.title("Forecast Horizon Coverage")
plt.xlabel("Forecast Horizon (Weeks Ahead)")
plt.ylabel("Number of Forecast Rows")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "forecast_horizon_coverage.png"), dpi=200, bbox_inches="tight")
plt.close()

# -----------------------
# 3. Top System Shortages (Korea Orders)
# -----------------------
system = pd.read_csv("data/outputs/plan_step2_system.csv")

top_shortages = system.sort_values("order_korea_qty", ascending=False).head(10)

plt.figure(figsize=(10, 6))
plt.bar(top_shortages["item_code"].astype(str), top_shortages["order_korea_qty"])
plt.title("Top 10 Items Requiring Korea Orders")
plt.xlabel("Item Code")
plt.ylabel("Order Quantity")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "top_system_shortages.png"), dpi=200, bbox_inches="tight")
plt.close()

# -----------------------
# 4. Transfer Volume by Branch
# -----------------------
transfers = pd.read_csv("data/outputs/plan_step2_transfers.csv")

if not transfers.empty:
    transfer_by_branch = (
        transfers.groupby("from_branch_id")["transfer_qty"]
        .sum()
        .sort_values(ascending=False)
    )

    plt.figure(figsize=(10, 6))
    transfer_by_branch.plot(kind="bar")
    plt.title("Total Transfer Quantity by Donor Branch")
    plt.xlabel("From Branch")
    plt.ylabel("Transferred Quantity")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "transfer_by_branch.png"), dpi=200, bbox_inches="tight")
    plt.close()

print("Charts generated successfully in:", OUTPUT_DIR)
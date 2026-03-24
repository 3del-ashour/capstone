# Capstone 3.0  
## AI-Driven Inventory Optimization & Supply Chain Forecasting System

---

## 📌 Project Overview

This project implements an **end-to-end AI-driven inventory optimization system** designed for multi-branch retail and warehouse environments with long supplier lead times.

The system:
- Forecasts demand using real transactional data
- Classifies demand patterns
- Builds a real inventory snapshot
- Optimizes **inter-branch transfers**
- Triggers **external procurement only when system-wide stock is insufficient**
- Produces analytical outputs and visual artifacts suitable for decision support and academic evaluation

All logic reflects **real operational constraints** and **real company data**.

---

## 📁 Project Structure
capstone_3.0/
│
├── src/                    # Core Python package (capstone_ai)
├── data/
│   ├── raw/                # Raw datasets (sales, stock, master data)
│   ├── processed/          # Cleaned & transformed data
│   └── outputs/            # Forecasts, plans, recommendations
│
├── artifacts/
│   └── charts/             # Generated plots & visual outputs
│
├── scripts/                # Analysis & visualization scripts
├── tests/                  # Basic integrity tests
│
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
└── README.md

---

##  Prerequisites

### Option A — Local Run
- Python **3.11+**
- pip
- Virtual environment support

### Option B — Docker Run (Recommended)
- Docker Desktop (Windows / macOS / Linux)
- Docker Compose v2+

---

##  Running the Project (LOCAL)

###  Navigate to Project
```bash
cd capstone_3.0
# macOS / Linux
python -m venv .venv
# Windows (PowerShell)
.venv\Scripts\activate
pip install --upgrade pip
pip install .

###  Run the Full Pipeline (End-to-End)
## Phase 1 — Data Cleaning & Weekly Demand
python -m capstone_ai.cli.main

##Phase 2 — Demand Classification

python -m capstone_ai.run_demand_classification \
  --input data/processed/weekly_demand.csv \
  --out data/outputs/demand_types.csv

  ##Phase 3 — Inventory Snapshot

  python -m capstone_ai.run_build_inventory_snapshot \
  --input data/raw/current_stock.csv \
  --out data/processed/inventory_snapshot.csv \
  --lead-time-weeks 17 \
  --review-weeks 1

  ##Phase 4 — Forecasting

  python -m capstone_ai.run_forecast \
  --input data/processed/weekly_demand.csv \
  --horizon 24 \
  --min-weeks 20 \
  --top-k 200 \
  --out data/outputs/forecasts.csv

  ##Phase 5 — Transfer & Procurement Planning

  python -m capstone_ai.run_transfer_plan \
  --forecasts data/outputs/forecasts.csv \
  --inventory data/processed/inventory_snapshot.csv \
  --out data/outputs/plan_step2_transfers.csv \
  --out-system data/outputs/plan_step2_system.csv

  ## Generate Charts

  python scripts/make_charts.py
python scripts/plot_forecast_performance.py

######Running the Project (DOCKER)######
docker info
docker compose build --no-cache
docker compose up
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor


@dataclass
class GlobalForecastResult:
    predictions: pd.DataFrame


class GlobalLightGBMModel:
    """
    Global LightGBM model trained across many (branch_id, item_code) series.

    Expected columns in history:
      - ds (datetime-like)
      - branch_id (int/str)
      - item_code (int/str)
      - y (float/int)

    IMPORTANT:
    - This implementation uses DIRECT multi-horizon models (no recursive roll-forward),
      which prevents error compounding for long horizons (e.g., 17+ weeks lead time).
    """

    def __init__(self, *, max_horizon_weeks: int = 24):
        # One model per horizon: models[h] predicts y_{t+h}
        self.models: dict[int, LGBMRegressor] = {}
        self.max_horizon_weeks = int(max_horizon_weeks)

        # Categorical columns must be consistent between training and inference
        self.cat_cols = ["branch_id", "item_code"]
        self._cat_dtypes: dict[str, pd.CategoricalDtype] = {}

        # Minimal stable feature set
        self.feature_cols = [
            "branch_id",
            "item_code",
            "lag_1",
            "lag_2",
            "roll_mean_4",
            "roll_std_4",
        ]

    # -----------------------------
    # Helpers
    # -----------------------------
    def _ensure_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        required = {"ds", "branch_id", "item_code", "y"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"history_df missing required columns: {sorted(missing)}")

        out = df.copy()
        out["ds"] = pd.to_datetime(out["ds"])
        out["y"] = out["y"].astype(float)
        return out

    def _fit_category_dtypes(self, df: pd.DataFrame) -> None:
        """Store the exact categories used during training."""
        for c in self.cat_cols:
            df[c] = df[c].astype("category")
            self._cat_dtypes[c] = df[c].dtype  # includes categories

    def _apply_category_dtypes(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply stored categorical dtypes to new data before predicting."""
        out = df.copy()
        for c in self.cat_cols:
            if c not in out.columns:
                continue
            if c in self._cat_dtypes:
                out[c] = out[c].astype(self._cat_dtypes[c])
            else:
                out[c] = out[c].astype("category")
        return out

    def _make_base_features(self, history_df: pd.DataFrame) -> pd.DataFrame:
        """
        Build per-row features from history using per-series lags/rolling stats.
        These features are aligned with time t (the row's ds).
        """
        df = self._ensure_columns(history_df)
        df = df.sort_values(["branch_id", "item_code", "ds"]).reset_index(drop=True)

        g = df.groupby(["branch_id", "item_code"], sort=False, observed=False)

        df["lag_1"] = g["y"].shift(1)
        df["lag_2"] = g["y"].shift(2)

        df["roll_mean_4"] = g["y"].transform(lambda s: s.shift(1).rolling(4).mean())
        df["roll_std_4"] = g["y"].transform(lambda s: s.shift(1).rolling(4).std(ddof=0))

        # Keep only rows with enough past data to define features
        df = df.dropna(subset=["lag_1", "lag_2", "roll_mean_4", "roll_std_4"]).copy()
        return df

    def _make_supervised_for_horizon(self, base_feat_df: pd.DataFrame, h: int) -> pd.DataFrame:
        """
        For a given horizon h, create a supervised dataset:
        X at time t -> y at time t+h

        This avoids recursive forecasting (no error compounding).
        """
        df = base_feat_df.copy()
        g = df.groupby(["branch_id", "item_code"], sort=False, observed=False)
        df["y_target"] = g["y"].shift(-h)

        # Drop rows that do not have future target
        df = df.dropna(subset=["y_target"]).copy()
        return df

    # -----------------------------
    # Public API
    # -----------------------------
    def fit(self, history_df: pd.DataFrame, *, max_horizon_weeks: Optional[int] = None) -> "GlobalLightGBMModel":
        """
        Train DIRECT multi-horizon models up to max_horizon_weeks.
        """
        if max_horizon_weeks is not None:
            self.max_horizon_weeks = int(max_horizon_weeks)

        base_feat = self._make_base_features(history_df)

        # Define + store categorical dtypes ONCE (same for all horizons)
        self._fit_category_dtypes(base_feat)

        self.models = {}
        for h in range(1, self.max_horizon_weeks + 1):
            sup = self._make_supervised_for_horizon(base_feat, h)
            if sup.empty:
                continue

            X = sup[self.feature_cols]
            y = sup["y_target"].values.astype(float)

            m = LGBMRegressor(
                n_estimators=600,
                learning_rate=0.04,
                num_leaves=63,
                min_child_samples=30,
                random_state=42,
                verbosity=-1,  # ✅ silences LightGBM warning/INFO spam
            )
            m.fit(X, y)
            self.models[h] = m

        if not self.models:
            raise RuntimeError(
                "No horizon models were trained. "
                "Check data length; you may not have enough history per series."
            )

        return self

    def predict_next_horizon(
        self,
        *,
        history_df: Optional[pd.DataFrame] = None,
        series_df: Optional[pd.DataFrame] = None,
        horizon_weeks: int = 4,
    ) -> GlobalForecastResult:
        """
        Predict next `horizon_weeks` for ALL series contained in the provided history.

        Accepts BOTH names:
          - history_df (preferred)
          - series_df (backward compatibility)
        """
        if history_df is None and series_df is None:
            raise ValueError("Provide history_df or series_df.")

        if not self.models:
            raise RuntimeError("Model is not trained. Call fit(history_df) first.")

        horizon_weeks = int(horizon_weeks)
        if horizon_weeks <= 0:
            raise ValueError("horizon_weeks must be >= 1")

        df_hist = history_df if history_df is not None else series_df
        df_hist = self._ensure_columns(df_hist)
        df_hist = df_hist.sort_values(["branch_id", "item_code", "ds"]).reset_index(drop=True)

        # Ensure categorical dtypes match training
        df_hist = self._apply_category_dtypes(df_hist)

        preds: list[dict] = []

        # Direct prediction per series (no recursion)
        for (b, item), g in df_hist.groupby(["branch_id", "item_code"], sort=False, observed=False):
            g = g.sort_values("ds")
            y_vals = g["y"].to_numpy(dtype=float)

            # Need enough history for lag2 + roll4 (at least 6 points is safe)
            if len(y_vals) < 6:
                continue

            last_ds = g["ds"].iloc[-1]

            # Build the "current state" features from the last observed window
            lag_1 = float(y_vals[-1])
            lag_2 = float(y_vals[-2])
            roll_window = y_vals[-4:]
            roll_mean_4 = float(np.mean(roll_window))
            roll_std_4 = float(np.std(roll_window, ddof=0))

            X0 = pd.DataFrame(
                [
                    {
                        "branch_id": b,
                        "item_code": item,
                        "lag_1": lag_1,
                        "lag_2": lag_2,
                        "roll_mean_4": roll_mean_4,
                        "roll_std_4": roll_std_4,
                    }
                ]
            )

            # Critical: categorical dtypes right before predict
            X0 = self._apply_category_dtypes(X0)

            for h in range(1, horizon_weeks + 1):
                m = self.models.get(h)
                if m is None:
                    continue

                yhat = float(m.predict(X0)[0])
                yhat = max(0.0, yhat)

                pred_ds = last_ds + pd.Timedelta(weeks=h)
                preds.append(
                    {
                        "ds": pred_ds,
                        "branch_id": b,
                        "item_code": item,
                        "yhat": yhat,
                        "horizon": h,
                    }
                )

        pred_df = pd.DataFrame(preds)
        if not pred_df.empty:
            pred_df = pred_df.sort_values(["branch_id", "item_code", "ds"]).reset_index(drop=True)

        return GlobalForecastResult(predictions=pred_df)
"""
LightGBM forecasting model wrapper (robust version).

Key improvements:
- Adds calendar features (week/month/quarter/year)
- Handles small data safely with relaxed LightGBM constraints
- Detects unusable feature matrices and falls back to a baseline
- Implements iterative forecasting for future weeks

This model is designed for Phase-1 forecasting comparisons vs Prophet.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, List

import numpy as np
import pandas as pd
import lightgbm as lgb


@dataclass
class LightGBMConfig:
    # Feature config
    lags: List[int] = (1, 2, 3, 4, 5, 6)
    rolling_windows: List[int] = (3, 6)

    # Model config
    n_estimators: int = 500
    learning_rate: float = 0.05
    max_depth: int = -1
    num_leaves: int = 31
    random_state: int = 42

    # Small-data robustness (important for per-SKU time series)
    min_child_samples: int = 20  # or keep 1 if you intentionally want 1
    min_data_in_bin: int = 1

    # Business rule
    clip_negative_preds: bool = True


class LightGBMModel:
    """
    LightGBM forecasting adapter.

    Contract:
    - fit(train_df): train_df contains ds, y
    - predict(future_df): future_df contains ds; returns ds, yhat

    Notes:
    - This is a single-series model. branch_id/item_code selection happens outside.
    - We store training history to support iterative forecasting.
    """

    def __init__(self, config: Optional[LightGBMConfig] = None) -> None:
        self.config = config or LightGBMConfig()
        self._model: Optional[lgb.LGBMRegressor] = None
        self._history: Optional[pd.DataFrame] = None
        self._is_fitted: bool = False

        # Fallback baseline if features are unusable
        self._fallback_mean: Optional[float] = None

    # -----------------------------
    # Feature engineering
    # -----------------------------
    def _add_calendar_features(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out["ds"] = pd.to_datetime(out["ds"])

        # ISO week features can help for weekly seasonality
        iso = out["ds"].dt.isocalendar()
        out["weekofyear"] = iso.week.astype(int)

        out["month"] = out["ds"].dt.month.astype(int)
        out["quarter"] = out["ds"].dt.quarter.astype(int)
        out["year"] = out["ds"].dt.year.astype(int)

        return out

    def _build_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Build supervised features from history.

        df must have ds, y (y may be predicted for iterative steps).
        """
        out = df.copy()
        out = self._add_calendar_features(out)

        # Lag features
        for lag in self.config.lags:
            out[f"lag_{lag}"] = out["y"].shift(lag)

        # Rolling statistics (shifted by 1 to avoid leakage)
        for win in self.config.rolling_windows:
            out[f"roll_mean_{win}"] = out["y"].shift(1).rolling(win).mean()

        return out

    def _validate_feature_matrix(self, X: pd.DataFrame) -> bool:
        """
        Returns True if X is usable, False otherwise.
        Unusable means: all NaN, or all constant after cleaning.
        """
        if X.empty:
            return False

        # Drop columns that are all NaN
        X2 = X.dropna(axis=1, how="all")
        if X2.empty:
            return False

        # Drop columns with zero variance (constant)
        nunique = X2.nunique(dropna=True)
        X3 = X2.loc[:, nunique > 1]
        if X3.empty:
            return False

        return True

    # -----------------------------
    # Model API
    # -----------------------------
    def fit(self, train_df: pd.DataFrame) -> None:
        required = {"ds", "y"}
        missing = required - set(train_df.columns)
        if missing:
            raise ValueError(f"train_df missing required columns: {missing}")

        df = train_df.copy().sort_values("ds").reset_index(drop=True)
        df["ds"] = pd.to_datetime(df["ds"])
        df["y"] = df["y"].astype(float)

        # Store history for iterative prediction
        self._history = df.copy()

        # Fallback baseline always available
        self._fallback_mean = float(df["y"].mean())

        feat_df = self._build_features(df)

        # Drop rows with NaN target features (due to lags/rolling)
        feat_df = feat_df.dropna().reset_index(drop=True)
        if feat_df.empty:
            # Not enough history for lags; fallback only
            self._model = None
            self._is_fitted = True
            return

        X = feat_df.drop(columns=["ds", "y"])
        y = feat_df["y"].astype(float)

        # Validate feature matrix
        if not self._validate_feature_matrix(X):
            # Feature matrix unusable → fallback only
            self._model = None
            self._is_fitted = True
            return

        self._model = lgb.LGBMRegressor(
            n_estimators=self.config.n_estimators,
            learning_rate=self.config.learning_rate,
            max_depth=self.config.max_depth,
            num_leaves=self.config.num_leaves,
            random_state=self.config.random_state,
            min_child_samples=self.config.min_child_samples,
            min_data_in_bin=self.config.min_data_in_bin,
        )

        self._model.fit(X, y)
        self._is_fitted = True

    def predict(self, future_df: pd.DataFrame) -> pd.DataFrame:
        if not self._is_fitted or self._history is None:
            raise RuntimeError("LightGBMModel must be fitted before predict()")

        if "ds" not in future_df.columns:
            raise ValueError("future_df must contain column: ds")

        future = future_df.copy()
        future["ds"] = pd.to_datetime(future["ds"])

        history = self._history.copy()
        preds = []

        for ds in future["ds"]:
            # If model is missing (fallback mode), predict mean
            if self._model is None:
                yhat = float(self._fallback_mean if self._fallback_mean is not None else 0.0)
            else:
                # Build features using the current history
                feat_hist = self._build_features(history)

                # Take the last row (features for the next prediction point)
                last_row = feat_hist.iloc[-1:].copy()

                X = last_row.drop(columns=["ds", "y"])

                # If features somehow degrade at inference time, fallback
                if not self._validate_feature_matrix(X):
                    yhat = float(self._fallback_mean if self._fallback_mean is not None else 0.0)
                else:
                    yhat = float(self._model.predict(X)[0])

            if self.config.clip_negative_preds:
                yhat = max(yhat, 0.0)

            preds.append({"ds": ds, "yhat": yhat})

            # Append prediction to history for iterative forecasting
            history = pd.concat(
                [history, pd.DataFrame([{"ds": ds, "y": yhat}])],
                ignore_index=True,
            )

        return pd.DataFrame(preds)
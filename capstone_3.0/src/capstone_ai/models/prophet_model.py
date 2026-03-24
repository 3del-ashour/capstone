"""
Prophet forecasting model wrapper.

Responsibility:
- Provide a clean adapter around Facebook Prophet
- Conform strictly to the ForecastModel interface
- Hide Prophet-specific details from pipelines

This is a baseline model for Phase-1.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import pandas as pd
from prophet import Prophet


@dataclass
class ProphetConfig:
    """
    Configuration container for Prophet.

    Kept explicit and minimal on purpose.
    """
    yearly_seasonality: bool = False
    weekly_seasonality: bool = True
    daily_seasonality: bool = False
    seasonality_mode: str = "additive"


class ProphetModel:
    """
    Prophet model adapter.

    Implements the ForecastModel protocol:
    - fit(train_df)
    - predict(future_df)
    """

    def __init__(self, config: Optional[ProphetConfig] = None) -> None:
        self.config = config or ProphetConfig()
        self._model: Optional[Prophet] = None
        self._is_fitted: bool = False

    def fit(self, train_df: pd.DataFrame) -> None:
        """
        Fit Prophet on training data.

        Parameters
        ----------
        train_df : pd.DataFrame
            Must contain columns: ds, y
        """
        required = {"ds", "y"}
        missing = required - set(train_df.columns)
        if missing:
            raise ValueError(f"train_df missing required columns: {missing}")

        df = train_df.copy()
        df["ds"] = pd.to_datetime(df["ds"])
        df["y"] = df["y"].astype(float)

        self._model = Prophet(
            yearly_seasonality=self.config.yearly_seasonality,
            weekly_seasonality=self.config.weekly_seasonality,
            daily_seasonality=self.config.daily_seasonality,
            seasonality_mode=self.config.seasonality_mode,
        )

        self._model.fit(df)
        self._is_fitted = True

    def predict(self, future_df: pd.DataFrame) -> pd.DataFrame:
        """
        Generate forecasts.

        Parameters
        ----------
        future_df : pd.DataFrame
            Must contain column: ds

        Returns
        -------
        pd.DataFrame
            Columns: ds, yhat
        """
        if not self._is_fitted or self._model is None:
            raise RuntimeError("ProphetModel must be fitted before calling predict()")

        if "ds" not in future_df.columns:
            raise ValueError("future_df must contain column: ds")

        df = future_df.copy()
        df["ds"] = pd.to_datetime(df["ds"])

        forecast = self._model.predict(df)

        return forecast[["ds", "yhat"]].copy()
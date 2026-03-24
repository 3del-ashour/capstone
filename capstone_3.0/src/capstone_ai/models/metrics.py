"""
Forecast evaluation metrics.

Responsibility:
- Provide model-agnostic error metrics for time-series forecasting
- Used by Prophet, LightGBM, and any future models
- Safe for sparse demand (many zeros)

All metrics operate on aligned y_true / y_pred arrays.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class MetricsResult:
    mae: float
    rmse: float
    wape: float
    n_obs: int


def _validate_inputs(y_true: np.ndarray, y_pred: np.ndarray) -> None:
    """
    Validate metric inputs defensively.
    """
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same shape")

    if y_true.ndim != 1:
        raise ValueError("y_true and y_pred must be 1-D arrays")

    if len(y_true) == 0:
        raise ValueError("Empty input arrays are not allowed")


def mean_absolute_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    _validate_inputs(y_true, y_pred)
    return float(np.mean(np.abs(y_true - y_pred)))


def root_mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    _validate_inputs(y_true, y_pred)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def weighted_absolute_percentage_error(
    y_true: np.ndarray, y_pred: np.ndarray
) -> float:
    """
    WAPE = sum(|y - y_hat|) / sum(|y|)

    More stable than MAPE for intermittent demand.
    """
    _validate_inputs(y_true, y_pred)

    denom = np.sum(np.abs(y_true))
    if denom == 0:
        return 0.0

    return float(np.sum(np.abs(y_true - y_pred)) / denom)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> MetricsResult:
    """
    Compute all standard metrics in one call.

    Returns
    -------
    MetricsResult
        Immutable metrics container
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    return MetricsResult(
        mae=mean_absolute_error(y_true, y_pred),
        rmse=root_mean_squared_error(y_true, y_pred),
        wape=weighted_absolute_percentage_error(y_true, y_pred),
        n_obs=len(y_true),
    )
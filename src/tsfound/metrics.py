"""Forecast evaluation metrics: MASE, sMAPE, pinball loss and approximate CRPS."""

from __future__ import annotations

import numpy as np
import torch


def seasonal_naive_scale(train_values: np.ndarray, seasonality: int) -> float:
    """Compute the in-sample seasonal-naive MAE scale used by MASE."""

    if seasonality <= 0:
        raise ValueError("seasonality must be positive")
    if len(train_values) <= seasonality:
        raise ValueError("training series is shorter than the seasonal period")
    scale = float(np.mean(np.abs(train_values[seasonality:] - train_values[:-seasonality])))
    if not np.isfinite(scale) or scale == 0.0:
        differences = np.diff(train_values)
        scale = float(np.mean(np.abs(differences))) if len(differences) else 1.0
    return scale if scale > 0.0 else 1.0


def mase(y_true: np.ndarray, y_pred: np.ndarray, scale: float) -> float:
    """Mean absolute scaled error for equally shaped forecast arrays."""

    if scale <= 0 or not np.isfinite(scale):
        raise ValueError("MASE scale must be positive and finite")
    return float(np.mean(np.abs(y_true - y_pred)) / scale)


def smape(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-8) -> float:
    """Symmetric mean absolute percentage error, returned in percent."""

    numerator = 2.0 * np.abs(y_true - y_pred)
    denominator = np.abs(y_true) + np.abs(y_pred) + eps
    return float(np.mean(numerator / denominator) * 100.0)


def pinball_loss_torch(pred: torch.Tensor, target: torch.Tensor, quantiles: tuple[float, ...]) -> torch.Tensor:
    """Mean pinball loss for predictions shaped ``(..., n_quantiles)``."""

    if pred.shape[-1] != len(quantiles):
        raise ValueError("prediction final dimension must equal number of quantiles")
    losses: list[torch.Tensor] = []
    for index, quantile in enumerate(quantiles):
        error = target - pred[..., index]
        losses.append(torch.maximum(quantile * error, (quantile - 1.0) * error))
    return torch.stack(losses, dim=0).mean()


def approximate_crps_from_quantiles(
    y_true: np.ndarray,
    quantile_pred: np.ndarray,
    quantiles: tuple[float, ...],
    integration_points: int = 25,
) -> float:
    """Approximate CRPS by interpolating a sparse predictive quantile function.

    This is a measured diagnostic, not an exact CRPS for a fully specified
    continuous distribution. Quantiles are linearly interpolated inside the
    predicted range and held constant outside it; pinball loss is averaged over
    evenly spaced probability levels and multiplied by two.
    """

    if quantile_pred.shape[:-1] != y_true.shape:
        raise ValueError("quantile predictions must match y_true plus a final quantile axis")
    if quantile_pred.shape[-1] != len(quantiles):
        raise ValueError("wrong number of quantile outputs")
    qs = np.asarray(quantiles, dtype=np.float64)
    if np.any(np.diff(qs) <= 0):
        raise ValueError("quantiles must be strictly increasing")
    taus = np.linspace(0.02, 0.98, integration_points)
    flat_y = y_true.reshape(-1).astype(np.float64)
    flat_q = quantile_pred.reshape(-1, len(qs)).astype(np.float64)
    dense_predictions = np.empty((flat_q.shape[0], len(taus)), dtype=np.float64)

    for column, tau in enumerate(taus):
        if tau <= qs[0]:
            dense_predictions[:, column] = flat_q[:, 0]
        elif tau >= qs[-1]:
            dense_predictions[:, column] = flat_q[:, -1]
        else:
            upper = int(np.searchsorted(qs, tau, side="right"))
            lower = upper - 1
            weight = (tau - qs[lower]) / (qs[upper] - qs[lower])
            dense_predictions[:, column] = (
                (1.0 - weight) * flat_q[:, lower] + weight * flat_q[:, upper]
            )

    pinball_values = np.empty_like(dense_predictions)
    for column, tau in enumerate(taus):
        error = flat_y - dense_predictions[:, column]
        pinball_values[:, column] = np.maximum(tau * error, (tau - 1.0) * error)
    return float(np.mean(2.0 * np.mean(pinball_values, axis=1)))

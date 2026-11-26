"""Domain-level forecast evaluation utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import SplitConfig
from .metrics import approximate_crps_from_quantiles, mase, seasonal_naive_scale, smape
from .types import DomainDataset, SeriesRecord, SeriesWindows
from .windows import split_bounds


def train_values_by_series(
    dataset: DomainDataset, split: SplitConfig
) -> dict[str, np.ndarray]:
    """Return the training portion of every series for MASE scaling."""

    output: dict[str, np.ndarray] = {}
    for record in dataset.series:
        train_end, _ = split_bounds(len(record.values), split)
        output[record.series_id] = record.values[:train_end]
    return output


def _point_metrics_by_series(
    windows: dict[str, SeriesWindows],
    predictions: dict[str, np.ndarray],
    train_values: dict[str, np.ndarray],
    horizons: tuple[int, ...],
    seasonality: int,
) -> dict[str, dict[str, dict[str, float]]]:
    per_series: dict[str, dict[str, dict[str, float]]] = {}
    for series_id, series_windows in windows.items():
        if series_id not in predictions:
            raise KeyError(f"missing predictions for {series_id}")
        prediction = predictions[series_id]
        if prediction.shape != series_windows.y.shape:
            raise ValueError(
                f"{series_id}: prediction shape {prediction.shape} != target shape {series_windows.y.shape}"
            )
        scale = seasonal_naive_scale(train_values[series_id], seasonality)
        horizon_metrics: dict[str, dict[str, float]] = {}
        for horizon in horizons:
            truth = series_windows.y[:, :horizon]
            pred = prediction[:, :horizon]
            horizon_metrics[str(horizon)] = {
                "mase": mase(truth, pred, scale),
                "smape": smape(truth, pred),
                "scale": float(scale),
            }
        per_series[series_id] = horizon_metrics
    return per_series


def _aggregate_per_series(
    per_series: dict[str, dict[str, dict[str, float]]],
    horizons: tuple[int, ...],
) -> dict[str, object]:
    aggregate: dict[str, dict[str, float]] = {}
    for horizon in horizons:
        key = str(horizon)
        aggregate[key] = {
            metric: float(np.mean([values[key][metric] for values in per_series.values()]))
            for metric in ("mase", "smape")
        }
    all_mase = [values[key]["mase"] for values in per_series.values() for key in aggregate]
    all_smape = [values[key]["smape"] for values in per_series.values() for key in aggregate]
    return {
        "horizons": aggregate,
        "mean_mase": float(np.mean(all_mase)),
        "mean_smape": float(np.mean(all_smape)),
        "per_series": per_series,
    }


def evaluate_point_predictions(
    windows: dict[str, SeriesWindows],
    predictions: dict[str, np.ndarray],
    train_values: dict[str, np.ndarray],
    horizons: tuple[int, ...],
    seasonality: int,
) -> dict[str, object]:
    """Evaluate point forecasts with macro-averaged per-series MASE/sMAPE."""

    per_series = _point_metrics_by_series(windows, predictions, train_values, horizons, seasonality)
    return _aggregate_per_series(per_series, horizons)


def evaluate_quantile_predictions(
    windows: dict[str, SeriesWindows],
    predictions: dict[str, np.ndarray],
    train_values: dict[str, np.ndarray],
    horizons: tuple[int, ...],
    seasonality: int,
    quantiles: tuple[float, ...],
) -> dict[str, object]:
    """Evaluate quantile forecasts, using the median for point metrics."""

    median_index = min(
        range(len(quantiles)), key=lambda index: abs(quantiles[index] - 0.5)
    )
    median_predictions = {
        series_id: values[..., median_index] for series_id, values in predictions.items()
    }
    result = evaluate_point_predictions(
        windows, median_predictions, train_values, horizons, seasonality
    )
    crps_by_series: dict[str, dict[str, float]] = {}
    for series_id, series_windows in windows.items():
        horizon_crps: dict[str, float] = {}
        for horizon in horizons:
            horizon_crps[str(horizon)] = approximate_crps_from_quantiles(
                series_windows.y[:, :horizon],
                predictions[series_id][:, :horizon, :],
                quantiles,
            )
        crps_by_series[series_id] = horizon_crps
    result["crps_quantile_approx"] = {
        str(horizon): float(np.mean([values[str(horizon)] for values in crps_by_series.values()]))
        for horizon in horizons
    }
    result["mean_crps_quantile_approx"] = float(
        np.mean(list(result["crps_quantile_approx"].values()))
    )
    result["crps_per_series"] = crps_by_series
    return result


def extract_example_forecast(
    record: SeriesRecord,
    windows: SeriesWindows,
    quantile_predictions: np.ndarray,
    quantiles: tuple[float, ...],
    history_points: int = 48,
    forecast_points: int = 48,
) -> dict[str, object]:
    """Extract one deterministic example forecast for dashboard panel (e)."""

    if len(windows.x) == 0:
        raise ValueError("no windows available for example forecast")
    index = len(windows.x) // 2
    forecast_points = min(forecast_points, windows.y.shape[1])
    history = windows.x[index, -history_points:]
    truth = windows.y[index, :forecast_points]
    prediction = quantile_predictions[index, :forecast_points, :]
    median_index = min(range(len(quantiles)), key=lambda i: abs(quantiles[i] - 0.5))
    lower_index = int(np.argmin(np.asarray(quantiles)))
    upper_index = int(np.argmax(np.asarray(quantiles)))
    target_start = int(windows.target_starts[index])
    timestamp = pd.Timestamp(record.timestamps[target_start]).isoformat()
    return {
        "domain": record.domain,
        "series_id": record.series_id,
        "units": record.units,
        "target_start_index": target_start,
        "target_start_timestamp": timestamp,
        "history_x": np.arange(history_points, dtype=np.int64),
        "history": history.astype(np.float32),
        "forecast_x": np.arange(history_points, history_points + forecast_points, dtype=np.int64),
        "truth": truth.astype(np.float32),
        "median": prediction[:, median_index].astype(np.float32),
        "lower": prediction[:, lower_index].astype(np.float32),
        "upper": prediction[:, upper_index].astype(np.float32),
    }

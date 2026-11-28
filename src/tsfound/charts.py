"""Build the six-panel chart_data.json artifact required by the shared contract."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from .config import DOMAIN_LABELS, DOMAIN_ORDER, HORIZONS


def round_sig(value: Any, digits: int = 4) -> Any:
    """Round floats recursively to a fixed number of significant digits."""

    if isinstance(value, np.ndarray):
        return round_sig(value.tolist(), digits)
    if isinstance(value, (list, tuple)):
        return [round_sig(item, digits) for item in value]
    if isinstance(value, dict):
        return {key: round_sig(item, digits) for key, item in value.items()}
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        if not np.isfinite(value):
            raise ValueError("chart data cannot contain non-finite values")
        return float(f"{float(value):.{digits}g}")
    return value


def _short_domains() -> list[str]:
    return [DOMAIN_LABELS[domain] for domain in DOMAIN_ORDER]


def build_chart_data(
    zero_shot_bars: dict[str, list[float]],
    transfer_matrix: list[list[float]],
    horizon_curves: dict[str, list[float]],
    pretraining_history: list[dict[str, float]],
    example_forecast: dict[str, object],
    scaling_curve: list[float],
) -> dict[str, object]:
    """Assemble measured values into the exact six dashboard panels."""

    steps = [entry["step"] for entry in pretraining_history]
    train_loss = [entry["train_loss"] for entry in pretraining_history]
    validation_loss = [entry["validation_loss"] for entry in pretraining_history]
    lower_name = "q10"
    upper_name = "q90"
    data: dict[str, object] = {
        "project": "timeseries-foundation",
        "title": "Time-Series Foundation Model",
        "generated_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "panels": [
            {
                "kind": "bar",
                "title": "(a) Zero-shot MASE by held-out domain",
                "x_label": "Held-out domain",
                "y_label": "Mean MASE across 24/48/96-step horizons",
                "groups": _short_domains(),
                "series": [
                    {"name": name, "values": values}
                    for name, values in zero_shot_bars.items()
                ],
            },
            {
                "kind": "heatmap",
                "title": "(b) Single-domain transfer matrix",
                "x_label": "Test domain",
                "y_label": "Training domain",
                "x_labels": _short_domains(),
                "y_labels": _short_domains(),
                "matrix": transfer_matrix,
                "value_format": ".2f",
            },
            {
                "kind": "line",
                "title": "(c) MASE vs forecast horizon",
                "x_label": "Forecast horizon (time steps)",
                "y_label": "Macro-averaged MASE",
                "series": [
                    {"name": name, "x": list(HORIZONS), "y": values}
                    for name, values in horizon_curves.items()
                ],
            },
            {
                "kind": "line",
                "title": "(d) All-domain pretraining loss",
                "x_label": "Optimizer step",
                "y_label": "Pinball loss (normalized)",
                "series": [
                    {"name": "train", "x": steps, "y": train_loss},
                    {
                        "name": "validation",
                        "x": steps,
                        "y": validation_loss,
                        "annotate_extrema": True,
                    },
                ],
            },
            {
                "kind": "line",
                "title": "(e) Zero-shot forecast example",
                "x_label": "Time step in selected window",
                "y_label": str(example_forecast.get("units", "original units")),
                "series": [
                    {
                        "name": "history",
                        "x": example_forecast["history_x"],
                        "y": example_forecast["history"],
                    },
                    {
                        "name": "ground truth",
                        "x": example_forecast["forecast_x"],
                        "y": example_forecast["truth"],
                    },
                    {
                        "name": "median prediction",
                        "x": example_forecast["forecast_x"],
                        "y": example_forecast["median"],
                    },
                    {
                        "name": lower_name,
                        "x": example_forecast["forecast_x"],
                        "y": example_forecast["lower"],
                        "dashed": True,
                    },
                    {
                        "name": upper_name,
                        "x": example_forecast["forecast_x"],
                        "y": example_forecast["upper"],
                        "dashed": True,
                    },
                ],
            },
            {
                "kind": "line",
                "title": "(f) Zero-shot transfer scaling",
                "x_label": "Number of pretraining domains (target: energy)",
                "y_label": "Mean zero-shot MASE",
                "series": [
                    {
                        "name": "held-out energy",
                        "x": [1, 2, 3],
                        "y": scaling_curve,
                        "annotate_extrema": True,
                    }
                ],
            },
        ],
    }
    return round_sig(data)


def write_chart_data(data: dict[str, object], path: Path) -> None:
    """Write chart data with stable formatting."""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=False), encoding="utf-8")

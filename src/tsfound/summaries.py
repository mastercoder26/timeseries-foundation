"""Small aggregation helpers for experiment result tables."""

from __future__ import annotations

import numpy as np

from .config import DOMAIN_ORDER, HORIZONS


def mean_across_domains(
    evaluations: dict[str, dict[str, object]], model_key: str, metric: str = "mean_mase"
) -> float:
    """Macro-average one metric across the four canonical domains."""

    return float(np.mean([evaluations[model_key][domain][metric] for domain in DOMAIN_ORDER]))


def horizon_curve(evaluations: dict[str, dict[str, object]], model_key: str) -> list[float]:
    """Return cross-domain mean MASE at each configured forecast horizon."""

    return [
        float(
            np.mean(
                [
                    evaluations[model_key][domain]["horizons"][str(horizon)]["mase"]
                    for domain in DOMAIN_ORDER
                ]
            )
        )
        for horizon in HORIZONS
    ]

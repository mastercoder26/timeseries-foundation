"""Frozen configuration objects for the time-series foundation experiment."""

from __future__ import annotations

from dataclasses import dataclass

DOMAIN_ORDER: tuple[str, ...] = ("economic", "energy", "environmental", "transportation")
DOMAIN_LABELS: dict[str, str] = {
    "economic": "Economic",
    "energy": "Energy",
    "environmental": "Environmental",
    "transportation": "Transport",
}

# Seasonality is measured in time steps at each domain's modeled frequency.
SEASONAL_PERIODS: dict[str, int] = {
    "economic": 5,  # business week
    "energy": 24,  # daily cycle in hourly data
    "environmental": 24,  # daily cycle in hourly data
    "transportation": 168,  # weekly cycle in hourly traffic
}

FREQUENCIES: dict[str, str] = {
    "economic": "business-daily",
    "energy": "hourly",
    "environmental": "hourly (resampled from 10-minute)",
    "transportation": "hourly (2016-2018 continuous segment)",
}

HORIZONS: tuple[int, ...] = (24, 48, 96)
QUANTILES: tuple[float, ...] = (0.1, 0.5, 0.9)


@dataclass(frozen=True)
class ModelConfig:
    """Architecture for the channel-independent PatchTST-style model."""

    input_len: int = 192
    horizon: int = 96
    patch_len: int = 16
    patch_stride: int = 8
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    d_ff: int = 128
    dropout: float = 0.1
    quantiles: tuple[float, ...] = QUANTILES


@dataclass(frozen=True)
class TrainingConfig:
    """Optimization and subsampling budget."""

    seed: int = 42
    batch_size: int = 192
    epochs: int = 50
    linear_epochs: int = 50
    patience: int = 10
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    max_train_windows_per_series: int = 1500
    max_val_windows_per_series: int = 192
    max_test_windows_per_series: int = 256
    device: str = "auto"


@dataclass(frozen=True)
class SplitConfig:
    """Chronological split fractions."""

    train_fraction: float = 0.70
    validation_fraction: float = 0.15


def full_config() -> tuple[ModelConfig, TrainingConfig]:
    """Return the full experiment configuration."""

    return ModelConfig(), TrainingConfig()


def quick_config() -> tuple[ModelConfig, TrainingConfig]:
    """Return a small configuration intended to finish in under three minutes."""

    model = ModelConfig(d_model=32, n_heads=4, n_layers=1, d_ff=64, dropout=0.05)
    training = TrainingConfig(
        batch_size=64,
        epochs=1,
        linear_epochs=2,
        max_train_windows_per_series=48,
        max_val_windows_per_series=16,
        max_test_windows_per_series=24,
    )
    return model, training

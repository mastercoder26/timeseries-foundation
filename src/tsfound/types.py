"""Shared immutable data structures."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SeriesRecord:
    """One cleaned univariate time series."""

    domain: str
    series_id: str
    values: np.ndarray
    timestamps: np.ndarray
    frequency: str
    units: str
    source_key: str

    def __post_init__(self) -> None:
        if self.values.ndim != 1:
            raise ValueError(f"{self.series_id}: values must be one-dimensional")
        if len(self.values) != len(self.timestamps):
            raise ValueError(f"{self.series_id}: values/timestamps length mismatch")
        if len(self.values) < 16:
            raise ValueError(f"{self.series_id}: series is too short")


@dataclass(frozen=True)
class DomainDataset:
    """All series belonging to one domain."""

    domain: str
    frequency: str
    series: tuple[SeriesRecord, ...]


@dataclass(frozen=True)
class SeriesWindows:
    """Input/target windows for one series and one chronological split."""

    domain: str
    series_id: str
    x: np.ndarray
    y: np.ndarray
    target_starts: np.ndarray

    def __post_init__(self) -> None:
        if self.x.ndim != 2 or self.y.ndim != 2:
            raise ValueError("x and y must be rank-2 window arrays")
        if len(self.x) != len(self.y) or len(self.x) != len(self.target_starts):
            raise ValueError("window array lengths do not match")


@dataclass(frozen=True)
class DatasetBundle:
    """Cleaned series and pre-generated train/validation/test windows."""

    domains: dict[str, DomainDataset]
    train: dict[str, dict[str, SeriesWindows]]
    validation: dict[str, dict[str, SeriesWindows]]
    test: dict[str, dict[str, SeriesWindows]]

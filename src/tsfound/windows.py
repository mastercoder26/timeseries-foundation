"""Chronological splitting and sliding-window construction."""

from __future__ import annotations

import numpy as np

from .config import SplitConfig
from .types import DatasetBundle, DomainDataset, SeriesWindows


def split_bounds(length: int, split: SplitConfig) -> tuple[int, int]:
    """Return chronological train-end and validation-end indices."""

    train_end = int(length * split.train_fraction)
    validation_end = int(length * (split.train_fraction + split.validation_fraction))
    if not 0 < train_end < validation_end < length:
        raise ValueError(f"invalid split bounds for length {length}")
    return train_end, validation_end


def _thin_indices(indices: np.ndarray, max_windows: int | None) -> np.ndarray:
    """Select one deterministic, phase-diverse window from each time bin.

    Purely even spacing can alias the daily period when the spacing is close to
    24 hours. Golden-ratio offsets keep the sample stratified over time while
    varying the within-bin phase deterministically.
    """

    if max_windows is None or len(indices) <= max_windows:
        return indices
    edges = np.linspace(0, len(indices), max_windows + 1)
    golden_fraction = (np.sqrt(5.0) - 1.0) / 2.0
    positions: list[int] = []
    for bin_index in range(max_windows):
        left = int(np.floor(edges[bin_index]))
        right = int(np.floor(edges[bin_index + 1]))
        if right <= left:
            positions.append(min(left, len(indices) - 1))
            continue
        offset = ((bin_index + 1) * golden_fraction) % 1.0
        positions.append(min(left + int(offset * (right - left)), len(indices) - 1))
    return indices[np.asarray(positions, dtype=np.int64)]


def make_windows(
    values: np.ndarray,
    domain: str,
    series_id: str,
    input_len: int,
    horizon: int,
    target_start: int,
    target_end: int,
    stride: int = 1,
    max_windows: int | None = None,
) -> SeriesWindows:
    """Create windows whose targets lie inside a half-open time interval.

    ``target_start`` and ``target_end`` refer to the first target index and the
    end of the target interval. Evaluation windows may use history from the
    preceding split, mirroring how a forecaster is used in deployment, but no
    target may cross the interval boundary.
    """

    if input_len <= 0 or horizon <= 0:
        raise ValueError("input_len and horizon must be positive")
    first = max(target_start, input_len)
    last = min(target_end, len(values)) - horizon
    if last < first:
        raise ValueError(
            f"{domain}/{series_id}: no complete windows in [{target_start}, {target_end})"
        )
    starts = np.arange(first, last + 1, stride, dtype=np.int64)
    starts = _thin_indices(starts, max_windows)
    x = np.stack([values[start - input_len : start] for start in starts]).astype(np.float32)
    y = np.stack([values[start : start + horizon] for start in starts]).astype(np.float32)
    return SeriesWindows(domain, series_id, x, y, starts)


def windows_for_split(
    dataset: DomainDataset,
    split_name: str,
    input_len: int,
    horizon: int,
    split: SplitConfig,
    max_windows_per_series: int,
) -> dict[str, SeriesWindows]:
    """Create train, validation or test windows for every series in a domain."""

    output: dict[str, SeriesWindows] = {}
    for record in dataset.series:
        train_end, validation_end = split_bounds(len(record.values), split)
        if split_name == "train":
            target_start, target_end = input_len, train_end
        elif split_name == "validation":
            target_start, target_end = train_end, validation_end
        elif split_name == "test":
            target_start, target_end = validation_end, len(record.values)
        else:
            raise ValueError(f"unknown split {split_name!r}")
        output[record.series_id] = make_windows(
            record.values,
            dataset.domain,
            record.series_id,
            input_len,
            horizon,
            target_start,
            target_end,
            stride=1,
            max_windows=max_windows_per_series,
        )
    return output


def build_dataset_bundle(
    datasets: dict[str, DomainDataset],
    input_len: int,
    horizon: int,
    split: SplitConfig,
    max_train_windows_per_series: int,
    max_val_windows_per_series: int,
    max_test_windows_per_series: int,
) -> DatasetBundle:
    """Pre-generate all chronological windows used by the experiment."""

    train: dict[str, dict[str, SeriesWindows]] = {}
    validation: dict[str, dict[str, SeriesWindows]] = {}
    test: dict[str, dict[str, SeriesWindows]] = {}
    for domain, dataset in datasets.items():
        train[domain] = windows_for_split(
            dataset, "train", input_len, horizon, split, max_train_windows_per_series
        )
        validation[domain] = windows_for_split(
            dataset, "validation", input_len, horizon, split, max_val_windows_per_series
        )
        test[domain] = windows_for_split(
            dataset, "test", input_len, horizon, split, max_test_windows_per_series
        )
    return DatasetBundle(datasets, train, validation, test)


def concatenate_windows(window_map: dict[str, SeriesWindows]) -> tuple[np.ndarray, np.ndarray]:
    """Concatenate per-series windows into channel-independent training arrays."""

    xs = [windows.x for windows in window_map.values()]
    ys = [windows.y for windows in window_map.values()]
    if not xs:
        raise ValueError("cannot concatenate an empty window map")
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)


def concatenate_domains(
    windows_by_domain: dict[str, dict[str, SeriesWindows]], domains: tuple[str, ...] | list[str]
) -> tuple[np.ndarray, np.ndarray]:
    """Concatenate training windows for an ordered subset of domains."""

    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    for domain in domains:
        x_domain, y_domain = concatenate_windows(windows_by_domain[domain])
        xs.append(x_domain)
        ys.append(y_domain)
    if not xs:
        raise ValueError("at least one domain is required")
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)


def window_count_summary(bundle: DatasetBundle) -> dict[str, dict[str, int]]:
    """Count generated windows by split and domain."""

    summary: dict[str, dict[str, int]] = {}
    for split_name, split_map in (
        ("train", bundle.train),
        ("validation", bundle.validation),
        ("test", bundle.test),
    ):
        summary[split_name] = {
            domain: int(sum(len(w.x) for w in series_map.values()))
            for domain, series_map in split_map.items()
        }
    return summary

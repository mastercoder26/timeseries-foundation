"""Tests for chronological window boundaries and deterministic subsampling."""

import numpy as np

from tsfound.windows import make_windows


def test_window_targets_stay_inside_requested_interval() -> None:
    values = np.arange(1000, dtype=np.float32)
    windows = make_windows(
        values,
        domain="synthetic",
        series_id="x",
        input_len=192,
        horizon=96,
        target_start=200,
        target_end=600,
        max_windows=25,
    )
    assert len(windows.x) == 25
    assert np.all(windows.target_starts >= 200)
    assert np.all(windows.target_starts + 96 <= 600)
    assert windows.x.shape == (25, 192)
    assert windows.y.shape == (25, 96)


def test_window_subsampling_is_deterministic_and_ordered() -> None:
    values = np.arange(1000, dtype=np.float32)
    args = dict(
        domain="synthetic",
        series_id="x",
        input_len=192,
        horizon=96,
        target_start=192,
        target_end=900,
        max_windows=32,
    )
    first = make_windows(values, **args)
    second = make_windows(values, **args)
    assert np.array_equal(first.target_starts, second.target_starts)
    assert np.all(np.diff(first.target_starts) >= 0)
    assert len(np.unique(first.target_starts)) >= 30

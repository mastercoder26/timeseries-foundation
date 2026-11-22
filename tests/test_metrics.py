"""Hand-checked metric and seasonal-naive baseline tests."""

import numpy as np
import pytest

from tsfound.baselines import seasonal_naive_forecast
from tsfound.metrics import mase, seasonal_naive_scale, smape


def test_mase_against_hand_computed_value() -> None:
    y_true = np.array([1.0, 2.0, 4.0])
    y_pred = np.array([1.0, 3.0, 2.0])
    # Absolute errors are [0, 1, 2], mean 1; dividing by scale 2 gives 0.5.
    assert mase(y_true, y_pred, scale=2.0) == pytest.approx(0.5)


def test_smape_against_hand_computed_value() -> None:
    y_true = np.array([1.0, 2.0, 4.0])
    y_pred = np.array([1.0, 3.0, 2.0])
    # Percent contributions: 0, 2/5 * 100, 4/6 * 100.
    expected = (0.0 + 40.0 + 66.6666667) / 3.0
    assert smape(y_true, y_pred) == pytest.approx(expected, rel=1e-6)


def test_mase_seasonal_scale_hand_computed() -> None:
    train = np.array([1.0, 2.0, 4.0, 8.0, 16.0])
    # Season-2 differences: [4-1, 8-2, 16-4] = [3, 6, 12], mean 7.
    assert seasonal_naive_scale(train, seasonality=2) == pytest.approx(7.0)


def test_seasonal_naive_repeats_final_cycle_correctly() -> None:
    context = np.array([[0.0, 1.0, 2.0, 3.0, 4.0, 5.0]])
    forecast = seasonal_naive_forecast(context, horizon=5, seasonality=2)
    assert np.allclose(forecast, np.array([[4.0, 5.0, 4.0, 5.0, 4.0]]))

"""Tests for chart-data normalization."""

from tsfound.charts import round_sig


def test_round_sig_preserves_booleans() -> None:
    assert round_sig({"flag": True, "other": False}) == {"flag": True, "other": False}


def test_round_sig_four_significant_digits() -> None:
    assert round_sig(1.234567) == 1.235
    assert round_sig(123456.0) == 123500.0

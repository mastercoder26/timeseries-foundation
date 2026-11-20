"""Tests for reversible per-window instance normalization."""

import torch

from tsfound.normalization import denormalize, instance_stats, normalize


def test_instance_normalization_inverse_restores_input() -> None:
    x = torch.tensor([[1.0, 3.0, 5.0, 9.0], [10.0, 10.0, 10.0, 10.0]])
    mean, std = instance_stats(x)
    normalized = normalize(x, mean, std)
    reconstructed = denormalize(normalized, mean, std)
    assert torch.allclose(reconstructed, x, atol=1e-5)


def test_instance_statistics_are_row_independent() -> None:
    x = torch.tensor([[1.0, 2.0, 3.0], [100.0, 200.0, 300.0]])
    mean, std = instance_stats(x)
    assert torch.allclose(mean.squeeze(1), torch.tensor([2.0, 200.0]))
    normalized = normalize(x, mean, std)
    assert torch.allclose(normalized[0], normalized[1], atol=1e-5)

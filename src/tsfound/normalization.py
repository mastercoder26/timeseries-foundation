"""Per-window reversible instance normalization (RevIN)."""

from __future__ import annotations

import torch


def instance_stats(x: torch.Tensor, eps: float = 1e-5) -> tuple[torch.Tensor, torch.Tensor]:
    """Return per-row mean and standard deviation for ``x`` shaped ``(batch, length)``."""

    if x.ndim != 2:
        raise ValueError(f"expected rank-2 input, got shape {tuple(x.shape)}")
    mean = x.mean(dim=1, keepdim=True)
    std = torch.sqrt(x.var(dim=1, keepdim=True, unbiased=False) + eps)
    return mean, std


def normalize(x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    """Normalize a sequence or forecast using per-instance statistics."""

    return (x - mean) / std


def denormalize(x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    """Invert :func:`normalize` using the same statistics."""

    return x * std + mean

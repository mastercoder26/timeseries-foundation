"""Classical and linear forecasting baselines."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .normalization import denormalize, instance_stats, normalize


def seasonal_naive_forecast(context: np.ndarray, horizon: int, seasonality: int) -> np.ndarray:
    """Repeat the final observed seasonal cycle over the forecast horizon.

    ``context`` is shaped ``(n_windows, input_length)`` and the result is
    ``(n_windows, horizon)``. If the horizon is not a multiple of the seasonal
    period, the final partial cycle is truncated.
    """

    if context.ndim != 2:
        raise ValueError("context must be a rank-2 array")
    if seasonality <= 0 or seasonality > context.shape[1]:
        raise ValueError("seasonality must be positive and no longer than the context")
    final_cycle = context[:, -seasonality:]
    repeats = int(np.ceil(horizon / seasonality))
    return np.tile(final_cycle, (1, repeats))[:, :horizon].astype(np.float32)


def moving_average(x: torch.Tensor, kernel_size: int) -> torch.Tensor:
    """Centered moving average with replicated endpoints for ``(batch, length)``."""

    if kernel_size % 2 != 1:
        raise ValueError("moving-average kernel_size must be odd")
    pad = (kernel_size - 1) // 2
    front = x[:, :1].expand(-1, pad)
    back = x[:, -1:].expand(-1, pad)
    padded = torch.cat((front, x, back), dim=1).unsqueeze(1)
    averaged = torch.nn.functional.avg_pool1d(padded, kernel_size=kernel_size, stride=1)
    return averaged.squeeze(1)


class DLinearModel(nn.Module):
    """DLinear-style decomposition baseline for one domain.

    A shared linear layer is applied to channel-independent normalized rows.
    The model predicts a point forecast in normalized space and inverts RevIN
    statistics in :meth:`forward`.
    """

    def __init__(self, input_len: int, horizon: int, kernel_size: int = 25) -> None:
        super().__init__()
        self.input_len = input_len
        self.horizon = horizon
        self.kernel_size = kernel_size
        self.seasonal_linear = nn.Linear(input_len, horizon)
        self.trend_linear = nn.Linear(input_len, horizon)

    def forward_normalized(self, x_normalized: torch.Tensor) -> torch.Tensor:
        """Return a normalized-space point forecast."""

        trend = moving_average(x_normalized, self.kernel_size)
        seasonal = x_normalized - trend
        return self.seasonal_linear(seasonal) + self.trend_linear(trend)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return a point forecast in original input units."""

        mean, std = instance_stats(x)
        x_normalized = normalize(x, mean, std)
        normalized_prediction = self.forward_normalized(x_normalized)
        return denormalize(normalized_prediction, mean, std)

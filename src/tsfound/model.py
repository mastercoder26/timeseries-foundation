"""PatchTST-style channel-independent transformer with quantile outputs."""

from __future__ import annotations

import torch
from torch import nn

from .config import ModelConfig
from .normalization import denormalize, instance_stats, normalize
from .patching import patch_count, patchify


class PatchTSTModel(nn.Module):
    """Small channel-independent patch transformer.

    Each univariate window is one batch row. RevIN statistics are computed only
    from that row's context, so no information is shared across channels beyond
    shared model weights. The head predicts ordered quantiles by learning a
    median plus positive lower/upper deviations in normalized space.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.n_patches = patch_count(config.input_len, config.patch_len, config.patch_stride)
        self.patch_projection = nn.Linear(config.patch_len, config.d_model)
        self.position_embedding = nn.Parameter(torch.zeros(1, self.n_patches, config.d_model))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=config.n_heads,
            dim_feedforward=config.d_ff,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=config.n_layers,
            enable_nested_tensor=False,
        )
        self.final_norm = nn.LayerNorm(config.d_model)
        self.head = nn.Linear(
            self.n_patches * config.d_model,
            config.horizon * len(config.quantiles),
        )
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn.init.trunc_normal_(self.position_embedding, std=0.02)
        nn.init.trunc_normal_(self.head.weight, std=0.02)
        with torch.no_grad():
            self.head.bias.zero_()
            n_quantiles = len(self.config.quantiles)
            bias = self.head.bias.view(self.config.horizon, n_quantiles)
            bias[:, 0] = -2.0
            bias[:, 2] = -2.0

    def forward_normalized(self, x_normalized: torch.Tensor) -> torch.Tensor:
        """Forecast normalized quantiles from an already normalized context."""

        patches = patchify(
            x_normalized,
            self.config.patch_len,
            self.config.patch_stride,
        )
        tokens = self.patch_projection(patches) + self.position_embedding
        encoded = self.encoder(tokens)
        flattened = self.final_norm(encoded).flatten(start_dim=1)
        raw = self.head(flattened).view(
            x_normalized.shape[0], self.config.horizon, len(self.config.quantiles)
        )
        center = raw[..., 1]
        lower = center - torch.nn.functional.softplus(raw[..., 0])
        upper = center + torch.nn.functional.softplus(raw[..., 2])
        return torch.stack((lower, center, upper), dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forecast quantiles in the original units of each input window."""

        mean, std = instance_stats(x)
        x_normalized = normalize(x, mean, std)
        normalized_prediction = self.forward_normalized(x_normalized)
        return denormalize(
            normalized_prediction,
            mean.unsqueeze(-1),
            std.unsqueeze(-1),
        )


def count_parameters(model: nn.Module) -> int:
    """Count trainable model parameters."""

    return int(sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad))

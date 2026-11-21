"""Patch construction for PatchTST-style univariate transformers."""

from __future__ import annotations

import torch


def patch_count(input_len: int, patch_len: int, stride: int) -> int:
    """Return the number of patches after end-padding to cover the final point."""

    if input_len < patch_len:
        raise ValueError("input_len must be at least patch_len")
    if patch_len <= 0 or stride <= 0:
        raise ValueError("patch_len and stride must be positive")
    remainder = (input_len - patch_len) % stride
    padding = (stride - remainder) % stride
    return (input_len + padding - patch_len) // stride + 1


def required_padding(input_len: int, patch_len: int, stride: int) -> int:
    """Return right-padding needed for the final patch to end at the sequence end."""

    remainder = (input_len - patch_len) % stride
    return (stride - remainder) % stride


def patchify(x: torch.Tensor, patch_len: int, stride: int) -> torch.Tensor:
    """Convert ``(batch, length)`` into ``(batch, n_patches, patch_len)``.

    When the sequence length is not aligned to the stride grid, the final value
    is repeated on the right. This follows the end-padding convention used by
    PatchTST implementations and guarantees that the final observed point is in
    the final patch.
    """

    if x.ndim != 2:
        raise ValueError(f"expected rank-2 input, got shape {tuple(x.shape)}")
    padding = required_padding(x.shape[1], patch_len, stride)
    if padding:
        x = torch.cat([x, x[:, -1:].expand(-1, padding)], dim=1)
    return x.unfold(dimension=1, size=patch_len, step=stride)

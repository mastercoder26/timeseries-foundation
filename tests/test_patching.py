"""Tests for patch-count and patch-extraction mathematics."""

import torch

from tsfound.patching import patch_count, patchify, required_padding


def test_patch_count_aligned_input() -> None:
    assert patch_count(input_len=192, patch_len=16, stride=8) == 23
    assert required_padding(input_len=192, patch_len=16, stride=8) == 0


def test_patchify_aligned_values() -> None:
    x = torch.arange(10, dtype=torch.float32).unsqueeze(0)
    patches = patchify(x, patch_len=4, stride=2)
    expected = torch.tensor([[[0.0, 1.0, 2.0, 3.0], [2.0, 3.0, 4.0, 5.0], [4.0, 5.0, 6.0, 7.0], [6.0, 7.0, 8.0, 9.0]]])
    assert patches.shape == (1, 4, 4)
    assert torch.equal(patches, expected)


def test_patchify_end_padding_repeats_final_value() -> None:
    x = torch.arange(9, dtype=torch.float32).unsqueeze(0)
    patches = patchify(x, patch_len=4, stride=2)
    assert required_padding(9, 4, 2) == 1
    assert patch_count(9, 4, 2) == 4
    assert torch.equal(patches[0, -1], torch.tensor([6.0, 7.0, 8.0, 8.0]))

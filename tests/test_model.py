"""Shape, ordering and channel-independence tests for the transformer."""

import torch

from tsfound.config import ModelConfig
from tsfound.model import PatchTSTModel


def test_channel_independent_output_shapes() -> None:
    torch.manual_seed(0)
    config = ModelConfig(input_len=64, horizon=12, patch_len=16, patch_stride=8, d_model=16, n_heads=4, n_layers=1, d_ff=32, dropout=0.0)
    model = PatchTSTModel(config)
    x = torch.randn(5, 64)
    output = model(x)
    assert output.shape == (5, 12, 3)


def test_rows_are_channel_independent() -> None:
    torch.manual_seed(1)
    config = ModelConfig(input_len=64, horizon=12, patch_len=16, patch_stride=8, d_model=16, n_heads=4, n_layers=1, d_ff=32, dropout=0.0)
    model = PatchTSTModel(config).eval()
    x = torch.randn(4, 64)
    with torch.inference_mode():
        batch_output = model(x)
        singleton_output = model(x[2:3])
    assert torch.allclose(batch_output[2:3], singleton_output, atol=1e-6)


def test_quantiles_are_ordered_by_construction() -> None:
    torch.manual_seed(2)
    config = ModelConfig(input_len=64, horizon=12, patch_len=16, patch_stride=8, d_model=16, n_heads=4, n_layers=1, d_ff=32, dropout=0.0)
    model = PatchTSTModel(config).eval()
    with torch.inference_mode():
        output = model(torch.randn(3, 64))
    assert torch.all(output[..., 0] <= output[..., 1])
    assert torch.all(output[..., 1] <= output[..., 2])

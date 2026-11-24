"""Training and inference utilities for transformer and linear models."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from .config import ModelConfig, TrainingConfig
from .metrics import pinball_loss_torch
from .model import PatchTSTModel, count_parameters
from .normalization import instance_stats, normalize

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class TrainResult:
    """A trained model plus measured optimization history."""

    model: torch.nn.Module
    history: tuple[dict[str, float], ...]
    wall_time_seconds: float
    parameter_count: int
    best_epoch: int


def resolve_device(requested: str = "auto") -> torch.device:
    """Resolve cuda -> mps -> cpu unless a specific device is requested."""

    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_everything(seed: int) -> None:
    """Seed Python-independent numerical backends used by this project."""

    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _loader(x: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool, seed: int) -> DataLoader:
    dataset = TensorDataset(torch.from_numpy(x).float(), torch.from_numpy(y).float())
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        num_workers=0,
    )


def _weighted_mean(losses: list[float], counts: list[int]) -> float:
    return float(np.sum(np.asarray(losses) * np.asarray(counts)) / max(sum(counts), 1))


def train_transformer(
    config: ModelConfig,
    training: TrainingConfig,
    train_x: np.ndarray,
    train_y: np.ndarray,
    val_x: np.ndarray,
    val_y: np.ndarray,
    device: torch.device,
    seed_offset: int,
) -> TrainResult:
    """Train the quantile PatchTST-style model with pinball loss."""

    seed = training.seed + seed_offset
    seed_everything(seed)
    model = PatchTSTModel(config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=training.learning_rate, weight_decay=training.weight_decay
    )
    train_loader = _loader(train_x, train_y, training.batch_size, True, seed)
    val_loader = _loader(val_x, val_y, training.batch_size, False, seed)
    history: list[dict[str, float]] = []
    best_loss = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    started = time.perf_counter()
    cumulative_steps = 0

    for epoch in range(1, training.epochs + 1):
        model.train()
        train_losses: list[float] = []
        train_counts: list[int] = []
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            mean, std = instance_stats(batch_x)
            normalized_x = normalize(batch_x, mean, std)
            normalized_y = normalize(batch_y, mean, std)
            prediction = model.forward_normalized(normalized_x)
            loss = pinball_loss_torch(prediction, normalized_y, config.quantiles)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            cumulative_steps += 1
            train_losses.append(float(loss.detach().cpu()))
            train_counts.append(len(batch_x))

        model.eval()
        val_losses: list[float] = []
        val_counts: list[int] = []
        with torch.inference_mode():
            for batch_x, batch_y in val_loader:
                batch_x = batch_x.to(device)
                batch_y = batch_y.to(device)
                mean, std = instance_stats(batch_x)
                normalized_x = normalize(batch_x, mean, std)
                normalized_y = normalize(batch_y, mean, std)
                prediction = model.forward_normalized(normalized_x)
                loss = pinball_loss_torch(prediction, normalized_y, config.quantiles)
                val_losses.append(float(loss.cpu()))
                val_counts.append(len(batch_x))

        train_loss = _weighted_mean(train_losses, train_counts)
        val_loss = _weighted_mean(val_losses, val_counts)
        history.append(
            {
                "epoch": float(epoch),
                "step": float(cumulative_steps),
                "train_loss": train_loss,
                "validation_loss": val_loss,
            }
        )
        if val_loss < best_loss:
            best_loss = val_loss
            best_epoch = epoch
            best_state = {
                name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()
            }
        LOGGER.info(
            "transformer epoch %d/%d train=%.4f val=%.4f",
            epoch,
            training.epochs,
            train_loss,
            val_loss,
        )
        if training.patience > 0 and epoch - best_epoch >= training.patience:
            LOGGER.info("stopping transformer early at epoch %d", epoch)
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    wall_time = time.perf_counter() - started
    return TrainResult(
        model=model,
        history=tuple(history),
        wall_time_seconds=wall_time,
        parameter_count=count_parameters(model),
        best_epoch=best_epoch,
    )


def train_linear(
    input_len: int,
    horizon: int,
    training: TrainingConfig,
    train_x: np.ndarray,
    train_y: np.ndarray,
    val_x: np.ndarray,
    val_y: np.ndarray,
    device: torch.device,
    seed_offset: int,
) -> TrainResult:
    """Train a DLinear-style point baseline with normalized MSE loss."""

    from .baselines import DLinearModel

    seed = training.seed + 10_000 + seed_offset
    seed_everything(seed)
    model = DLinearModel(input_len, horizon).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=training.learning_rate, weight_decay=0.0)
    train_loader = _loader(train_x, train_y, training.batch_size, True, seed)
    val_loader = _loader(val_x, val_y, training.batch_size, False, seed)
    history: list[dict[str, float]] = []
    best_loss = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    started = time.perf_counter()
    cumulative_steps = 0

    for epoch in range(1, training.linear_epochs + 1):
        model.train()
        train_losses: list[float] = []
        train_counts: list[int] = []
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            mean, std = instance_stats(batch_x)
            normalized_x = normalize(batch_x, mean, std)
            normalized_y = normalize(batch_y, mean, std)
            prediction = model.forward_normalized(normalized_x)
            loss = torch.nn.functional.mse_loss(prediction, normalized_y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            cumulative_steps += 1
            train_losses.append(float(loss.detach().cpu()))
            train_counts.append(len(batch_x))

        model.eval()
        val_losses: list[float] = []
        val_counts: list[int] = []
        with torch.inference_mode():
            for batch_x, batch_y in val_loader:
                batch_x = batch_x.to(device)
                batch_y = batch_y.to(device)
                mean, std = instance_stats(batch_x)
                normalized_x = normalize(batch_x, mean, std)
                normalized_y = normalize(batch_y, mean, std)
                prediction = model.forward_normalized(normalized_x)
                loss = torch.nn.functional.mse_loss(prediction, normalized_y)
                val_losses.append(float(loss.cpu()))
                val_counts.append(len(batch_x))

        train_loss = _weighted_mean(train_losses, train_counts)
        val_loss = _weighted_mean(val_losses, val_counts)
        history.append(
            {
                "epoch": float(epoch),
                "step": float(cumulative_steps),
                "train_loss": train_loss,
                "validation_loss": val_loss,
            }
        )
        if val_loss < best_loss:
            best_loss = val_loss
            best_epoch = epoch
            best_state = {
                name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()
            }
        if training.patience > 0 and epoch - best_epoch >= training.patience:
            LOGGER.info("stopping linear baseline early at epoch %d", epoch)
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    wall_time = time.perf_counter() - started
    return TrainResult(
        model=model,
        history=tuple(history),
        wall_time_seconds=wall_time,
        parameter_count=count_parameters(model),
        best_epoch=best_epoch,
    )


def predict_batches(
    model: torch.nn.Module,
    x: np.ndarray,
    device: torch.device,
    batch_size: int = 256,
) -> np.ndarray:
    """Run a model in evaluation mode and return float32 NumPy predictions."""

    model.eval()
    outputs: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(x), batch_size):
            batch = torch.from_numpy(x[start : start + batch_size]).float().to(device)
            prediction = model(batch).detach().cpu().numpy().astype(np.float32)
            outputs.append(prediction)
    if not outputs:
        raise ValueError("cannot predict an empty array")
    return np.concatenate(outputs, axis=0)

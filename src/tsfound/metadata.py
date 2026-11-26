"""Metadata and JSON serialization helpers for experiment artifacts."""

from __future__ import annotations

import importlib.metadata
import platform
from typing import Any

import numpy as np
import torch


def json_safe(value: Any) -> Any:
    """Convert NumPy values to JSON-compatible Python objects."""

    if isinstance(value, np.ndarray):
        return [json_safe(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return value


def package_versions() -> dict[str, str]:
    """Record versions of every relevant installed package."""

    packages = (
        "torch",
        "numpy",
        "pandas",
        "scipy",
        "scikit-learn",
        "matplotlib",
        "transformers",
    )
    versions: dict[str, str] = {}
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not installed"
    return versions


def hardware_metadata(device: torch.device) -> dict[str, object]:
    """Record measured execution hardware and software context."""

    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "device": str(device),
        "cuda_available": bool(torch.cuda.is_available()),
        "mps_available": bool(torch.backends.mps.is_available()),
        "package_versions": package_versions(),
    }

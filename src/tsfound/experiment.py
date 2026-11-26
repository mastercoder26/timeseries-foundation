"""Orchestrate the complete leave-one-domain-out forecasting experiment."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from .baselines import seasonal_naive_forecast
from .charts import build_chart_data, write_chart_data
from .config import (
    DOMAIN_ORDER,
    HORIZONS,
    QUANTILES,
    SEASONAL_PERIODS,
    SplitConfig,
    full_config,
    quick_config,
)
from .datasets import dataset_metadata, load_all_datasets
from .download import ensure_all_sources
from .evaluation import (
    evaluate_point_predictions,
    evaluate_quantile_predictions,
    extract_example_forecast,
    train_values_by_series,
)
from .metadata import hardware_metadata, json_safe
from .summaries import horizon_curve, mean_across_domains
from .training import predict_batches, resolve_device, train_linear, train_transformer
from .types import DatasetBundle, SeriesWindows
from .windows import (
    build_dataset_bundle,
    concatenate_domains,
    concatenate_windows,
    window_count_summary,
)

LOGGER = logging.getLogger(__name__)


def _predict_point_windows(
    model: torch.nn.Module,
    windows: dict[str, SeriesWindows],
    device: torch.device,
) -> dict[str, np.ndarray]:
    return {
        series_id: predict_batches(model, series_windows.x, device)
        for series_id, series_windows in windows.items()
    }


def _evaluate_point_model(
    model: torch.nn.Module,
    bundle: DatasetBundle,
    domain: str,
    train_values: dict[str, dict[str, np.ndarray]],
    device: torch.device,
) -> tuple[dict[str, object], dict[str, np.ndarray]]:
    predictions = _predict_point_windows(model, bundle.test[domain], device)
    result = evaluate_point_predictions(
        bundle.test[domain],
        predictions,
        train_values[domain],
        HORIZONS,
        SEASONAL_PERIODS[domain],
    )
    return result, predictions


def _evaluate_quantile_model(
    model: torch.nn.Module,
    bundle: DatasetBundle,
    domain: str,
    train_values: dict[str, dict[str, np.ndarray]],
    device: torch.device,
) -> tuple[dict[str, object], dict[str, np.ndarray]]:
    predictions = _predict_point_windows(model, bundle.test[domain], device)
    result = evaluate_quantile_predictions(
        bundle.test[domain],
        predictions,
        train_values[domain],
        HORIZONS,
        SEASONAL_PERIODS[domain],
        QUANTILES,
    )
    return result, predictions


def _series_record(bundle: DatasetBundle, domain: str, series_id: str):
    for record in bundle.domains[domain].series:
        if record.series_id == series_id:
            return record
    raise KeyError(f"{domain}/{series_id} not found")


def run_experiment(
    data_dir: Path,
    results_dir: Path,
    quick: bool = False,
    requested_device: str = "auto",
) -> dict[str, object]:
    """Run all training and evaluation runs and write metrics/chart JSON files."""

    started = time.perf_counter()
    model_config, training_config = quick_config() if quick else full_config()
    split_config = SplitConfig()
    device = resolve_device(requested_device)
    LOGGER.info("using device %s", device)

    source_manifest = ensure_all_sources(data_dir)
    datasets = load_all_datasets(data_dir)
    bundle = build_dataset_bundle(
        datasets,
        model_config.input_len,
        model_config.horizon,
        split_config,
        training_config.max_train_windows_per_series,
        training_config.max_val_windows_per_series,
        training_config.max_test_windows_per_series,
    )
    train_values = {
        domain: train_values_by_series(dataset, split_config)
        for domain, dataset in datasets.items()
    }

    evaluations: dict[str, dict[str, object]] = {}
    run_records: dict[str, object] = {}
    runtime_breakdown: dict[str, float] = {}

    # Seasonal-naive baseline: no optimization, but still a real forecast run.
    baseline_started = time.perf_counter()
    evaluations["seasonal_naive"] = {}
    for domain in DOMAIN_ORDER:
        predictions = {
            series_id: seasonal_naive_forecast(
                windows.x, model_config.horizon, SEASONAL_PERIODS[domain]
            )
            for series_id, windows in bundle.test[domain].items()
        }
        evaluations["seasonal_naive"][domain] = evaluate_point_predictions(
            bundle.test[domain],
            predictions,
            train_values[domain],
            HORIZONS,
            SEASONAL_PERIODS[domain],
        )
    runtime_breakdown["seasonal_naive"] = time.perf_counter() - baseline_started

    # Per-domain DLinear-style linear baselines.
    evaluations["dlinear"] = {}
    for domain_index, domain in enumerate(DOMAIN_ORDER):
        run_started = time.perf_counter()
        train_x, train_y = concatenate_windows(bundle.train[domain])
        val_x, val_y = concatenate_windows(bundle.validation[domain])
        linear_result = train_linear(
            model_config.input_len,
            model_config.horizon,
            training_config,
            train_x,
            train_y,
            val_x,
            val_y,
            device,
            seed_offset=domain_index,
        )
        result, _ = _evaluate_point_model(
            linear_result.model, bundle, domain, train_values, device
        )
        evaluations["dlinear"][domain] = result
        run_records[f"dlinear_{domain}"] = {
            "history": linear_result.history,
            "wall_time_seconds": linear_result.wall_time_seconds,
            "parameter_count": linear_result.parameter_count,
            "best_epoch": linear_result.best_epoch,
        }
        runtime_breakdown[f"dlinear_{domain}"] = time.perf_counter() - run_started

    def train_eval_transformer(
        run_name: str,
        train_domains: tuple[str, ...],
        eval_domains: tuple[str, ...],
        seed_offset: int,
    ) -> dict[str, dict[str, np.ndarray]]:
        run_started = time.perf_counter()
        train_x, train_y = concatenate_domains(bundle.train, train_domains)
        val_x, val_y = concatenate_domains(bundle.validation, train_domains)
        result = train_transformer(
            model_config,
            training_config,
            train_x,
            train_y,
            val_x,
            val_y,
            device,
            seed_offset=seed_offset,
        )
        predictions_by_domain: dict[str, dict[str, np.ndarray]] = {}
        evaluations[run_name] = {}
        for eval_domain in eval_domains:
            domain_result, predictions = _evaluate_quantile_model(
                result.model, bundle, eval_domain, train_values, device
            )
            evaluations[run_name][eval_domain] = domain_result
            predictions_by_domain[eval_domain] = predictions
        run_records[run_name] = {
            "train_domains": train_domains,
            "eval_domains": eval_domains,
            "history": result.history,
            "wall_time_seconds": result.wall_time_seconds,
            "parameter_count": result.parameter_count,
            "best_epoch": result.best_epoch,
            "train_windows": int(len(train_x)),
            "validation_windows": int(len(val_x)),
        }
        runtime_breakdown[run_name] = time.perf_counter() - run_started
        return predictions_by_domain

    # Four single-domain models provide both the transfer matrix and the
    # same-size in-domain supervised baseline on the diagonal.
    for index, train_domain in enumerate(DOMAIN_ORDER):
        train_eval_transformer(
            f"single_{train_domain}",
            (train_domain,),
            DOMAIN_ORDER,
            seed_offset=100 + index,
        )
    evaluations["supervised_in_domain"] = {
        domain: evaluations[f"single_{domain}"][domain] for domain in DOMAIN_ORDER
    }

    # Leave-one-domain-out foundation models, evaluated only on the held-out domain.
    evaluations["zero_shot_foundation"] = {}
    example_forecast: dict[str, object] | None = None
    for index, target_domain in enumerate(DOMAIN_ORDER):
        train_domains = tuple(domain for domain in DOMAIN_ORDER if domain != target_domain)
        predictions = train_eval_transformer(
            f"lodo_{target_domain}",
            train_domains,
            (target_domain,),
            seed_offset=200 + index,
        )
        evaluations["zero_shot_foundation"][target_domain] = evaluations[f"lodo_{target_domain}"][
            target_domain
        ]
        if target_domain == "energy":
            available = tuple(predictions["energy"].keys())
            series_id = "OT" if "OT" in available else available[0]
            record = _series_record(bundle, "energy", series_id)
            example_forecast = extract_example_forecast(
                record,
                bundle.test["energy"][series_id],
                predictions["energy"][series_id],
                QUANTILES,
            )

    # All-domain model: pretraining-loss panel and in-domain reference metrics.
    train_eval_transformer(
        "all_domain",
        DOMAIN_ORDER,
        DOMAIN_ORDER,
        seed_offset=300,
    )
    evaluations["all_domain_foundation"] = evaluations["all_domain"]
    all_domain_history = [dict(entry) for entry in run_records["all_domain"]["history"]]

    # Scaling panel for fixed target energy. Size 1 averages all non-energy
    # single-domain donors; size 2 averages all two-donor combinations; size 3
    # is the leave-one-domain-out model trained on all three non-energy domains.
    pair_sets = (
        ("economic", "environmental"),
        ("economic", "transportation"),
        ("environmental", "transportation"),
    )
    scaling_pair_values: list[float] = []
    for index, pair in enumerate(pair_sets):
        key = f"scaling_pair_{'_'.join(pair)}"
        train_eval_transformer(key, pair, ("energy",), seed_offset=400 + index)
        scaling_pair_values.append(float(evaluations[key]["energy"]["mean_mase"]))
    donor_domains = tuple(domain for domain in DOMAIN_ORDER if domain != "energy")
    scaling_curve = [
        float(
            np.mean(
                [evaluations[f"single_{domain}"]["energy"]["mean_mase"] for domain in donor_domains]
            )
        ),
        float(np.mean(scaling_pair_values)),
        float(evaluations["zero_shot_foundation"]["energy"]["mean_mase"]),
    ]

    if example_forecast is None:
        raise RuntimeError("example forecast was not created")

    zero_shot_bars = {
        "seasonal naive": [
            float(evaluations["seasonal_naive"][domain]["mean_mase"]) for domain in DOMAIN_ORDER
        ],
        "DLinear": [
            float(evaluations["dlinear"][domain]["mean_mase"]) for domain in DOMAIN_ORDER
        ],
        "in-domain supervised": [
            float(evaluations["supervised_in_domain"][domain]["mean_mase"])
            for domain in DOMAIN_ORDER
        ],
        "zero-shot foundation": [
            float(evaluations["zero_shot_foundation"][domain]["mean_mase"])
            for domain in DOMAIN_ORDER
        ],
    }
    transfer_matrix = [
        [float(evaluations[f"single_{train}"][test]["mean_mase"]) for test in DOMAIN_ORDER]
        for train in DOMAIN_ORDER
    ]
    horizon_curves = {
        "seasonal naive": horizon_curve(evaluations, "seasonal_naive"),
        "DLinear": horizon_curve(evaluations, "dlinear"),
        "in-domain supervised": horizon_curve(evaluations, "supervised_in_domain"),
        "zero-shot foundation": horizon_curve(evaluations, "zero_shot_foundation"),
    }

    chart_data = build_chart_data(
        zero_shot_bars,
        transfer_matrix,
        horizon_curves,
        all_domain_history,
        example_forecast,
        scaling_curve,
    )
    results_dir.mkdir(parents=True, exist_ok=True)
    write_chart_data(chart_data, results_dir / "chart_data.json")

    wall_time = time.perf_counter() - started
    metrics: dict[str, object] = {
        "project": "timeseries-foundation",
        "generated_at": chart_data["generated_at"],
        "wall_time_seconds": wall_time,
        "quick_mode": quick,
        "seed": training_config.seed,
        "model_config": asdict(model_config),
        "training_config": asdict(training_config),
        "split_config": asdict(split_config),
        "horizons": HORIZONS,
        "quantiles": QUANTILES,
        "seasonal_periods": SEASONAL_PERIODS,
        "hardware": hardware_metadata(device),
        "dataset_sources": source_manifest,
        "dataset_metadata": dataset_metadata(datasets),
        "window_counts": window_count_summary(bundle),
        "evaluations": evaluations,
        "training_runs": run_records,
        "runtime_breakdown_seconds": runtime_breakdown,
        "summary": {
            "zero_shot_mase_by_domain": zero_shot_bars["zero-shot foundation"],
            "seasonal_naive_mase_by_domain": zero_shot_bars["seasonal naive"],
            "dlinear_mase_by_domain": zero_shot_bars["DLinear"],
            "supervised_mase_by_domain": zero_shot_bars["in-domain supervised"],
            "macro_zero_shot_mase": mean_across_domains(evaluations, "zero_shot_foundation"),
            "macro_seasonal_naive_mase": mean_across_domains(evaluations, "seasonal_naive"),
            "macro_dlinear_mase": mean_across_domains(evaluations, "dlinear"),
            "macro_supervised_mase": mean_across_domains(evaluations, "supervised_in_domain"),
            "transfer_matrix_mean_mase": transfer_matrix,
            "scaling_curve_energy_target": scaling_curve,
        },
        "evaluation_protocol": {
            "metric_aggregation": "MASE and sMAPE are computed per series, then macro-averaged within each domain; cross-domain summaries are unweighted domain means.",
            "mase_scale": "in-sample seasonal-naive MAE on each series' chronological training portion, using the domain seasonal period",
            "crps": "approximate CRPS obtained by linear interpolation of the three predicted quantiles; reported as a diagnostic because only three quantile levels are modeled",
            "split": "70% train, 15% validation, 15% test by time; validation/test contexts may include earlier history but targets never cross split boundaries",
        },
    }

    metrics_path = results_dir / "metrics.json"
    metrics_path.write_text(
        json.dumps(json_safe(metrics), indent=2, sort_keys=False),
        encoding="utf-8",
    )
    LOGGER.info("wrote %s and %s", metrics_path, results_dir / "chart_data.json")
    return metrics

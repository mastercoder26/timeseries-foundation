"""Fast end-to-end smoke test of ``experiments/run_all.py --quick``.

The fixture files are synthetic and used only by tests; reported repository
results are generated from the real public data sources documented in README.
"""

from __future__ import annotations

import gzip
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def _write_economic(raw_dir: Path) -> None:
    dates = pd.date_range("2000-01-03", "2024-12-31", freq="B")
    t = np.arange(len(dates), dtype=np.float64)
    for index, series_id in enumerate(("DGS10", "DFF", "DEXUSEU", "DCOILWTICO")):
        values = 3.0 + index + 0.2 * np.sin(2 * np.pi * t / 5.0) + 0.0001 * t
        frame = pd.DataFrame(
            {"observation_date": dates.strftime("%Y-%m-%d"), series_id: np.round(values, 5)}
        )
        frame.to_csv(raw_dir / f"{series_id}.csv", index=False)


def _write_energy(raw_dir: Path) -> None:
    dates = pd.date_range("2016-07-01", periods=900, freq="h")
    t = np.arange(len(dates), dtype=np.float64)
    data: dict[str, object] = {"date": dates.strftime("%Y-%m-%d %H:%M:%S")}
    for index, column in enumerate(("HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT")):
        data[column] = 10.0 + index + np.sin(2 * np.pi * t / 24.0 + index / 5.0)
    pd.DataFrame(data).to_csv(raw_dir / "ETTh1.csv", index=False)


def _write_environmental(raw_dir: Path) -> None:
    dates = pd.date_range("2016-01-01", periods=900 * 6, freq="10min")
    t = np.arange(len(dates), dtype=np.float64)
    frame = pd.DataFrame(
        {
            "Date Time": dates.strftime("%d.%m.%Y %H:%M:%S"),
            "p (mbar)": 1000.0 + np.sin(2 * np.pi * t / (24.0 * 6.0)),
            "T (degC)": 10.0 + 5.0 * np.sin(2 * np.pi * t / (24.0 * 6.0)),
            "rh (%)": 70.0 + 5.0 * np.cos(2 * np.pi * t / (24.0 * 6.0)),
            "VPact (mbar)": 12.0 + np.sin(2 * np.pi * t / (24.0 * 6.0) + 0.5),
        }
    )
    with zipfile.ZipFile(raw_dir / "jena_climate_2009_2016.csv.zip", "w") as archive:
        archive.writestr("jena_climate_2009_2016.csv", frame.to_csv(index=False))


def _write_transportation(raw_dir: Path) -> None:
    dates = pd.date_range("2016-01-01", periods=900, freq="h")
    t = np.arange(len(dates), dtype=np.float64)
    frame = pd.DataFrame(
        {
            "date_time": dates.strftime("%Y-%m-%d %H:%M:%S"),
            "traffic_volume": 3000.0 + 1000.0 * np.sin(2 * np.pi * t / 24.0),
        }
    )
    compressed = gzip.compress(frame.to_csv(index=False).encode("utf-8"))
    with zipfile.ZipFile(raw_dir / "metro_interstate_traffic_volume.zip", "w") as archive:
        archive.writestr("Metro_Interstate_Traffic_Volume.csv.gz", compressed)


def make_fixture_data(raw_dir: Path) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    _write_economic(raw_dir)
    _write_energy(raw_dir)
    _write_environmental(raw_dir)
    _write_transportation(raw_dir)


def test_run_all_quick_end_to_end(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    results_dir = tmp_path / "results"
    make_fixture_data(raw_dir)
    command = [
        sys.executable,
        str(ROOT / "experiments" / "run_all.py"),
        "--quick",
        "--device",
        "cpu",
        "--data-dir",
        str(raw_dir),
        "--results-dir",
        str(results_dir),
    ]
    completed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert completed.returncode == 0, completed.stderr + completed.stdout

    metrics_path = results_dir / "metrics.json"
    chart_path = results_dir / "chart_data.json"
    dashboard_path = results_dir / "dashboard.png"
    assert metrics_path.exists()
    assert chart_path.exists()
    assert dashboard_path.exists() and dashboard_path.stat().st_size > 10_000

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    chart = json.loads(chart_path.read_text(encoding="utf-8"))
    assert metrics["quick_mode"] is True
    assert metrics["wall_time_seconds"] > 0
    assert len(chart["panels"]) == 6
    assert [panel["title"][:3] for panel in chart["panels"]] == [
        "(a)",
        "(b)",
        "(c)",
        "(d)",
        "(e)",
        "(f)",
    ]

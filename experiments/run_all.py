#!/usr/bin/env python3
"""Single entry point for the complete time-series foundation experiment."""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tsfound.experiment import run_experiment  # noqa: E402

LOGGER = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="run a small smoke-scale experiment")
    parser.add_argument("--device", default="auto", help="auto, cuda, mps or cpu")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    run_experiment(
        data_dir=args.data_dir,
        results_dir=args.results_dir,
        quick=args.quick,
        requested_device=args.device,
    )
    renderer = ROOT / "scripts" / "render_dashboard.py"
    command = [
        sys.executable,
        str(renderer),
        "--input",
        str(args.results_dir / "chart_data.json"),
        "--output",
        str(args.results_dir / "dashboard.png"),
    ]
    LOGGER.info("rendering dashboard: %s", " ".join(command))
    subprocess.run(command, check=True, cwd=ROOT)
    LOGGER.info("experiment complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

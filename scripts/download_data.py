#!/usr/bin/env python3
"""Download public source files and write data/raw/manifest.json with SHA-256 checksums."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tsfound.download import ensure_all_sources  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "raw")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    ensure_all_sources(args.data_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

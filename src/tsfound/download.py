"""Download and checksum public source data for the experiment."""

from __future__ import annotations

import hashlib
import json
import logging
import urllib.request
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class SourceSpec:
    """A public file required by the benchmark."""

    key: str
    url: str
    filename: str
    description: str


FRED_BASE = "https://fred.stlouisfed.org/graph/fredgraph.csv"
FRED_RANGE = "cosd=2000-01-01&coed=2024-12-31"

SOURCE_SPECS: tuple[SourceSpec, ...] = (
    *tuple(
        SourceSpec(
            key=f"fred_{series.lower()}",
            url=f"{FRED_BASE}?id={series}&{FRED_RANGE}",
            filename=f"{series}.csv",
            description=f"FRED {series}, fixed observation window 2000-01-01 to 2024-12-31",
        )
        for series in ("DGS10", "DFF", "DEXUSEU", "DCOILWTICO")
    ),
    SourceSpec(
        key="ett_h1",
        url="https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh1.csv",
        filename="ETTh1.csv",
        description="ETT-small ETTh1 hourly electricity-transformer measurements",
    ),
    SourceSpec(
        key="jena_climate",
        url="https://storage.googleapis.com/tensorflow/tf-keras-datasets/jena_climate_2009_2016.csv.zip",
        filename="jena_climate_2009_2016.csv.zip",
        description="Jena climate 2009-2016 ten-minute weather observations",
    ),
    SourceSpec(
        key="metro_traffic",
        url="https://archive.ics.uci.edu/static/public/492/metro+interstate+traffic+volume.zip",
        filename="metro_interstate_traffic_volume.zip",
        description="UCI Metro Interstate Traffic Volume hourly observations",
    ),
)


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Return the SHA-256 hex digest of a file."""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _download(url: str, destination: Path) -> None:
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "timeseries-foundation-research/1.0"},
    )
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with urllib.request.urlopen(request, timeout=120) as response:
        temporary.write_bytes(response.read())
    temporary.replace(destination)


def ensure_source_file(spec: SourceSpec, data_dir: Path) -> Path:
    """Ensure one source file exists in the raw-data cache."""

    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / spec.filename
    if path.exists() and path.stat().st_size > 0:
        LOGGER.info("using cached %s", path.name)
        return path
    LOGGER.info("downloading %s from %s", spec.filename, spec.url)
    _download(spec.url, path)
    if path.stat().st_size == 0:
        raise RuntimeError(f"downloaded empty file for {spec.key}")
    return path


def ensure_all_sources(data_dir: Path) -> dict[str, dict[str, object]]:
    """Download all sources and write a SHA-256 manifest.

    The manifest makes every artifact used in the experiment auditable. If a
    manifest already exists, a changed checksum for an existing cached file is
    treated as an error rather than silently mixing data versions.
    """

    manifest_path = data_dir / "manifest.json"
    previous: dict[str, dict[str, object]] = {}
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text(encoding="utf-8")).get("files", {})

    files: dict[str, dict[str, object]] = {}
    for spec in SOURCE_SPECS:
        path = ensure_source_file(spec, data_dir)
        checksum = sha256_file(path)
        old_checksum = previous.get(spec.key, {}).get("sha256")
        if old_checksum and old_checksum != checksum:
            raise RuntimeError(
                f"cached checksum for {spec.key} changed from {old_checksum} to {checksum}; "
                "remove data/raw intentionally before refreshing"
            )
        files[spec.key] = {
            **asdict(spec),
            "path": str(path),
            "sha256": checksum,
            "bytes": path.stat().st_size,
        }

    manifest = {
        "created_at": datetime.now(UTC).isoformat(),
        "files": files,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return files

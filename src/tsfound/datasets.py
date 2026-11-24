"""Load real public time-series data into cleaned univariate series."""

from __future__ import annotations

import gzip
import io
import logging
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DOMAIN_ORDER, FREQUENCIES
from .types import DomainDataset, SeriesRecord

LOGGER = logging.getLogger(__name__)

ECONOMIC_SERIES: dict[str, str] = {
    "DGS10": "10-year Treasury constant maturity rate (percent)",
    "DFF": "effective federal funds rate (percent)",
    "DEXUSEU": "US dollar/euro exchange rate",
    "DCOILWTICO": "West Texas Intermediate crude oil spot price (USD/barrel)",
}
ENERGY_SERIES: dict[str, str] = {
    "HUFL": "high useful load",
    "HULL": "high useless load",
    "MUFL": "middle useful load",
    "MULL": "middle useless load",
    "LUFL": "low useful load",
    "LULL": "low useless load",
    "OT": "oil temperature",
}
ENVIRONMENTAL_SERIES: dict[str, str] = {
    "T": "air temperature (degC)",
    "p": "air pressure (mbar)",
    "rh": "relative humidity (percent)",
    "VPact": "water vapor partial pressure (mbar)",
}


def _record(
    domain: str,
    series_id: str,
    values: pd.Series,
    units: str,
    source_key: str,
) -> SeriesRecord:
    clean = values.dropna().astype(np.float32)
    if clean.isna().any():
        raise ValueError(f"{domain}/{series_id}: NaNs remain after preprocessing")
    return SeriesRecord(
        domain=domain,
        series_id=series_id,
        values=clean.to_numpy(dtype=np.float32),
        timestamps=clean.index.to_numpy(),
        frequency=FREQUENCIES[domain],
        units=units,
        source_key=source_key,
    )


def load_economic(data_dir: Path) -> DomainDataset:
    """Load four FRED daily economic/financial series on a business-day grid."""

    records: list[SeriesRecord] = []
    business_index = pd.date_range("2000-01-03", "2024-12-31", freq="B")
    for series_id, units in ECONOMIC_SERIES.items():
        path = data_dir / f"{series_id}.csv"
        frame = pd.read_csv(path, parse_dates=["observation_date"])
        raw = pd.to_numeric(frame[series_id], errors="coerce")
        series = pd.Series(raw.to_numpy(), index=frame["observation_date"])
        series = series.groupby(level=0).last().sort_index()
        aligned = series.reindex(business_index).ffill(limit=5).bfill(limit=5)
        if aligned.isna().any():
            first_bad = aligned.index[aligned.isna()][0]
            raise ValueError(f"{series_id}: unresolved missing business day at {first_bad}")
        records.append(
            _record("economic", series_id, aligned, units, f"fred_{series_id.lower()}")
        )
    return DomainDataset("economic", FREQUENCIES["economic"], tuple(records))


def load_energy(data_dir: Path) -> DomainDataset:
    """Load the seven hourly channels in ETTh1 as channel-independent series."""

    path = data_dir / "ETTh1.csv"
    frame = pd.read_csv(path, parse_dates=["date"]).set_index("date").sort_index()
    records: list[SeriesRecord] = []
    for column, units in ENERGY_SERIES.items():
        series = frame[column].astype(np.float32)
        if series.isna().any():
            raise ValueError(f"ETTh1/{column}: unexpected missing values")
        records.append(_record("energy", column, series, units, "ett_h1"))
    return DomainDataset("energy", FREQUENCIES["energy"], tuple(records))


def load_environmental(data_dir: Path) -> DomainDataset:
    """Load selected Jena climate variables, resampled from ten minutes to hourly.

    The source has one 15-hour gap before 2016-10 and one 73-hour gap near the
    end of the file. The series are truncated before the long gap; the short
    earlier gap is linearly time-interpolated and disclosed in the README.
    """

    path = data_dir / "jena_climate_2009_2016.csv.zip"
    usecols = ["Date Time", "p (mbar)", "T (degC)", "rh (%)", "VPact (mbar)"]
    with zipfile.ZipFile(path) as archive:
        member = archive.namelist()[0]
        with archive.open(member) as handle:
            frame = pd.read_csv(handle, usecols=usecols)
    frame["Date Time"] = pd.to_datetime(frame["Date Time"], format="%d.%m.%Y %H:%M:%S")
    frame = frame.set_index("Date Time").sort_index()
    cutoff = pd.Timestamp("2016-10-25 10:50:00")
    frame = frame.loc[:cutoff]
    hourly = frame.resample("h").mean().interpolate(method="time", limit_direction="both")
    rename = {"T (degC)": "T", "p (mbar)": "p", "rh (%)": "rh", "VPact (mbar)": "VPact"}
    records: list[SeriesRecord] = []
    for source_column, series_id in rename.items():
        series = hourly[source_column].astype(np.float32)
        if series.isna().any():
            raise ValueError(f"Jena/{series_id}: unresolved missing values")
        records.append(
            _record("environmental", series_id, series, ENVIRONMENTAL_SERIES[series_id], "jena_climate")
        )
    return DomainDataset("environmental", FREQUENCIES["environmental"], tuple(records))


def load_transportation(data_dir: Path) -> DomainDataset:
    """Load hourly Interstate-94 traffic volume from the continuous 2016-2018 segment."""

    path = data_dir / "metro_interstate_traffic_volume.zip"
    with zipfile.ZipFile(path) as archive:
        compressed = archive.read(archive.namelist()[0])
    frame = pd.read_csv(io.BytesIO(gzip.decompress(compressed)), parse_dates=["date_time"])
    frame = frame[["date_time", "traffic_volume"]].sort_values("date_time")
    series = pd.Series(frame["traffic_volume"].to_numpy(dtype=np.float32), index=frame["date_time"])
    series = series.groupby(level=0).mean().sort_index()
    series = series.loc[pd.Timestamp("2016-01-01") :]
    full_index = pd.date_range(series.index.min(), series.index.max(), freq="h")
    aligned = series.reindex(full_index).interpolate(method="time", limit=12, limit_direction="both")
    if aligned.isna().any():
        raise ValueError("traffic_volume: unresolved gaps longer than 12 hours")
    record = _record(
        "transportation",
        "traffic_volume",
        aligned,
        "hourly westbound Interstate-94 traffic volume (vehicles)",
        "metro_traffic",
    )
    return DomainDataset("transportation", FREQUENCIES["transportation"], (record,))


def load_all_datasets(data_dir: Path) -> dict[str, DomainDataset]:
    """Load all four domains in canonical order."""

    loaders = {
        "economic": load_economic,
        "energy": load_energy,
        "environmental": load_environmental,
        "transportation": load_transportation,
    }
    datasets = {domain: loaders[domain](data_dir) for domain in DOMAIN_ORDER}
    for domain, dataset in datasets.items():
        lengths = {record.series_id: len(record.values) for record in dataset.series}
        LOGGER.info("loaded %s: %s", domain, lengths)
    return datasets


def dataset_metadata(datasets: dict[str, DomainDataset]) -> dict[str, object]:
    """Return measured series lengths and date coverage for metrics.json."""

    output: dict[str, object] = {}
    for domain, dataset in datasets.items():
        output[domain] = {
            "frequency": dataset.frequency,
            "n_series": len(dataset.series),
            "series": {
                record.series_id: {
                    "length": len(record.values),
                    "start": str(pd.Timestamp(record.timestamps[0]).isoformat()),
                    "end": str(pd.Timestamp(record.timestamps[-1]).isoformat()),
                    "units": record.units,
                }
                for record in dataset.series
            },
        }
    return output

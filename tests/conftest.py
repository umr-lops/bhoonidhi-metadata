"""Shared fixtures for the bhoonidhi-metadata test suite."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any

import pandas as pd
import pytest


@pytest.fixture
def sample_items() -> list[dict[str, Any]]:
    """A small batch of Bhoonidhi NISAR S-band STAC items (mirrors the live schema)."""
    return [
        {
            "id": (
                "NISAR_S1_PR_RSLC_038_156_A_147_1000_DVNA_A_"
                "20261222T012712_20261222T012725_P00500_N_P_I_001"
            ),
            "collection": "NISAR_SSAR_RSLC",
            "geometry": {
                "type": "Polygon",
                "coordinates": [
                    [
                        [75.69, -62.21],
                        [70.85, -62.60],
                        [70.64, -61.88],
                        [75.36, -61.49],
                        [75.69, -62.21],
                    ]
                ],
            },
            "properties": {
                "Polarization": "DV",
                "Platform": "NISAR",
                "datetime": "2026-12-22T01:27:12Z",
                "Mode": "W",
                "Node": "Ascending",
                "Online": "Y",
                "Track": 156,
                "Frame": 147,
            },
        },
        {
            "id": (
                "NISAR_S2_PR_GSLC_038_156_A_147_1000_DVNA_A_"
                "20261222T012712_20261222T012725_P00500_N_P_I_001"
            ),
            "collection": "NISAR_SSAR_GSLC",
            "geometry": {
                "type": "Polygon",
                "coordinates": [
                    [
                        [75.69, -62.21],
                        [70.85, -62.60],
                        [70.64, -61.88],
                        [75.36, -61.49],
                        [75.69, -62.21],
                    ]
                ],
            },
            "properties": {
                "Polarization": "DV",
                "Platform": "NISAR",
                "datetime": "2026-12-22T01:27:12Z",
                "Mode": "W",
                "Node": "Ascending",
                "Online": "Y",
                "Track": 156,
                "Frame": 147,
            },
        },
        {
            "id": (
                "NISAR_S1_PR_RSLC_038_151_D_123_2500_CRNA_A_"
                "20261221T165358_20261221T165433_P00500_N_P_I_001"
            ),
            "collection": "NISAR_SSAR_RSLC",
            "geometry": {
                "type": "Polygon",
                "coordinates": [
                    [
                        [10.0, 47.0],
                        [9.0, 45.8],
                        [11.3, 45.0],
                        [12.5, 47.1],
                        [10.0, 47.0],
                    ]
                ],
            },
            "properties": {
                "Polarization": "CP",
                "Platform": "NISAR",
                "datetime": "2026-12-21T16:53:58Z",
                "Mode": "W",
                "Node": "Descending",
                "Online": "Y",
                "Track": 151,
                "Frame": 123,
            },
        },
    ]


@pytest.fixture
def sample_frame(sample_items: list[dict[str, Any]]) -> pd.DataFrame:
    """The normalized DataFrame of :func:`sample_items` (imported lazily to avoid a cycle)."""
    from bhoonidhi_metadata import extract

    return extract.to_dataframe(sample_items, mission="NISAR")


@pytest.fixture
def catalog_dir(tmp_path: Path, sample_frame: pd.DataFrame) -> Path:
    """Write ``sample_frame`` as daily Parquet files under ``tmp_path`` and return the dir."""
    from bhoonidhi_metadata import export

    export.write_daily_parquet(sample_frame, tmp_path, mission="NISAR")
    return tmp_path


def make_catalog_frame(rows: int = 3, *, base: dt.datetime | None = None) -> pd.DataFrame:
    """A minimal catalog frame (granule_id, geometry WKT, start_time) for cyclone tests."""
    base = base or dt.datetime(2026, 7, 18, 12, 0, tzinfo=dt.timezone.utc)
    frame = pd.DataFrame(
        {
            "granule_id": [f"GRANULE_{i:03d}" for i in range(rows)],
            "geometry": ["POLYGON ((10 45, 11 45, 11 46, 10 46, 10 45))" for _ in range(rows)],
            "start_time": [base + dt.timedelta(hours=2 * i) for i in range(rows)],
            "stop_time": [base + dt.timedelta(hours=2 * i, minutes=15) for i in range(rows)],
        }
    )
    frame["start_time"] = pd.to_datetime(frame["start_time"], utc=True)
    frame["stop_time"] = pd.to_datetime(frame["stop_time"], utc=True)
    result: pd.DataFrame = frame
    return result

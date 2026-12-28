"""Tests of the daily Parquet export (naming, UTC check, union merge)."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import pandas as pd
import pytest

from bhoonidhi_metadata import export


def test_writes_one_file_per_day(sample_frame: pd.DataFrame, tmp_path: Path) -> None:
    written = export.write_daily_parquet(sample_frame, tmp_path, mission="NISAR")
    assert [p.name for p in written] == [
        "NISAR_ocean_20261221.parquet",
        "NISAR_ocean_20261222.parquet",
    ]
    frame = pd.read_parquet(tmp_path / "NISAR_ocean_20261222.parquet")
    assert len(frame) == 2
    assert list(frame.columns) == [
        "granule_id",
        "platform",
        "geometry",
        "start_time",
        "stop_time",
        "polarization",
        "beam_mode",
        "product_type",
        "processing_level",
    ]


def test_empty_frame_writes_nothing(tmp_path: Path) -> None:
    frame = pd.DataFrame(
        {
            "granule_id": pd.Series([], dtype=str),
            "start_time": pd.Series([], dtype="datetime64[ns, UTC]"),
        }
    )
    assert export.write_daily_parquet(frame, tmp_path, mission="NISAR") == []
    assert not list(tmp_path.glob("*.parquet"))


def test_requires_utc_start_time(sample_frame: pd.DataFrame, tmp_path: Path) -> None:
    naive = sample_frame.copy()
    naive["start_time"] = naive["start_time"].dt.tz_localize(None)
    with pytest.raises(ValueError, match="timezone"):
        export.write_daily_parquet(naive, tmp_path, mission="NISAR")


def test_requires_start_time_column(sample_frame: pd.DataFrame, tmp_path: Path) -> None:
    without = sample_frame.drop(columns=["start_time"])
    with pytest.raises(ValueError, match="start_time"):
        export.write_daily_parquet(without, tmp_path, mission="NISAR")


def test_merge_existing_keeps_old_rows(sample_frame: pd.DataFrame, tmp_path: Path) -> None:
    export.write_daily_parquet(sample_frame, tmp_path, mission="NISAR")
    target = tmp_path / "NISAR_ocean_20261222.parquet"
    old = pd.read_parquet(target)
    # Simulate a re-harvest that returns only one of the two rows.
    fresh = sample_frame[sample_frame["start_time"].dt.date == dt.date(2026, 12, 22)].head(1)
    export.write_daily_parquet(fresh, tmp_path, mission="NISAR")
    merged = pd.read_parquet(target)
    # The union keeps the old row that the fresh search no longer returned.
    assert len(merged) == len(old)
    assert merged["granule_id"].is_unique


def test_merge_no_duplicate_granules(sample_frame: pd.DataFrame, tmp_path: Path) -> None:
    export.write_daily_parquet(sample_frame, tmp_path, mission="NISAR")
    export.write_daily_parquet(sample_frame, tmp_path, mission="NISAR")
    for path in tmp_path.glob("*.parquet"):
        frame = pd.read_parquet(path)
        assert frame["granule_id"].is_unique


def test_replace_when_merge_disabled(sample_frame: pd.DataFrame, tmp_path: Path) -> None:
    export.write_daily_parquet(sample_frame, tmp_path, mission="NISAR")
    target = tmp_path / "NISAR_ocean_20261222.parquet"
    old = pd.read_parquet(target)
    fresh = sample_frame[sample_frame["start_time"].dt.date == dt.date(2026, 12, 22)].head(1)
    export.write_daily_parquet(fresh, tmp_path, mission="NISAR", merge_existing=False)
    assert len(pd.read_parquet(target)) == 1
    assert len(old) == 2


def test_mission_label_falls_back_to_platform(sample_frame: pd.DataFrame, tmp_path: Path) -> None:
    written = export.write_daily_parquet(sample_frame, tmp_path)
    assert all(p.name.startswith("NISAR_ocean_") for p in written)

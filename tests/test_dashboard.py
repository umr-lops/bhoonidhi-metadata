"""Tests of the dashboard index page (config loading, catalog stats, rendering)."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import pandas as pd
import pytest
import yaml

from bhoonidhi_metadata import dashboard, export


def _write_catalog(tmp_path: Path, name: str, days: list[dt.date], rows_per_day: int = 4) -> Path:
    """A minimal daily Parquet catalog under ``tmp_path/name``."""
    catalog_dir = tmp_path / name
    rows = []
    for day in days:
        stamp = dt.datetime(day.year, day.month, day.day, 12, 0, tzinfo=dt.timezone.utc)
        for j in range(rows_per_day):
            rows.append(
                {
                    "granule_id": f"{name}_{day:%Y%m%d}_{j}",
                    "platform": "X",
                    "geometry": "POLYGON ((0 0, 1 0, 1 1, 0 1, 0 0))",
                    "start_time": stamp + dt.timedelta(minutes=j),
                    "stop_time": stamp + dt.timedelta(minutes=j, seconds=30),
                    "polarization": ["HH"],
                    "beam_mode": "X",
                    "product_type": "SLC",
                    "processing_level": "L1",
                }
            )
    frame = pd.DataFrame(rows)
    frame["start_time"] = pd.to_datetime(frame["start_time"], utc=True)
    frame["stop_time"] = pd.to_datetime(frame["stop_time"], utc=True)
    export.write_daily_parquet(frame, catalog_dir, mission=name.upper())
    return catalog_dir


def test_catalog_stats(tmp_path: Path) -> None:
    catalog_dir = _write_catalog(
        tmp_path, "cat1", [dt.date(2026, 7, 14), dt.date(2026, 7, 15)], rows_per_day=3
    )
    stats = dashboard.catalog_stats(catalog_dir)
    assert stats.readable is True
    assert stats.n_files == 2
    assert stats.n_rows == 6
    assert stats.first_day == dt.date(2026, 7, 14)
    assert stats.last_day == dt.date(2026, 7, 15)
    assert stats.size_mb > 0


def test_catalog_stats_missing_dir() -> None:
    stats = dashboard.catalog_stats(Path("/nonexistent/nowhere"))
    assert stats.readable is False
    assert stats.n_files == 0


def test_load_dashboard_config(tmp_path: Path) -> None:
    config = tmp_path / "dash.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "catalogs": [
                    {
                        "name": "NISAR S-band",
                        "description": "Bhoonidhi",
                        "parquet_dir": "/scale/data/bh",
                        "report_url": "http://tmp/nisar.html",
                    },
                    {"name": "S1", "parquet_dir": "/scale/data/s1"},
                ]
            }
        ),
        encoding="utf-8",
    )
    entries = dashboard.load_dashboard_config(config)
    assert len(entries) == 2
    assert entries[0].name == "NISAR S-band"
    assert entries[0].report_url == "http://tmp/nisar.html"
    assert entries[1].report_url is None


def test_load_dashboard_config_malformed(tmp_path: Path) -> None:
    config = tmp_path / "dash.yaml"
    config.write_text("just a string", encoding="utf-8")
    with pytest.raises(ValueError, match="catalogs"):
        dashboard.load_dashboard_config(config)

    config.write_text(yaml.safe_dump({"catalogs": [{"name": "no dir"}]}), encoding="utf-8")
    with pytest.raises(ValueError, match="parquet_dir"):
        dashboard.load_dashboard_config(config)


def test_write_dashboard_end_to_end(tmp_path: Path) -> None:
    catalog_dir = _write_catalog(tmp_path, "cat1", [dt.date(2026, 7, 14)])
    config = tmp_path / "dash.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "catalogs": [
                    {"name": "Present", "parquet_dir": str(catalog_dir)},
                    {"name": "Absent", "parquet_dir": str(tmp_path / "missing")},
                ]
            }
        ),
        encoding="utf-8",
    )
    out = tmp_path / "dash.html"
    dashboard.write_dashboard(config, out)
    text = out.read_text(encoding="utf-8")
    assert "Metadata catalogs" in text
    assert "Present" in text
    assert "Absent" in text
    assert "directory not found" in text
    assert "2026-07-14" in text

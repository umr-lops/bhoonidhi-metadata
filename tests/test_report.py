"""Tests of the HTML report."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

from bhoonidhi_metadata import report


def _stats_with_per_day(
    per_day: list[tuple[dt.date, int]] | None = None,
) -> report.CatalogStats:
    per_day = (
        per_day
        if per_day is not None
        else [(dt.date(2026, 12, 21), 92), (dt.date(2026, 12, 22), 22)]
    )
    return report.CatalogStats(
        mission="NISAR",
        generated_at=dt.datetime(2026, 12, 22, tzinfo=dt.timezone.utc),
        total_records=114,
        total_files=2,
        total_size_bytes=1024,
        span_start=dt.date(2026, 12, 21),
        span_end=dt.date(2026, 12, 22),
        first_day_with_data=dt.date(2026, 12, 21),
        last_day_with_data=dt.date(2026, 12, 22),
        mean_per_day=57.0,
        busiest_day=92 if per_day else 0,
        busiest_day_date=dt.date(2026, 12, 21) if per_day else None,
        per_day=per_day,
        product_mix=[("GSLC", 57), ("RSLC", 57)],
        level_mix=[("L1", 57), ("L2", 57)],
        beam_mix=[("10 MHz, dual-pol VV/VH", 114)],
        polarization_mix=[("VV", 57), ("VH", 57)],
        geom_total=114,
        geom_missing=0,
        geom_land=10,
        geom_ocean=104,
    )


def test_polarization_counts_reads_parquet_arrays() -> None:
    """Regression: numpy arrays (Parquet list columns) were ignored, the panel said "No data"."""
    frame = pd.DataFrame(
        {"polarization": [np.array(["HH", "HV"]), ["HH", "HV"], np.array(["HH"]), None]}
    )
    assert report._polarization_counts(frame) == [("HH/HV", 2), ("HH", 1)]


def test_mix_section_is_text() -> None:
    text = report._mix_section([("Beam <mode>", [("37 MHz", 3), ("10 MHz", 1)]), ("Empty", [])])
    assert "<img" not in text
    assert "Beam &lt;mode&gt;" in text
    assert "75.0%" in text
    assert "No data" in text

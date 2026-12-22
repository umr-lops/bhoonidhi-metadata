"""Tests of the HTML report figures (regression guards for the matplotlib helpers)."""

from __future__ import annotations

import datetime as dt
from collections.abc import Generator

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import pytest

from bhoonidhi_metadata import report


@pytest.fixture(autouse=True)
def _close_figures() -> Generator[None, None, None]:
    yield
    plt.close("all")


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


def test_fig_volume_renders_without_overflow() -> None:
    """The x-axis must use matplotlib date units, not raw epoch seconds.

    Regression: plotting Unix-seconds timestamps under a DateFormatter raised
    ``OverflowError: int too big to convert`` when the ticks were rendered.
    """
    matplotlib.use("Agg")
    fig, _ax = plt.subplots(figsize=(9, 4.5))
    try:
        # Force tick labels so the date formatter actually runs (the failure path).
        report._fig_volume(_stats_with_per_day())
        fig.canvas.draw()
    finally:
        plt.close(fig)


def test_fig_volume_empty() -> None:
    matplotlib.use("Agg")
    fig, _ax = plt.subplots(figsize=(9, 4.5))
    try:
        report._fig_volume(_stats_with_per_day(per_day=[]))
    finally:
        plt.close(fig)


def test_fig_map_handles_multipolygon_and_point() -> None:
    """The world map must render Polygon, MultiPolygon and Point footprints.

    Regression: a MultiPolygon footprint raised ``AttributeError: 'MultiPolygon'
    object has no attribute 'x'`` (the non-Polygon branch assumed a Point).
    """
    matplotlib.use("Agg")
    frame = pd.DataFrame(
        {
            "geometry": [
                "MULTIPOLYGON (((0 0, 1 0, 1 1, 0 0)), ((2 2, 3 2, 3 3, 2 2)))",
                "POINT (5 5)",
                "POLYGON ((10 10, 11 10, 11 11, 10 10))",
            ],
            "product_type": ["RSLC", "GSLC", "RSLC"],
        }
    )
    fig, _ax = plt.subplots(figsize=(9, 4.5))
    try:
        report._fig_map(frame)
        fig.canvas.draw()
    finally:
        plt.close(fig)

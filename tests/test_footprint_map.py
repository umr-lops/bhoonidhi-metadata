"""Tests of the interactive footprint map (frame grouping, outlines, embedding)."""

from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd
import pytest

from bhoonidhi_metadata import footprint_map, report
from tests.conftest import make_catalog_frame

_NAME = "NISAR_S{level}_PR_{product}_{cycle}_098_A_019_3700_DHNA_A_20260714T234059_x_001"


def _catalog() -> pd.DataFrame:
    """Two cycles of one frame (RSLC twice, GSLC once), the second footprint being larger."""
    frame = make_catalog_frame(rows=3)
    frame["granule_id"] = [
        _NAME.format(level=1, product="RSLC", cycle="025"),
        _NAME.format(level=1, product="RSLC", cycle="026"),
        _NAME.format(level=2, product="GSLC", cycle="026"),
    ]
    frame.loc[1, "geometry"] = "POLYGON ((10 45, 12 45, 12 46, 10 46, 10 45))"
    frame["beam_mode"] = "37 MHz, dual-pol HH/HV"
    frame["product_type"] = ["RSLC", "RSLC", "GSLC"]
    frame["processing_level"] = ["L1", "L1", "L2"]
    frame["polarization"] = [np.array(["HH", "HV"])] * 3
    return frame


def test_build_map_data_groups_by_frame() -> None:
    data = footprint_map.build_map_data(_catalog())
    assert data["products"] == ["GSLC", "RSLC"]
    assert len(data["frames"]) == 1
    track, direction, number, outline, counts = data["frames"][0]
    assert (track, direction, number) == ("098", "A", "019")
    assert max(lon for _lat, lon in outline) == 12.0  # the largest footprint is drawn
    assert counts == [[0, 0, 1, "2026-07-18", "2026-07-18"], [0, 1, 2, "2026-07-18", "2026-07-18"]]


@pytest.mark.parametrize(
    "wkt",
    [
        "POLYGON ((-191 0, -189 0, -189 1, -191 1, -191 0))",
        # As served by the API: the same ring again, shifted by 360 degrees.
        "MULTIPOLYGON (((169 0, 171 0, 171 1, 169 1, 169 0), "
        "(-191 0, -189 0, -189 1, -191 1, -191 0)))",
    ],
)
def test_outline_near_dateline(wkt: str) -> None:
    frame = _catalog().head(1)
    frame["geometry"] = wkt
    outline = footprint_map.build_map_data(frame)["frames"][0][3]
    assert sorted({lon for _lat, lon in outline}) == [169.0, 171.0]


def test_unnamed_granules_and_points() -> None:
    frame = _catalog()
    frame["granule_id"] = ["a", "b", "c"]
    frame.loc[2, "geometry"] = "POINT (5 5)"
    assert len(footprint_map.build_map_data(frame)["frames"]) == 2


def test_report_embeds_map() -> None:
    frame = _catalog()
    stats = report._summarize(frame, [], [3], [10], "NISAR")
    page = report.render_report_html(stats, catalog=frame)
    match = re.search(r'id="fp-data">(.*?)</script>', page, re.S)
    assert match is not None
    assert len(json.loads(match[1])["frames"]) == 1
    assert "strict-origin-when-cross-origin" in page
    assert "could not be rendered" not in page


def test_empty_map() -> None:
    assert "No footprint" in footprint_map.render_map(_catalog().head(0))

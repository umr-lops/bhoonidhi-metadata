"""Tests of the NISAR × tropical-cyclone colocation (tracks, distances, thresholds)."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from bhoonidhi_metadata import cyclones
from tests.conftest import make_catalog_frame


def _tracks(rows: list[tuple[str, str, str, float, float]]) -> pd.DataFrame:
    """Build a track DataFrame from (sid, name, date, lon, lat) rows."""
    frame = pd.DataFrame(rows, columns=["sid", "name", "date", "lon", "lat"])
    frame["date"] = pd.to_datetime(frame["date"], utc=True)
    result: pd.DataFrame = frame
    return result


def test_colocate_point_in_footprint() -> None:
    catalog = make_catalog_frame(rows=1)
    tracks = _tracks([("al022026", "Testcyc", "2026-07-18T12:30:00", 10.5, 45.5)])
    result = cyclones.colocate(catalog, tracks, max_dist_km=100.0, max_dt_hours=6.0)
    frame = result.colocations
    assert len(frame) == 1
    row = frame.iloc[0]
    assert row["cyclone_name"] == "Testcyc"
    assert row["cyclone_year"] == 2026
    assert row["sid"] == "al022026"
    assert row["dtk_min_dist_km"] == 0.0
    # Granule center (12:00 + 15 min stop / 2 = 12:07:30), track point 12:30 → -22.5 min
    # (-0.375 h), rounded to 2 decimals in the table.
    assert row["dtk_dt_min"] == pytest.approx(-0.38, abs=0.005)
    assert result.n_granules == 1
    assert result.n_cyclones == 1
    assert result.catalog_span == (dt.date(2026, 7, 18), dt.date(2026, 7, 18))


def test_colocate_distance_outside_threshold() -> None:
    catalog = make_catalog_frame(rows=1)
    # ~800 km east of the footprint (at 45°N, 1° lon ≈ 78.7 km).
    tracks = _tracks([("al022026", "Testcyc", "2026-07-18T12:30:00", 20.0, 45.5)])
    result = cyclones.colocate(catalog, tracks, max_dist_km=100.0, max_dt_hours=6.0)
    assert result.colocations.empty


def test_colocate_boundary_distance() -> None:
    catalog = make_catalog_frame(rows=1)
    # Just outside the eastern edge (lon 11) of the footprint: 0.1° lon ≈ 7.9 km at 45°N.
    tracks = _tracks([("al022026", "Testcyc", "2026-07-18T12:30:00", 11.1, 45.5)])
    result = cyclones.colocate(catalog, tracks, max_dist_km=100.0, max_dt_hours=6.0)
    assert len(result.colocations) == 1
    assert result.colocations.iloc[0]["dtk_min_dist_km"] == pytest.approx(7.9, abs=0.2)


def test_colocate_time_outside_threshold() -> None:
    catalog = make_catalog_frame(rows=1)
    tracks = _tracks([("al022026", "Testcyc", "2026-07-20T00:00:00", 10.5, 45.5)])
    result = cyclones.colocate(catalog, tracks, max_dist_km=100.0, max_dt_hours=6.0)
    assert result.colocations.empty


def test_colocate_empty_inputs() -> None:
    catalog = make_catalog_frame(rows=1)
    empty = _tracks([])
    empty = empty.iloc[0:0]
    result = cyclones.colocate(catalog, empty)
    assert result.colocations.empty
    assert result.n_cyclones == 0


def test_colocate_unparseable_granules_skipped() -> None:
    frame = make_catalog_frame(rows=1)
    frame.loc[0, "granule_id"] = "GRANULE_000"  # not a NISAR name: datatake_id stays empty
    tracks = _tracks([("al022026", "Testcyc", "2026-07-18T12:30:00", 10.5, 45.5)])
    result = cyclones.colocate(frame, tracks, max_dist_km=100.0, max_dt_hours=6.0)
    assert len(result.colocations) == 1
    assert result.colocations.iloc[0]["datatake_id"] is None or pd.isna(
        result.colocations.iloc[0]["datatake_id"]
    )


def test_colocate_multiple_cyclones_sorted() -> None:
    catalog = make_catalog_frame(rows=1)
    tracks = _tracks(
        [
            ("al032026", "Zeta", "2026-07-18T12:30:00", 10.9, 45.9),  # farther
            ("al022026", "Alpha", "2026-07-18T12:30:00", 10.5, 45.5),  # inside
        ]
    )
    result = cyclones.colocate(catalog, tracks, max_dist_km=200.0, max_dt_hours=6.0)
    names = list(result.colocations["cyclone_name"])
    assert names == ["Alpha", "Zeta"]


def test_colocate_old_point_inside_does_not_hide_other_cyclone() -> None:
    """A cyclone that crossed the footprint weeks earlier must not mask a current one."""
    catalog = make_catalog_frame(rows=1)
    tracks = _tracks(
        [
            ("al012026", "Old", "2026-06-01T12:00:00", 10.5, 45.5),
            ("al022026", "Current", "2026-07-18T12:30:00", 11.1, 45.5),
        ]
    )
    result = cyclones.colocate(catalog, tracks, max_dist_km=100.0, max_dt_hours=6.0)
    assert list(result.colocations["cyclone_name"]) == ["Current"]


def test_colocate_inside_cyclone_does_not_hide_neighbour() -> None:
    catalog = make_catalog_frame(rows=1)
    tracks = _tracks(
        [
            ("al012026", "Inside", "2026-07-18T12:00:00", 10.5, 45.5),
            ("al022026", "Near", "2026-07-18T12:30:00", 11.1, 45.5),
        ]
    )
    result = cyclones.colocate(catalog, tracks, max_dist_km=100.0, max_dt_hours=6.0)
    assert list(result.colocations["cyclone_name"]) == ["Inside", "Near"]


def test_colocate_thresholds_apply_to_the_same_point() -> None:
    """Close in space at one date and close in time far away is not a colocation."""
    catalog = make_catalog_frame(rows=1)
    tracks = _tracks(
        [
            ("al022026", "Testcyc", "2026-07-14T12:00:00", 11.1, 45.5),  # near, 4 days before
            ("al022026", "Testcyc", "2026-07-18T12:00:00", 14.0, 45.5),  # in time, ~236 km
        ]
    )
    result = cyclones.colocate(catalog, tracks, max_dist_km=100.0, max_dt_hours=6.0)
    assert result.colocations.empty
    wider = cyclones.colocate(catalog, tracks, max_dist_km=300.0, max_dt_hours=6.0)
    assert wider.colocations.iloc[0]["dtk_min_dist_km"] == pytest.approx(234, abs=4)


@pytest.mark.parametrize(("lon", "expected"), [(-179.5, 0.0), (-178.9, 11.1), (179.5, 0.0)])
def test_colocate_across_dateline(lon: float, expected: float) -> None:
    """Footprints crossing the dateline are written with longitudes beyond 180."""
    catalog = make_catalog_frame(rows=1)
    catalog.loc[0, "geometry"] = "POLYGON ((179 0, 181 0, 181 1, 179 1, 179 0))"
    tracks = _tracks([("wp022026", "Testcyc", "2026-07-18T12:30:00", lon, 0.5)])
    result = cyclones.colocate(catalog, tracks, max_dist_km=100.0, max_dt_hours=6.0)
    assert len(result.colocations) == 1
    assert result.colocations.iloc[0]["dtk_min_dist_km"] == pytest.approx(expected, abs=0.2)


def test_write_reports(tmp_path: Path) -> None:
    catalog = make_catalog_frame(rows=1)
    tracks = _tracks([("al022026", "Testcyc", "2026-07-18T12:30:00", 10.5, 45.5)])
    result = cyclones.colocate(catalog, tracks, max_dist_km=100.0, max_dt_hours=6.0)
    html_file = tmp_path / "report.html"
    csv_file = tmp_path / "colocs.csv"
    cyclones.write_cyclone_report(result, tracks, html_file, csv_file=csv_file)
    text = html_file.read_text(encoding="utf-8")
    assert "<!doctype html>" in text
    assert "Testcyc" in text
    csv_text = csv_file.read_text(encoding="utf-8")
    header = csv_text.splitlines()[0]
    assert (
        header == "granule_id,cyclone_name,cyclone_year,sid,datatake_id,dtk_min_dist_km,dtk_dt_min"
    )
    assert "Testcyc" in csv_text


def test_fetch_tracks_parses_csv(monkeypatch: pytest.MonkeyPatch) -> None:
    csv_body = "sid,name,date,source,wind_speed,file,geometry,lon,lat\n"
    csv_body += "al022026,Testcyc,2026-07-18T12:00:00,atcf,50,f1,POINT(10 45),10,45\n"

    class FakeResponse:
        status_code = 200
        text = csv_body

    def fake_get(url: str, params: dict[str, Any] | None = None, **kwargs: Any) -> FakeResponse:
        assert url == cyclones.DEFAULT_TRACKS_URL
        assert params is not None
        assert params["min_date"] == "2026-07-14"
        assert params["source"] == "atcf"
        return FakeResponse()

    monkeypatch.setattr("bhoonidhi_metadata.cyclones.requests.get", fake_get)
    frame = cyclones.fetch_tracks(dt.date(2026, 7, 14), dt.date(2026, 7, 21))
    assert list(frame.columns) == ["sid", "name", "date", "lon", "lat"]
    assert len(frame) == 1
    assert frame.iloc[0]["lon"] == 10.0
    assert frame["date"].iloc[0] == pd.Timestamp("2026-07-18 12:00:00", tz="UTC")


def test_fetch_tracks_http_error(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeResponse:
        status_code = 500
        text = "boom"

    monkeypatch.setattr("bhoonidhi_metadata.cyclones.requests.get", lambda *a, **k: FakeResponse())
    with pytest.raises(cyclones.TracksError, match="500"):
        cyclones.fetch_tracks(dt.date(2026, 7, 14), dt.date(2026, 7, 15))


def test_haversine_known_distance() -> None:
    # 1° of latitude ≈ 111.19 km.
    zero = np.array([0.0])
    d = cyclones._haversine_km_matrix(zero, zero, np.array([0.0, 0.0]), np.array([1.0, 0.0]))
    assert d[0, 0] == pytest.approx(111.19, abs=0.5)
    assert d[0, 1] == 0.0


def test_cyclone_year_from_sid() -> None:
    assert cyclones._cyclone_year("al022026") == 2026
    assert cyclones._cyclone_year("weird") == "weird"

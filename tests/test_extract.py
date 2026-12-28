"""Tests of the STAC-item → DataFrame extraction."""

from __future__ import annotations

import datetime as dt
from typing import Any

import pandas as pd
import pytest

from bhoonidhi_metadata import extract
from bhoonidhi_metadata.profiles import UnknownMissionError


def test_columns_and_order(sample_items: list[dict[str, Any]]) -> None:
    frame = extract.to_dataframe(sample_items, mission="NISAR")
    assert list(frame.columns) == list(extract.COLUMNS)
    assert len(frame) == 3


def test_rslc_row_values(sample_items: list[dict[str, Any]]) -> None:
    frame = extract.to_dataframe(sample_items, mission="NISAR")
    row = frame.iloc[0]
    assert row["granule_id"].startswith("NISAR_S1_PR_RSLC_")
    assert row["platform"] == "NISAR"
    assert row["product_type"] == "RSLC"
    assert row["processing_level"] == "L1"
    assert row["polarization"] == ["VH", "VV"]
    assert row["beam_mode"] == "10 MHz, dual-pol VV/VH"
    assert row["start_time"] == pd.Timestamp("2026-12-22 01:27:12", tz="UTC")
    assert row["stop_time"] == pd.Timestamp("2026-12-22 01:27:25", tz="UTC")
    assert row["geometry"].startswith("POLYGON")


def test_gslc_row_values(sample_items: list[dict[str, Any]]) -> None:
    frame = extract.to_dataframe(sample_items, mission="NISAR")
    row = frame.iloc[1]
    assert row["product_type"] == "GSLC"
    assert row["processing_level"] == "L2"


def test_compact_pol_row(sample_items: list[dict[str, Any]]) -> None:
    frame = extract.to_dataframe(sample_items, mission="NISAR")
    row = frame.iloc[2]
    assert row["polarization"] == ["RH", "RV"]
    assert row["beam_mode"] == "25 MHz, compact-pol RH/RV"


def test_datetime_columns_are_utc(sample_items: list[dict[str, Any]]) -> None:
    frame = extract.to_dataframe(sample_items, mission="NISAR")
    for column in ("start_time", "stop_time"):
        dtype = frame[column].dtype
        assert isinstance(dtype, pd.DatetimeTZDtype)
        assert dtype.tz == dt.timezone.utc


def test_empty_input() -> None:
    frame = extract.to_dataframe([], mission="NISAR")
    assert frame.empty
    assert list(frame.columns) == list(extract.COLUMNS)


def test_missing_fields_degrade_to_empty() -> None:
    items: list[dict[str, Any]] = [
        {
            "id": "NOT_A_NISAR_NAME",
            "collection": "NISAR_SSAR_RSLC",
            "geometry": None,
            "properties": {},
        }
    ]
    frame = extract.to_dataframe(items, mission="NISAR")
    row = frame.iloc[0]
    assert row["granule_id"] == "NOT_A_NISAR_NAME"
    assert row["geometry"] is None or pd.isna(row["geometry"])
    assert row["start_time"] is None or pd.isna(row["start_time"])
    assert row["stop_time"] is None or pd.isna(row["stop_time"])
    assert row["polarization"] is None or pd.isna(row["polarization"])
    assert row["beam_mode"] is None or pd.isna(row["beam_mode"])
    # product_type still comes from the collection id.
    assert row["product_type"] == "RSLC"
    assert row["processing_level"] == "L1"


def test_unknown_collection_yields_empty_product_type() -> None:
    items = [
        {
            "id": "NISAR_S1_PR_RIFG_038_156_A_147_1000_DVNA_A_"
            "20261222T012712_20261222T012725_P00500_N_P_I_001",
            "collection": "NISAR_SSAR_RIFG",  # suffix not in the profile's supported products
            "geometry": {
                "type": "Polygon",
                "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 0]]],
            },
            "properties": {"datetime": "2026-12-22T01:27:12Z", "Polarization": "DV"},
        }
    ]
    frame = extract.to_dataframe(items, mission="NISAR")
    assert frame.iloc[0]["product_type"] is None or pd.isna(frame.iloc[0]["product_type"])
    assert frame.iloc[0]["processing_level"] is None or pd.isna(frame.iloc[0]["processing_level"])


def test_unknown_mission_raises() -> None:
    with pytest.raises(UnknownMissionError):
        extract.to_dataframe([], mission="BIOMASS")


def test_malformed_geometry_degrades() -> None:
    items = [
        {
            "id": "NISAR_S1_PR_RSLC_038_156_A_147_1000_DVNA_A_"
            "20261222T012712_20261222T012725_P00500_N_P_I_001",
            "collection": "NISAR_SSAR_RSLC",
            "geometry": {"type": "Polygon", "coordinates": "not-a-ring"},
            "properties": {"datetime": "2026-12-22T01:27:12Z", "Polarization": "DV"},
        }
    ]
    frame = extract.to_dataframe(items, mission="NISAR")
    assert frame.iloc[0]["geometry"] is None or pd.isna(frame.iloc[0]["geometry"])

"""Tests of the interactive daily chart data and its HTML fragment."""

from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd

from bhoonidhi_metadata.daily_chart import build_daily_data, render_daily_chart


def _catalog() -> pd.DataFrame:
    times = ["2026-12-20T23:59:59Z", "2026-12-22T00:00:00Z", "2026-12-22T10:00:00Z"]
    return pd.DataFrame(
        {
            "start_time": pd.to_datetime(times, utc=True),
            "beam_mode": ["37 MHz", "10 MHz", None],
            "polarization": [np.array(["HH", "HV"]), np.array(["HH"]), ["HH", "HV"]],
            "product_type": ["RSLC", "GSLC", "RSLC"],
        }
    )


def test_counts_per_day_and_value() -> None:
    data = build_daily_data(_catalog())
    assert (data["start"], data["days"]) == ("2026-12-20", 3)
    series = {a["label"]: {s["name"]: s["counts"] for s in a["series"]} for a in data["attributes"]}
    assert series["Polarization"] == {"HH": [0, 0, 1], "HH/HV": [1, 0, 1]}
    assert series["Product type"] == {"GSLC": [0, 0, 1], "RSLC": [1, 0, 1]}
    assert series["Beam / mode"] == {"10 MHz": [0, 0, 1], "37 MHz": [1, 0, 0], "Unknown": [0, 0, 1]}


def test_rare_values_are_folded_into_other() -> None:
    names = [f"mode {i}" for i in range(12) for _ in range(20 - i)]
    times = pd.to_datetime(["2026-12-20T00:00:00Z"] * len(names), utc=True)
    data = build_daily_data(pd.DataFrame({"start_time": times, "beam_mode": names}))
    series = data["attributes"][0]["series"]
    assert [s["name"] for s in series] == [f"mode {i}" for i in range(7)] + ["Other"]
    assert sum(sum(s["counts"]) for s in series) == len(names)
    assert len({s["color"] for s in series}) == 8


def test_fragment_embeds_safe_json() -> None:
    catalog = _catalog().assign(product_type="</script><b>")
    page = render_daily_chart(catalog)
    match = re.search(r'id="dc-data">(.*?)</script>', page, re.S)
    assert match is not None
    assert json.loads(match[1]) == build_daily_data(catalog)


def test_empty_catalog() -> None:
    assert "No per-day data" in render_daily_chart(pd.DataFrame())

"""Tests of the search wrapper (collection filtering, WKT → GeoJSON, client wiring)."""

from __future__ import annotations

import datetime as dt
from typing import Any

import pytest

from bhoonidhi_metadata import search as search_module
from bhoonidhi_metadata.config import Config


class StubClient:
    """Records the arguments of every ``search`` call and returns a fixed item list."""

    def __init__(self, items: list[dict[str, Any]] | None = None) -> None:
        self.items = items or []
        self.calls: list[dict[str, Any]] = []

    def search(self, **kwargs: Any) -> list[dict[str, Any]]:
        self.calls.append(kwargs)
        return list(self.items)


def test_search_passes_profile_collections() -> None:
    client = StubClient()
    items = search_module.search(
        client, "NISAR", dt.date(2026, 7, 14), dt.date(2026, 7, 14)  # type: ignore[arg-type]
    )
    assert items == []
    call = client.calls[0]
    assert call["collections"] == ["NISAR_SSAR_RSLC", "NISAR_SSAR_GSLC"]
    assert call["start"] == dt.date(2026, 7, 14)
    assert call["end"] == dt.date(2026, 7, 14)
    assert call["limit"] == 500


def test_search_restricted_product_types_narrow_collections() -> None:
    client = StubClient()
    search_module.search(
        client,  # type: ignore[arg-type]
        "NISAR",
        dt.date(2026, 7, 14),
        dt.date(2026, 7, 14),
        product_types=["RSLC"],
    )
    assert client.calls[0]["collections"] == ["NISAR_SSAR_RSLC"]


def test_search_unknown_product_type_raises() -> None:
    client = StubClient()
    with pytest.raises(ValueError, match="No collection"):
        search_module.search(
            client,  # type: ignore[arg-type]
            "NISAR",
            dt.date(2026, 7, 14),
            dt.date(2026, 7, 14),
            product_types=["GRD"],
        )


def test_search_intersects_wkt_becomes_geojson() -> None:
    client = StubClient()
    wkt = "POLYGON ((10 45, 11 45, 11 46, 10 46, 10 45))"
    search_module.search(
        client,  # type: ignore[arg-type]
        "NISAR",
        dt.date(2026, 7, 14),
        dt.date(2026, 7, 14),
        intersects_with=wkt,
    )
    intersects = client.calls[0]["intersects"]
    assert intersects["type"] == "Polygon"
    assert tuple(intersects["coordinates"][0][0]) == (10.0, 45.0)


def test_search_unknown_mission_raises() -> None:
    client = StubClient()
    from bhoonidhi_metadata.profiles import UnknownMissionError

    with pytest.raises(UnknownMissionError):
        search_module.search(
            client, "BIOMASS", dt.date(2026, 7, 14), dt.date(2026, 7, 14)  # type: ignore[arg-type]
        )


def test_build_client_requires_credentials(tmp_path: Any) -> None:
    config = Config(output_dir=tmp_path)
    with pytest.raises(ValueError, match="credentials"):
        search_module.build_client(config)


def test_build_client_wires_token_cache(tmp_path: Any) -> None:
    creds = tmp_path / "credentials.yaml"
    creds.write_text("user_id: u\npassword: p\n", encoding="utf-8")
    config = Config(output_dir=tmp_path, credentials=creds)
    client = search_module.build_client(config)
    assert client._tokens.cache_path == tmp_path / ".credentials.token.json"

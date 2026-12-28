"""Tests of the YAML configuration loading and validation."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from bhoonidhi_metadata.config import Config, config_from_yaml


def _write(path: Path, document: dict[str, Any]) -> Path:
    path.write_text(yaml.safe_dump(document), encoding="utf-8")
    return path


def test_minimal_config(tmp_path: Path) -> None:
    path = _write(tmp_path / "c.yaml", {"output_dir": "/data/out"})
    config = config_from_yaml(path)
    assert config.mission == "NISAR"
    assert config.output_dir == Path("/data/out")
    assert config.date_range is None
    assert config.overwrite is False
    assert config.base_url == "https://bhoonidhi-api.nrsc.gov.in"
    assert config.max_results == 500


def test_full_config(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "c.yaml",
        {
            "mission": "NISAR",
            "output_dir": "/data/out",
            "log_level": "DEBUG",
            "date_range": ["2026-07-14", "2026-07-20"],
            "ocean_wkt": "POLYGON((-180 -90, 180 -90, 180 90, -180 90, -180 -90))",
            "processing_levels": ["RSLC"],
            "max_results": 250,
            "overwrite": True,
            "base_url": "https://stub.test",
            "credentials": "/config/credentials.yaml",
            "token_cache": "/config/.token.json",
        },
    )
    config = config_from_yaml(path)
    assert config.date_range == (dt.date(2026, 7, 14), dt.date(2026, 7, 20))
    assert config.processing_levels == ["RSLC"]
    assert config.overwrite is True
    assert config.max_results == 250
    assert config.credentials == Path("/config/credentials.yaml")
    assert config.token_cache == Path("/config/.token.json")


def test_overrides_win_over_file(tmp_path: Path) -> None:
    path = _write(tmp_path / "c.yaml", {"output_dir": "/data/file", "overwrite": False})
    config = config_from_yaml(path, output_dir=Path("/data/cli"), overwrite=True)
    assert config.output_dir == Path("/data/cli")
    assert config.overwrite is True
    # A None override must NOT clobber a file value.
    config2 = config_from_yaml(path, output_dir=None)
    assert config2.output_dir == Path("/data/file")


def test_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        config_from_yaml(tmp_path / "absent.yaml")


def test_non_mapping_document(tmp_path: Path) -> None:
    path = tmp_path / "c.yaml"
    path.write_text("- a\n- b\n", encoding="utf-8")
    with pytest.raises(ValidationError, match="mapping"):
        config_from_yaml(path)


def test_unknown_key_rejected(tmp_path: Path) -> None:
    path = _write(tmp_path / "c.yaml", {"output_dir": "/d", "bogus_key": 1})
    with pytest.raises(ValidationError, match="bogus_key"):
        config_from_yaml(path)


def test_bad_date_range_rejected(tmp_path: Path) -> None:
    path = _write(tmp_path / "c.yaml", {"output_dir": "/d", "date_range": ["soon", "later"]})
    with pytest.raises(ValidationError):
        config_from_yaml(path)


def test_max_results_bounds(tmp_path: Path) -> None:
    path = _write(tmp_path / "c.yaml", {"output_dir": "/d", "max_results": 9999})
    with pytest.raises(ValidationError):
        config_from_yaml(path)


def test_config_is_frozen(tmp_path: Path) -> None:
    config = Config(output_dir=Path("/d"))
    with pytest.raises(ValidationError):
        config.mission = "BIOMASS"


def test_mission_profile_property(tmp_path: Path) -> None:
    config = Config(output_dir=Path("/d"))
    assert config.mission_profile.name == "NISAR"

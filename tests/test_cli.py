"""Tests of the CLI (argument handling, exit codes, subcommand wiring)."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import yaml

from bhoonidhi_metadata import cli
from tests.conftest import make_catalog_frame

# --- argument / usage errors (exit code 2) -------------------------------------


def test_harvest_bad_start_date(tmp_path: Path) -> None:
    assert cli.main(["harvest", "--outputdir", str(tmp_path), "--start", "not-a-date"]) == 2


def test_harvest_stop_without_start(tmp_path: Path) -> None:
    assert cli.main(["harvest", "--outputdir", str(tmp_path), "--stop", "2026-01-02"]) == 2


def test_harvest_inverted_window(tmp_path: Path) -> None:
    assert (
        cli.main(
            [
                "harvest",
                "--outputdir",
                str(tmp_path),
                "--start",
                "2026-01-02",
                "--stop",
                "2026-01-01",
            ]
        )
        == 2
    )


def test_harvest_unknown_mission(tmp_path: Path) -> None:
    assert (
        cli.main(
            [
                "harvest",
                "--mission",
                "BIOMASS",
                "--outputdir",
                str(tmp_path),
                "--start",
                "2026-01-01",
            ]
        )
        == 2
    )


def test_harvest_no_window(tmp_path: Path) -> None:
    assert cli.main(["harvest", "--outputdir", str(tmp_path)]) == 2


def test_harvest_no_credentials(tmp_path: Path) -> None:
    assert (
        cli.main(
            [
                "harvest",
                "--outputdir",
                str(tmp_path),
                "--start",
                "2026-01-01",
            ]
        )
        == 2
    )


def test_harvest_missing_conf(tmp_path: Path) -> None:
    assert (
        cli.main(
            [
                "harvest",
                "--outputdir",
                str(tmp_path),
                "--start",
                "2026-01-01",
                "--conf",
                str(tmp_path / "absent.yaml"),
            ]
        )
        == 2
    )


def test_report_missing_catalog(tmp_path: Path) -> None:
    assert (
        cli.main(
            [
                "report",
                "--catalogdir",
                str(tmp_path / "absent"),
                "--outputfile",
                str(tmp_path / "r.html"),
            ]
        )
        == 2
    )


def test_dashboard_missing_config(tmp_path: Path) -> None:
    assert (
        cli.main(
            [
                "dashboard",
                "--config",
                str(tmp_path / "absent.yaml"),
                "--outputfile",
                str(tmp_path / "d.html"),
            ]
        )
        == 2
    )


def test_cyclones_missing_catalog(tmp_path: Path) -> None:
    assert (
        cli.main(
            [
                "cyclones",
                "--catalogdir",
                str(tmp_path / "absent"),
                "--outputfile",
                str(tmp_path / "c.html"),
            ]
        )
        == 2
    )


# --- report (exit code 0) --------------------------------------------------------


def test_report_end_to_end(tmp_path: Path, sample_frame: pd.DataFrame) -> None:
    from bhoonidhi_metadata import export

    export.write_daily_parquet(sample_frame, tmp_path, mission="NISAR")
    out = tmp_path / "report.html"
    assert cli.main(["report", "--catalogdir", str(tmp_path), "--outputfile", str(out)]) == 0
    assert out.exists()
    assert "<!doctype html>" in out.read_text(encoding="utf-8")


# --- dashboard (exit code 0) ------------------------------------------------------


def test_dashboard_end_to_end(tmp_path: Path) -> None:

    from bhoonidhi_metadata import export

    catalog_dir = tmp_path / "cat"
    frame = make_catalog_frame(rows=2)
    export.write_daily_parquet(frame, catalog_dir, mission="X")

    config = tmp_path / "dash.yaml"
    config.write_text(
        yaml.safe_dump({"catalogs": [{"name": "Cat", "parquet_dir": str(catalog_dir)}]}),
        encoding="utf-8",
    )
    out = tmp_path / "dash.html"
    assert cli.main(["dashboard", "--config", str(config), "--outputfile", str(out)]) == 0
    assert "Metadata catalogs" in out.read_text(encoding="utf-8")


# --- cyclones (exit code 0) ---------------------------------------------------------


def test_cyclones_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from bhoonidhi_metadata import export

    catalog_dir = tmp_path / "cat"
    export.write_daily_parquet(make_catalog_frame(rows=1), catalog_dir, mission="X")

    def fake_fetch(min_date: dt.date, max_date: dt.date, **kwargs: Any) -> pd.DataFrame:
        frame = pd.DataFrame(
            {
                "sid": ["al022026"],
                "name": ["Testcyc"],
                "date": pd.to_datetime(["2026-07-18 12:30:00"], utc=True),
                "lon": [10.5],
                "lat": [45.5],
            }
        )
        result: pd.DataFrame = frame
        return result

    monkeypatch.setattr(cli, "fetch_tracks", fake_fetch)
    out = tmp_path / "cyc.html"
    csv = tmp_path / "cyc.csv"
    assert (
        cli.main(
            [
                "cyclones",
                "--catalogdir",
                str(catalog_dir),
                "--outputfile",
                str(out),
                "--csv",
                str(csv),
            ]
        )
        == 0
    )
    assert out.exists()
    assert csv.exists()
    assert "Testcyc" in out.read_text(encoding="utf-8")


def test_cyclones_track_fetch_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from bhoonidhi_metadata import export

    catalog_dir = tmp_path / "cat"
    export.write_daily_parquet(make_catalog_frame(rows=1), catalog_dir, mission="X")

    def broken_fetch(*args: Any, **kwargs: Any) -> pd.DataFrame:
        raise RuntimeError("no network")

    monkeypatch.setattr(cli, "fetch_tracks", broken_fetch)
    assert (
        cli.main(
            [
                "cyclones",
                "--catalogdir",
                str(catalog_dir),
                "--outputfile",
                str(tmp_path / "cyc.html"),
            ]
        )
        == 1
    )


# --- harvest (exit code 0, mocked API) ---------------------------------------------


def test_harvest_end_to_end_mocked(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    sample_items: list[dict[str, Any]],
) -> None:
    import bhoonidhi_metadata.search as search_module

    outdir = tmp_path / "out"
    conf = tmp_path / "conf.yaml"
    conf.write_text(
        yaml.safe_dump(
            {
                "output_dir": str(outdir),
                "credentials": "/fake/credentials.yaml",
            }
        ),
        encoding="utf-8",
    )

    search_calls: list[dt.date] = []

    def fake_search(
        client: Any, mission: str, start: dt.date, end: dt.date, **kwargs: Any
    ) -> list[dict[str, Any]]:
        search_calls.append(start)
        return list(sample_items)

    monkeypatch.setattr(search_module, "build_client", lambda config: object())
    monkeypatch.setattr(search_module, "search", fake_search)

    assert (
        cli.main(
            [
                "harvest",
                "--mission",
                "NISAR",
                "--outputdir",
                str(outdir),
                "--start",
                "2026-12-22",
                "--stop",
                "2026-12-23",
                "--conf",
                str(conf),
            ]
        )
        == 0
    )
    # Both days are searched; only the day matching the item's start_time is written.
    assert search_calls == [dt.date(2026, 12, 22), dt.date(2026, 12, 23)]
    files = sorted(p.name for p in outdir.glob("*.parquet"))
    assert files == ["NISAR_ocean_20261222.parquet"]
    frame = pd.read_parquet(outdir / "NISAR_ocean_20261222.parquet")
    assert len(frame) == 2  # the two 2026-12-22 items (the third belongs to 12-21)


def test_harvest_skips_existing_day(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    sample_items: list[dict[str, Any]],
) -> None:
    import bhoonidhi_metadata.search as search_module

    outdir = tmp_path / "out"
    conf = tmp_path / "conf.yaml"
    conf.write_text(
        yaml.safe_dump(
            {
                "output_dir": str(outdir),
                "credentials": "/fake/credentials.yaml",
            }
        ),
        encoding="utf-8",
    )
    search_calls: list[dt.date] = []

    def fake_search(
        client: Any, mission: str, start: dt.date, end: dt.date, **kwargs: Any
    ) -> list[dict[str, Any]]:
        search_calls.append(start)
        return list(sample_items)

    monkeypatch.setattr(search_module, "build_client", lambda config: object())
    monkeypatch.setattr(search_module, "search", fake_search)

    argv = [
        "harvest",
        "--mission",
        "NISAR",
        "--outputdir",
        str(outdir),
        "--start",
        "2026-12-22",
        "--stop",
        "2026-12-22",
        "--conf",
        str(conf),
    ]
    assert cli.main(argv) == 0
    assert len(search_calls) == 1

    # A second run without --overwrite must skip the day entirely (no new API call).
    assert cli.main(argv) == 0
    assert len(search_calls) == 1


def test_harvest_overwrite_reharvests(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    sample_items: list[dict[str, Any]],
) -> None:
    import bhoonidhi_metadata.search as search_module

    outdir = tmp_path / "out"
    conf = tmp_path / "conf.yaml"
    conf.write_text(
        yaml.safe_dump(
            {
                "output_dir": str(outdir),
                "credentials": "/fake/credentials.yaml",
            }
        ),
        encoding="utf-8",
    )
    search_calls: list[dt.date] = []

    def fake_search(
        client: Any, mission: str, start: dt.date, end: dt.date, **kwargs: Any
    ) -> list[dict[str, Any]]:
        search_calls.append(start)
        return list(sample_items)

    monkeypatch.setattr(search_module, "build_client", lambda config: object())
    monkeypatch.setattr(search_module, "search", fake_search)

    argv = [
        "harvest",
        "--mission",
        "NISAR",
        "--outputdir",
        str(outdir),
        "--start",
        "2026-12-22",
        "--stop",
        "2026-12-22",
        "--conf",
        str(conf),
    ]
    assert cli.main(argv) == 0
    assert cli.main(argv + ["--overwrite"]) == 0
    assert len(search_calls) == 2
    # The union merge must not duplicate granules.
    frame = pd.read_parquet(outdir / "NISAR_ocean_20261222.parquet")
    assert frame["granule_id"].is_unique


def test_harvest_error_day_returns_1(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import bhoonidhi_metadata.search as search_module

    outdir = tmp_path / "out"
    conf = tmp_path / "conf.yaml"
    conf.write_text(
        yaml.safe_dump(
            {
                "output_dir": str(outdir),
                "credentials": "/fake/credentials.yaml",
            }
        ),
        encoding="utf-8",
    )

    def broken_search(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        raise RuntimeError("API down")

    monkeypatch.setattr(search_module, "build_client", lambda config: object())
    monkeypatch.setattr(search_module, "search", broken_search)

    assert (
        cli.main(
            [
                "harvest",
                "--mission",
                "NISAR",
                "--outputdir",
                str(outdir),
                "--start",
                "2026-12-22",
                "--conf",
                str(conf),
            ]
        )
        == 1
    )

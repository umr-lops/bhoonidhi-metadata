"""Command-line interface for bhoonidhi-metadata.

Subcommands share the single ``bhoonidhi-metadata`` console script:

* ``harvest``   — query the Bhoonidhi API and write daily Parquet catalogs;
* ``report``    — render an HTML report on a directory of daily Parquet catalogs (read-only);
* ``cyclones``  — colocalize a NISAR catalog with tropical cyclone tracks (CyclObs API) and
                  render an HTML report (+ optional CSV);
* ``dashboard`` — render the index page over the Ifremer metadata catalogs.

Exit codes follow the metadata-asf convention: ``0`` success, ``1`` a runtime error,
``2`` invalid usage (bad arguments, unknown mission, missing input, …).
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import logging
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from pydantic import ValidationError
from tqdm import tqdm

from bhoonidhi_metadata import config as config_module
from bhoonidhi_metadata import dashboard, export, extract, report
from bhoonidhi_metadata import search as search_module
from bhoonidhi_metadata.cyclones import (
    DEFAULT_TRACKS_URL,
    colocate,
    fetch_tracks,
    write_cyclone_report,
)
from bhoonidhi_metadata.profiles import UnknownMissionError, get_profile
from bhoonidhi_metadata.utils import setup_logging

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level parser with the four subcommands.

    Returns:
        The argument parser. ``harvest`` carries ``--mission``, ``--outputdir``,
        ``--log-verbosity``, ``--start``, ``--stop``, ``--overwrite`` and ``--conf``;
        ``report`` adds ``--catalogdir`` and ``--outputfile``; ``cyclones`` adds
        ``--catalogdir``, ``--outputfile`` and ``--csv``; ``dashboard`` adds
        ``--config`` and ``--outputfile``.
    """
    parser = argparse.ArgumentParser(
        prog="bhoonidhi-metadata",
        description="Collect NISAR S-band metadata from the Bhoonidhi (NRSc) API as daily "
        "Parquet catalogs, and report on them.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    harvest = subparsers.add_parser(
        "harvest",
        help="Query the Bhoonidhi API and write daily Parquet catalogs.",
        description="Query the Bhoonidhi API and write daily Parquet catalogs.",
    )
    _add_harvest_args(harvest)

    rep = subparsers.add_parser(
        "report",
        help="Render an HTML report on a directory of daily Parquet catalogs.",
        description="Render a self-contained HTML report on a directory of daily Parquet "
        "catalogs (read-only, no API calls).",
    )
    rep.add_argument(
        "--catalogdir",
        type=Path,
        required=True,
        help="Directory holding the daily Parquet files to report on.",
    )
    rep.add_argument(
        "--outputfile",
        type=Path,
        default=Path("catalog_report.html"),
        help="Path of the HTML report to write (default: catalog_report.html).",
    )
    rep.add_argument(
        "--mission",
        default=None,
        help="Mission label for the report header (default: inferred from the data).",
    )
    _add_log_verbosity(rep)

    cyc = subparsers.add_parser(
        "cyclones",
        help="Colocalize a NISAR catalog with tropical cyclone tracks and render an HTML report.",
        description="Colocalize a directory of NISAR daily Parquet catalogs with the CyclObs "
        "ATCF tropical cyclone tracks, and render a self-contained HTML report (plus an "
        "optional CSV).",
    )
    cyc.add_argument(
        "--catalogdir",
        type=Path,
        required=True,
        help="Directory holding the NISAR daily Parquet files to match against the tracks.",
    )
    cyc.add_argument(
        "--outputfile",
        type=Path,
        default=Path("cyclone_colocations.html"),
        help="Path of the HTML report to write (default: cyclone_colocations.html).",
    )
    cyc.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="Optional path of the colocation CSV export.",
    )
    cyc.add_argument(
        "--tracks-url",
        default=None,
        help="CyclObs track endpoint (default: the public cyclobs.ifremer.fr API).",
    )
    cyc.add_argument(
        "--max-dist-km",
        type=float,
        default=1000.0,
        help="Spatial threshold in km (default: 1000).",
    )
    cyc.add_argument(
        "--max-dt-hours",
        type=float,
        default=72.0,
        help="Temporal threshold in hours on the |time offset| (default: 72).",
    )
    _add_log_verbosity(cyc)

    dash = subparsers.add_parser(
        "dashboard",
        help="Render the index page over the Ifremer metadata catalogs.",
        description="Render a self-contained HTML index page over every catalog listed in a "
        "YAML configuration (read-only, no Bhoonidhi API calls).",
    )
    dash.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Dashboard YAML configuration (a `catalogs` list).",
    )
    dash.add_argument(
        "--outputfile",
        type=Path,
        default=Path("metadata_dashboard.html"),
        help="Path of the HTML page to write (default: metadata_dashboard.html).",
    )
    _add_log_verbosity(dash)

    return parser


def _add_harvest_args(sub: argparse.ArgumentParser) -> None:
    """Register the harvest options on a (sub)parser."""
    sub.add_argument("--mission", default=None, help="Target mission (default: NISAR).")
    sub.add_argument(
        "--outputdir",
        type=Path,
        required=True,
        help="Directory the daily Parquet files are written to.",
    )
    _add_log_verbosity(sub)
    sub.add_argument(
        "--start",
        default=None,
        help="First day of the acquisition window, YYYY-MM-DD "
        "(required unless date_range is set in --conf).",
    )
    sub.add_argument(
        "--stop",
        default=None,
        help="Last day of the window, YYYY-MM-DD (inclusive; default: --start).",
    )
    sub.add_argument(
        "--overwrite",
        action="store_true",
        default=None,
        help="Re-harvest days whose Parquet file already exists and merge the fresh rows "
        "into the existing file (union, never dropping rows), instead of skipping them "
        "(default: skip, or the value of `overwrite` in --conf).",
    )
    sub.add_argument("--conf", type=Path, default=None, help="YAML configuration file.")


def _add_log_verbosity(sub: argparse.ArgumentParser) -> None:
    """Register the shared ``--log-verbosity`` flag on a (sub)parser."""
    sub.add_argument(
        "--log-verbosity",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default=None,
        help="Logging verbosity (default: INFO).",
    )


def main(argv: list[str] | None = None) -> int:
    """Entry point of the ``bhoonidhi-metadata`` console script.

    Args:
        argv: command-line tokens (defaults to ``sys.argv[1:]``); injected in tests.

    Returns:
        Process exit code: ``0`` on success; ``1`` on a runtime error; ``2`` for invalid
        usage (bad dates, unknown mission, missing input, …).
    """
    args = build_parser().parse_args(argv)
    if args.command == "report":
        return run_report(args)
    if args.command == "cyclones":
        return run_cyclones(args)
    if args.command == "dashboard":
        return run_dashboard(args)
    return run_harvest(args)


def run_report(args: argparse.Namespace) -> int:
    """Generate the HTML report from a catalog directory.

    Returns:
        ``0`` on success; ``2`` if the catalog directory is missing or holds no Parquet file;
        ``1`` on a genuine read error.
    """
    setup_logging(args.log_verbosity or "INFO")
    try:
        report.write_report(args.catalogdir, args.outputfile, mission=args.mission)
    except (FileNotFoundError, ValueError) as exc:
        logger.error("%s", exc)
        return 2
    except OSError as exc:
        logger.error("Report generation failed: %s", exc)
        return 1
    return 0


def run_dashboard(args: argparse.Namespace) -> int:
    """Render the index page over the configured catalogs.

    Returns:
        ``0`` on success; ``2`` on a missing/malformed configuration; ``1`` on a write error.
    """
    setup_logging(args.log_verbosity or "INFO")
    try:
        dashboard.write_dashboard(args.config, args.outputfile)
    except FileNotFoundError as exc:
        logger.error("%s", exc)
        return 2
    except ValueError as exc:
        logger.error("Invalid dashboard configuration: %s", exc)
        return 2
    except OSError as exc:
        logger.error("Dashboard generation failed: %s", exc)
        return 1
    return 0


def run_cyclones(args: argparse.Namespace) -> int:
    """Colocalize a NISAR catalog with the CyclObs tracks and write the report (+ CSV).

    Returns:
        ``0`` on success (an empty colocation set is legitimate and only logs a warning);
        ``2`` if the catalog directory is missing or holds no Parquet file; ``1`` on a track
        fetch or write error.
    """
    setup_logging(args.log_verbosity or "INFO")
    try:
        combined = report.read_catalog(args.catalogdir)
    except (FileNotFoundError, ValueError) as exc:
        logger.error("%s", exc)
        return 2
    if combined.empty:
        logger.warning("Catalog %s holds no row; nothing to colocalize.", args.catalogdir)
        return 0

    # The track window spans the catalog span, padded by the temporal threshold.
    times = combined["start_time"].dropna()
    pad = dt.timedelta(hours=args.max_dt_hours)
    min_date = (times.min() - pad).date()
    max_date = (times.max() + pad).date() + dt.timedelta(days=1)

    try:
        tracks = fetch_tracks(min_date, max_date, base_url=args.tracks_url or DEFAULT_TRACKS_URL)
    except Exception as exc:  # noqa: BLE001 - report the failure, keep the exit code stable.
        logger.error("Could not fetch cyclone tracks: %s", exc)
        return 1
    if tracks.empty:
        logger.warning(
            "No cyclone track points in %s..%s; nothing to colocalize.", min_date, max_date
        )
        return 0

    result = colocate(
        combined, tracks, max_dist_km=args.max_dist_km, max_dt_hours=args.max_dt_hours
    )
    try:
        write_cyclone_report(result, tracks, args.outputfile, csv_file=args.csv)
    except OSError as exc:
        logger.error("Could not write the cyclone report: %s", exc)
        return 1
    if result.colocations.empty:
        logger.warning("No granule is within the thresholds of any cyclone track.")
    return 0


def run_harvest(args: argparse.Namespace) -> int:
    """Run a full harvest: search, extract and write the daily Parquet catalogs.

    The requested window is harvested **sequentially, one calendar day at a time**: each day
    is searched, extracted and written on its own so a long span stays resumable and a
    failure on one day does not lose the days that came before it.

    Returns:
        ``0`` on success (a day that matched no product at all is legitimate); ``1`` when any
        error hits search, extraction or export; ``2`` for invalid usage such as bad date
        syntax or unknown mission.
    """
    setup_logging(args.log_verbosity or "INFO")

    try:
        start = _parse_cli_date(args.start, "--start")
        stop = _parse_cli_date(args.stop, "--stop")
    except ValueError as exc:
        logger.error("%s", exc)
        return 2

    if start is None and stop is not None:
        logger.error("--stop was given without --start; pass --start (YYYY-MM-DD).")
        return 2
    if stop is not None and start is not None and stop < start:
        logger.error("Invalid window: --start %s is after --stop %s.", start, stop)
        return 2

    try:
        config = _build_config(args, start, stop)
    except FileNotFoundError:
        logger.error("Configuration file not found: %s", args.conf)
        return 2
    except ValidationError as exc:
        logger.error("Invalid configuration:\n%s", exc)
        return 2

    setup_logging(config.log_level)

    try:
        get_profile(config.mission)
    except UnknownMissionError as exc:
        logger.error("%s", exc)
        return 2

    if config.date_range is None:
        logger.error(
            "No acquisition window given: pass --start (YYYY-MM-DD, plus an optional "
            "--stop), or set date_range in the configuration file."
        )
        return 2

    if config.credentials is None:
        logger.error(
            "No Bhoonidhi credentials configured: set `credentials` in the configuration "
            "file (see credentials.example.yaml)."
        )
        return 2

    try:
        config.output_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        logger.error("Cannot create output directory %s: %s", config.output_dir, exc)
        return 1
    return _run_sequential(config)


@contextlib.contextmanager
def _quiet(names: tuple[str, ...]) -> Iterator[None]:
    """Temporarily mute loggers (and propagate to their children) while a block runs."""
    loggers = [logging.getLogger(name) for name in names]
    saved = [(lg, lg.level) for lg in loggers]
    for lg in loggers:
        lg.setLevel(logging.CRITICAL)
    try:
        yield
    finally:
        for lg, level in saved:
            lg.setLevel(level)


def _run_sequential(config: config_module.Config) -> int:
    """Harvest ``config.date_range`` one calendar day at a time.

    For each day the Bhoonidhi API is searched, the result extracted to a DataFrame and
    written to its ``{mission}_ocean_YYYYMMDD.parquet`` file. A day whose file already exists
    is skipped unless ``config.overwrite`` is set, in which case the day is re-harvested and
    its fresh rows are **merged** into the existing Parquet (union, the fresh row wins a
    ``granule_id`` collision) instead of replacing it. A day that yields no product is a
    legitimate, quiet day; a day whose search/extraction/export raises is counted as an
    error and skipped so the rest of the window still runs.

    Returns:
        ``0`` when the window is processed (even if every day was empty); ``1`` when at least
        one day raised an error.
    """
    if config.date_range is None:  # defensive: run_harvest guards this already.
        logger.error("No acquisition window set; nothing to harvest.")
        return 1
    days = _iter_days(config.date_range[0], config.date_range[1])
    logger.info(
        "Harvesting %s: %s → %s (%d day(s)) → %s",
        config.mission,
        days[0],
        days[-1],
        len(days),
        config.output_dir,
    )
    total_records = 0
    written: list[Path] = []
    errors: list[str] = []

    try:
        client = search_module.build_client(config)
    except Exception as exc:  # noqa: BLE001 - surface a clear error, keep the exit code stable.
        logger.error("Could not initialize the Bhoonidhi client: %s", exc)
        return 1

    bar = tqdm(days, desc="Harvest", unit=" day", disable=not sys.stdout.isatty())
    with _quiet(
        (
            "bhoonidhi_metadata.search",
            "bhoonidhi_metadata.export",
            "bhoonidhi_metadata.extract",
            "bhoonidhi_metadata.client",
        )
    ):
        for day in bar:
            bar.set_description(f"Harvest {day:%Y-%m-%d}")
            target = config.output_dir / f"{config.mission}_ocean_{day:%Y%m%d}.parquet"
            if target.exists() and not config.overwrite:
                continue

            try:
                items = search_module.search(
                    client=client,
                    mission=config.mission,
                    start=day,
                    end=day,
                    intersects_with=config.ocean_wkt,
                    max_results=config.max_results,
                    product_types=config.processing_levels,
                )
                if not items:
                    continue
                frame = extract.to_dataframe(items, mission=config.mission)
                # Keep only the rows of the day being processed (a scene crossing UTC
                # midnight belongs to the day its start_time falls on).
                frame = frame[frame["start_time"].dt.date == day]
                if frame.empty:
                    continue
                written.extend(
                    export.write_daily_parquet(frame, config.output_dir, mission=config.mission)
                )
                total_records += int(len(frame))
            except Exception as exc:  # noqa: BLE001 - one bad day must not sink the run.
                logger.error("Harvest failed for %s: %s", day, exc)
                errors.append(f"{day}: {exc}")

    _log_summary(config.mission, total_records, written, len(days), errors)

    if errors:
        logger.error("%d day(s) failed during the harvest: %s", len(errors), "; ".join(errors))
        return 1
    return 0


def _iter_days(start: dt.date, stop: dt.date) -> list[dt.date]:
    """Every calendar day in the inclusive ``[start, stop]`` range, oldest first."""
    days = [start]
    while days[-1] < stop:
        days.append(days[-1] + dt.timedelta(days=1))
    return days


def _build_config(
    args: argparse.Namespace,
    start: dt.date | None,
    stop: dt.date | None,
) -> config_module.Config:
    """Merge the CLI values with an optional ``--conf`` file into a validated Config."""
    date_range: tuple[dt.date, dt.date] | None = None
    if start is not None:
        date_range = (start, stop if stop is not None else start)

    overrides: dict[str, Any] = {
        "mission": args.mission,
        "output_dir": args.outputdir,
        "log_level": args.log_verbosity,
        "date_range": date_range,
        "overwrite": args.overwrite,
    }
    if args.conf is not None:
        return config_module.config_from_yaml(args.conf, **overrides)
    return config_module.Config(**{k: v for k, v in overrides.items() if v is not None})


def _parse_cli_date(value: str | None, option: str) -> dt.date | None:
    """Parse a single ``YYYY-MM-DD`` token from ``--start`` or ``--stop``.

    Raises:
        ValueError: on a malformed token, quoting the offending value verbatim.
    """
    if value is None:
        return None
    try:
        return dt.date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"Cannot parse {option} {value!r}: expected YYYY-MM-DD.") from exc


def _log_summary(
    mission: str,
    total_records: int,
    written: list[Path],
    days: int,
    errors: list[str],
) -> None:
    """Print the final run summary."""
    day_tokens = sorted(_day_from_filename(p.name) for p in written)
    span = f"{day_tokens[0]} → {day_tokens[-1]}" if day_tokens else "—"
    print("=== Résumé ===")
    print(f"Mission                : {mission}")
    print(f"Acquisitions totales   : {total_records}")
    print(f"Fichiers écrits        : {len(written)}")
    print(f"Jours traités          : {days}")
    print(f"Dates couvertes        : {span}")
    print(f"Erreurs                : {len(errors)}")


def _day_from_filename(name: str) -> str:
    """The ``YYYYMMDD`` acquisition day embedded in a ``{mission}_ocean_YYYYMMDD.parquet`` name."""
    stem = name[: -len(".parquet")] if name.endswith(".parquet") else name
    return stem.rsplit("_", 1)[-1]


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "build_parser",
    "main",
    "run_cyclones",
    "run_dashboard",
    "run_harvest",
    "run_report",
]

"""Index page over the Ifremer metadata catalogs ("archive products" dashboard).

The Ifremer workbench keeps one Parquet catalog per SAR archive
(``/scale/project/lops-siam-sentinel1-workbench/data/ifremer/metadata_*``): BIOMASS,
Sentinel-1 (CDSE), RADARSAT-2, RCM, ALOS-2, NISAR L-band (ASF) and NISAR S-band
(Bhoonidhi). This module renders a single self-contained HTML index page describing every
catalog — number of daily files, covered date span, total acquisitions (read from the Parquet
metadata, without loading the data) — with a link to each catalog's HTML report when one is
configured.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import html
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from pyarrow import parquet as pq

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CatalogInfo:
    """One catalog entry of the dashboard, as read from the configuration."""

    name: str
    description: str
    parquet_dir: Path
    report_url: str | None = None


@dataclass(frozen=True)
class CatalogStats:
    """Computed statistics of one catalog directory."""

    n_files: int
    first_day: dt.date | None
    last_day: dt.date | None
    n_rows: int
    size_mb: float
    readable: bool


def load_dashboard_config(path: Path) -> list[CatalogInfo]:
    """Read the dashboard YAML: a ``catalogs`` list of name/description/parquet_dir/report_url.

    Args:
        path: the dashboard configuration file.

    Returns:
        The catalog entries, in file order.

    Raises:
        FileNotFoundError: if ``path`` does not exist.
        ValueError: on a malformed document (not a mapping, no ``catalogs`` list, bad entry).
    """
    with path.open(encoding="utf-8") as handle:
        document: Any = yaml.safe_load(handle) or {}
    if not isinstance(document, dict) or not isinstance(document.get("catalogs"), list):
        raise ValueError(f"Dashboard config {path} must hold a top-level `catalogs` list.")
    entries: list[CatalogInfo] = []
    for raw in document["catalogs"]:
        if not isinstance(raw, dict) or "name" not in raw or "parquet_dir" not in raw:
            raise ValueError(f"Each catalog entry needs `name` and `parquet_dir`: {raw!r}")
        entries.append(
            CatalogInfo(
                name=str(raw["name"]),
                description=str(raw.get("description", "")),
                parquet_dir=Path(str(raw["parquet_dir"])),
                report_url=(str(raw["report_url"]) if raw.get("report_url") else None),
            )
        )
    return entries


def catalog_stats(parquet_dir: Path) -> CatalogStats:
    """Count files, span and rows of one catalog directory.

    Row counts come from the Parquet file *metadata* (fast, no data read). The span comes
    from the ``YYYYMMDD`` token in the file names when present, else from file mtimes is not
    used (the catalog is only as good as its naming convention).

    Args:
        parquet_dir: directory of ``*.parquet`` files.

    Returns:
        The :class:`CatalogStats`; ``readable`` is ``False`` (and everything zero/``None``)
        when the directory is missing.
    """
    if not parquet_dir.is_dir():
        return CatalogStats(0, None, None, 0, 0.0, readable=False)
    files = sorted(parquet_dir.glob("*.parquet"))
    days: list[dt.date] = []
    rows = 0
    size = 0
    for path in files:
        try:
            rows += pq.ParquetFile(path).metadata.num_rows
        except Exception as exc:  # noqa: BLE001 - one unreadable file must not kill the page.
            logger.warning("Could not read Parquet metadata of %s: %s", path, exc)
        size += path.stat().st_size
        stem = path.name[: -len(".parquet")] if path.name.endswith(".parquet") else path.name
        token = stem.rsplit("_", 1)[-1]
        with contextlib.suppress(ValueError):
            days.append(dt.datetime.strptime(token, "%Y%m%d").date())
    return CatalogStats(
        n_files=len(files),
        first_day=min(days) if days else None,
        last_day=max(days) if days else None,
        n_rows=rows,
        size_mb=size / 1024 / 1024,
        readable=True,
    )


def render_dashboard(entries: list[CatalogInfo], *, generated_at: dt.datetime) -> str:
    """Render the index page over every configured catalog.

    Args:
        entries: the catalog entries (each is measured with :func:`catalog_stats`).
        generated_at: the page generation timestamp (UTC).

    Returns:
        The full self-contained HTML page (inline CSS, no JavaScript, no external assets).
    """
    rows_html: list[str] = []
    for entry in entries:
        stats = catalog_stats(entry.parquet_dir)
        if not stats.readable:
            state = '<td class="warn">directory not found</td>'
            span = "—"
            rows = "—"
            files = "—"
            size = "—"
        else:
            state = '<td class="ok">ok</td>'
            span = (
                f"{stats.first_day:%Y-%m-%d} → {stats.last_day:%Y-%m-%d}"
                if stats.first_day and stats.last_day
                else "—"
            )
            rows = f"{stats.n_rows:,}"
            files = f"{stats.n_files:,}"
            size = f"{stats.size_mb:.1f} MB"
        link = (
            f'<a href="{html.escape(entry.report_url)}">{html.escape(entry.report_url)}</a>'
            if entry.report_url
            else "—"
        )
        rows_html.append(
            "<tr>"
            f"<td><b>{html.escape(entry.name)}</b><br>"
            f'<span class="desc">{html.escape(entry.description)}</span></td>'
            f"<td>{html.escape(str(entry.parquet_dir))}</td>"
            f"<td>{state}</td>"
            f"<td>{files}</td>"
            f"<td>{span}</td>"
            f"<td>{rows}</td>"
            f"<td>{size}</td>"
            f"<td>{link}</td>"
            "</tr>"
        )

    table = "".join(rows_html)
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Metadata catalogs — Ifremer SAR archives</title>
<style>
body {{ font-family: -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
       margin: 0; background: #f6f7f9; color: #222; }}
header {{ background: #10233f; color: #fff; padding: 24px 32px; }}
header h1 {{ margin: 0 0 4px; font-size: 24px; }}
header p {{ margin: 0; color: #b8c4d6; font-size: 14px; }}
main {{ max-width: 1200px; margin: 0 auto; padding: 24px 32px 48px; }}
section {{ background: #fff; border: 1px solid #e3e6ea; border-radius: 8px;
           padding: 20px 24px; margin-bottom: 24px; }}
h2 {{ margin-top: 0; font-size: 18px; border-bottom: 2px solid #10233f;
      padding-bottom: 6px; }}
table {{ border-collapse: collapse; width: 100%; font-size: 13px; }}
th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid #eef0f3;
          vertical-align: top; }}
th {{ color: #5a6472; font-weight: 600; }}
.desc {{ color: #8a93a0; font-size: 12px; }}
.ok {{ color: #2e7d32; }}
.warn {{ color: #c62828; }}
a {{ color: #1f4e79; word-break: break-all; }}
footer {{ text-align: center; color: #8a93a0; font-size: 12px; padding: 16px; }}
</style>
</head>
<body>
<header>
<h1>Metadata catalogs — Ifremer SAR archives</h1>
<p>Daily Parquet catalogs of the SAR mission archives · generated
{generated_at:%Y-%m-%d %H:%M} UTC</p>
</header>
<main>
<section>
<h2>Archives</h2>
<table>
<thead><tr><th>Catalog</th><th>Parquet directory</th><th>State</th><th>Files</th>
<th>Date span</th><th>Acquisitions</th><th>Size</th><th>Report</th></tr></thead>
<tbody>{table}</tbody>
</table>
</section>
</main>
<footer>Generated by <code>bhoonidhi-metadata dashboard</code> on
{generated_at:%Y-%m-%d %H:%M} UTC</footer>
</body>
</html>
"""


def write_dashboard(
    config_path: Path,
    output_file: Path,
) -> Path:
    """Load the dashboard config, measure every catalog and write the index page.

    Args:
        config_path: the dashboard YAML configuration.
        output_file: where the HTML page is written; parent directories are created.

    Returns:
        The path of the written page.
    """
    entries = load_dashboard_config(config_path)
    generated_at = dt.datetime.now(dt.timezone.utc)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(render_dashboard(entries, generated_at=generated_at), encoding="utf-8")
    logger.info("Wrote dashboard %s (%d catalog(s)).", output_file, len(entries))
    return output_file


__all__ = [
    "CatalogInfo",
    "CatalogStats",
    "catalog_stats",
    "load_dashboard_config",
    "render_dashboard",
    "write_dashboard",
]

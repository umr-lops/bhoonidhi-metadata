"""HTML report on a directory of daily Parquet catalogs.

Reads every ``*.parquet`` file of a catalog directory, aggregates statistics (daily volume,
product/mode/polarization mixes, geometry quality) and renders a self-contained HTML page
(inline CSS, matplotlib figures inlined as base64 PNG data URIs, no JavaScript, no external
assets). Mirrors the approach of the sibling ``metadata-asf`` report.
"""

from __future__ import annotations

import base64
import datetime as dt
import html
import io
import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import matplotlib

matplotlib.use("Agg")  # headless: the report is rendered on the HPC without a display.

import matplotlib.dates as mdates
import matplotlib.lines
import matplotlib.pyplot as plt
import pandas as pd
import shapely.errors
import shapely.geometry
import shapely.ops
import shapely.wkt

logger = logging.getLogger(__name__)

#: Bundled NISAR mission logo (embedded as a base64 data URI so the report stays self-contained).
_ASSETS_DIR = Path(__file__).resolve().parent / "assets"
_NISAR_LOGO_PATH = _ASSETS_DIR / "nisar_logo.png"
_LAND_GEOJSON_PATH = _ASSETS_DIR / "land_110m.geojson"

_NISAR_LOGO_DATA_URI: str | None = None
_DEFAULT_FIGURE_DPI = 110

#: Matplotlib style shared by every figure of the report.
_FIG_STYLE: dict[str, Any] = {
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#444444",
    "axes.labelcolor": "#222222",
    "text.color": "#222222",
    "xtick.color": "#444444",
    "ytick.color": "#444444",
    "axes.grid": True,
    "grid.color": "#e0e0e0",
}


def _nisar_logo_data_uri() -> str | None:
    """The bundled NISAR logo as a ``data:image/png;base64,...`` URI, or ``None`` if unavailable."""
    global _NISAR_LOGO_DATA_URI
    if _NISAR_LOGO_DATA_URI is None:
        if not _NISAR_LOGO_PATH.exists():
            return None
        data = base64.b64encode(_NISAR_LOGO_PATH.read_bytes()).decode("ascii")
        _NISAR_LOGO_DATA_URI = f"data:image/png;base64,{data}"
    return _NISAR_LOGO_DATA_URI


def _land_polygon() -> shapely.geometry.Polygon | shapely.geometry.MultiPolygon | None:
    """The bundled Natural Earth 1:110m land geometry, or ``None`` if unavailable.

    The asset is a GeoJSON ``FeatureCollection`` (Natural Earth ``ne_110m_land``); the land
    geometries are merged into a single :class:`~shapely.geometry.MultiPolygon` for cheap
    point-in-land tests.
    """
    if not _LAND_GEOJSON_PATH.exists():
        return None
    import json

    with _LAND_GEOJSON_PATH.open(encoding="utf-8") as handle:
        geojson = json.load(handle)
    geoms: list[shapely.geometry.BaseGeometry] = []
    if geojson.get("type") == "FeatureCollection":
        for feature in geojson.get("features", []):
            geometry = feature.get("geometry")
            if geometry:
                geoms.append(shapely.geometry.shape(geometry))
    else:
        geoms.append(shapely.geometry.shape(geojson))
    geoms = [g for g in geoms if not g.is_empty]
    if not geoms:
        return None
    union = shapely.ops.unary_union(geoms)
    if union.is_empty:
        return None
    return union


@dataclass(frozen=True)
class CatalogStats:
    """Aggregated, render-ready statistics about one daily-Parquet catalog."""

    mission: str
    generated_at: dt.datetime
    total_records: int
    total_files: int
    total_size_bytes: int
    span_start: dt.date | None
    span_end: dt.date | None
    first_day_with_data: dt.date | None
    last_day_with_data: dt.date | None
    mean_per_day: float
    busiest_day: int
    busiest_day_date: dt.date | None
    per_day: list[tuple[dt.date, int]]
    product_mix: list[tuple[str, int]]
    level_mix: list[tuple[str, int]]
    beam_mix: list[tuple[str, int]]
    polarization_mix: list[tuple[str, int]]
    geom_total: int
    geom_missing: int
    geom_land: int
    geom_ocean: int


def analyze_catalog(catalog_dir: Path, *, mission: str | None = None) -> CatalogStats:
    """Scan ``catalog_dir`` for daily Parquet files and aggregate their statistics.

    Args:
        catalog_dir: directory holding the ``*_ocean_YYYYMMDD.parquet`` files; every
            ``*.parquet`` entry is read.
        mission: label shown in the report header; falls back to the single distinct
            ``platform`` value, else ``"Bhoonidhi"``.

    Returns:
        A :class:`CatalogStats` ready to hand to :func:`render_report_html`.

    Raises:
        FileNotFoundError: if ``catalog_dir`` does not exist.
        ValueError: if the directory exists but holds no ``*.parquet`` file.
    """
    combined, file_days, file_rows, file_sizes = _read_catalog(_find_files(catalog_dir))
    return _summarize(combined, file_days, file_rows, file_sizes, mission)


def render_report_html(stats: CatalogStats, *, catalog: pd.DataFrame | None = None) -> str:
    """Render :class:`CatalogStats` into a self-contained HTML document.

    Args:
        stats: the aggregated catalog statistics to render.
        catalog: optional combined record frame; when given, the footprint world map is drawn
            from its ``geometry`` column.

    Returns:
        The full HTML page as a string (UTF-8, inline CSS, figures inlined as base64 PNG data
        URIs, no JavaScript, no external assets).
    """
    parts: list[str] = [
        _doctype(),
        _head(),
        _header(stats),
        _kpi_cards(stats),
        _volume_section(stats, _safe_figure("volume", lambda: _fig_volume(stats))),
    ]
    mix_panels: list[tuple[str, list[tuple[str, int]]]] = [
        ("Product type", stats.product_mix),
        ("Processing level", stats.level_mix),
        ("Beam / mode", stats.beam_mix),
        ("Polarization", stats.polarization_mix),
    ]
    mix_figs = {
        title: _safe_figure(f"mix:{title}", _mix_draw(title, items)) for title, items in mix_panels
    }
    parts.append(_mix_section(stats, mix_figs))
    has_geom = catalog is not None and not catalog.empty and "geometry" in catalog.columns
    if has_geom:
        assert catalog is not None
        map_html = _safe_figure("map", _map_draw(catalog), dpi=180)
    else:
        map_html = ""
    parts.append(_geometry_section(stats, map_html))
    parts.append(_footer(stats))
    parts.append("</body>\n</html>\n")
    return "".join(parts)


def write_report(
    catalog_dir: Path,
    output_file: Path,
    *,
    mission: str | None = None,
) -> Path:
    """Analyze ``catalog_dir`` and write the self-contained HTML report to ``output_file``.

    Args:
        catalog_dir: directory of daily Parquet files to describe (see
            :func:`analyze_catalog`).
        output_file: where the HTML report is written; parent directories are created.
        mission: optional label for the report header (see :func:`analyze_catalog`).

    Returns:
        The path of the written report.
    """
    combined, file_days, file_rows, file_sizes = _read_catalog(_find_files(catalog_dir))
    stats = _summarize(combined, file_days, file_rows, file_sizes, mission)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(render_report_html(stats, catalog=combined), encoding="utf-8")
    logger.info(
        "Wrote report %s — %d records over %d daily file(s).",
        output_file,
        stats.total_records,
        stats.total_files,
    )
    return output_file


# --- Catalog reading -----------------------------------------------------------


def read_catalog(catalog_dir: Path) -> pd.DataFrame:
    """Read every daily Parquet file of ``catalog_dir`` into one combined frame.

    Args:
        catalog_dir: directory holding the ``*_ocean_YYYYMMDD.parquet`` files.

    Returns:
        The combined DataFrame (possibly empty).

    Raises:
        FileNotFoundError: if ``catalog_dir`` does not exist.
        ValueError: if the directory exists but holds no ``*.parquet`` file.
    """
    return _read_catalog(_find_files(catalog_dir))[0]


def _find_files(catalog_dir: Path) -> list[Path]:
    """The sorted ``*.parquet`` inventory of ``catalog_dir`` (validated)."""
    if not catalog_dir.is_dir():
        raise FileNotFoundError(f"Catalog directory not found: {catalog_dir}")
    files = sorted(catalog_dir.glob("*.parquet"))
    if not files:
        raise ValueError(f"No *.parquet files in catalog directory: {catalog_dir}")
    return files


def _read_catalog(
    files: list[Path],
) -> tuple[pd.DataFrame, list[dt.date], list[int], list[int]]:
    """Read every daily Parquet file into one combined frame plus per-file day/row/size lists."""
    frames: list[pd.DataFrame] = []
    file_days: list[dt.date] = []
    file_rows: list[int] = []
    file_sizes: list[int] = []
    for path in files:
        frame = pd.read_parquet(path)
        frames.append(frame)
        file_rows.append(len(frame))
        file_sizes.append(path.stat().st_size)
        day = _day_from_name(path.name)
        if day is not None:
            file_days.append(day)
    combined = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return combined, file_days, file_rows, file_sizes


def _day_from_name(name: str) -> dt.date | None:
    """The ``YYYYMMDD`` acquisition day embedded in a ``{mission}_ocean_YYYYMMDD.parquet`` name."""
    stem = name[: -len(".parquet")] if name.endswith(".parquet") else name
    token = stem.rsplit("_", 1)[-1]
    try:
        return dt.datetime.strptime(token, "%Y%m%d").date()
    except ValueError:
        return None


def _summarize(
    frame: pd.DataFrame,
    file_days: list[dt.date],
    file_rows: list[int],
    file_sizes: list[int],
    mission: str | None,
) -> CatalogStats:
    """Aggregate a combined catalog frame into render-ready :class:`CatalogStats`."""
    per_day = _per_day(frame)
    days_with_data = [day for day, count in per_day if count > 0]
    span_start = file_days[0] if file_days else None
    span_end = file_days[-1] if file_days else None
    counts = [count for _day, count in per_day]
    return CatalogStats(
        mission=_mission_label(frame, mission),
        generated_at=dt.datetime.now(dt.timezone.utc),
        total_records=int(len(frame)),
        total_files=len(file_rows),
        total_size_bytes=int(sum(file_sizes)),
        span_start=span_start,
        span_end=span_end,
        first_day_with_data=days_with_data[0] if days_with_data else None,
        last_day_with_data=days_with_data[-1] if days_with_data else None,
        mean_per_day=(sum(counts) / len(counts)) if counts else 0.0,
        busiest_day=max(counts) if counts else 0,
        busiest_day_date=_busiest_day_date(per_day),
        per_day=per_day,
        product_mix=_value_counts(frame, "product_type"),
        level_mix=_value_counts(frame, "processing_level"),
        beam_mix=_value_counts(frame, "beam_mode"),
        polarization_mix=_polarization_counts(frame),
        **_geometry_quality(frame),
    )


def _per_day(frame: pd.DataFrame) -> list[tuple[dt.date, int]]:
    """Per-day record counts over the file span, with zeros for empty days."""
    if frame.empty or "start_time" not in frame.columns:
        return []
    grouped = frame.groupby(frame["start_time"].dt.date, sort=True).size()
    if not len(grouped):
        return []
    first = cast("dt.date", grouped.index[0])
    last = cast("dt.date", grouped.index[-1])
    days: list[dt.date] = []
    current = first
    while current <= last:
        days.append(current)
        current += dt.timedelta(days=1)
    counts: dict[dt.date, int] = {day: 0 for day in days}
    for day, count in grouped.items():
        counts[cast("dt.date", day)] = int(count)
    return [(day, counts[day]) for day in days]


def _busiest_day_date(per_day: list[tuple[dt.date, int]]) -> dt.date | None:
    if not per_day:
        return None
    return max(per_day, key=lambda pair: pair[1])[0]


def _mission_label(frame: pd.DataFrame, mission: str | None) -> str:
    if mission:
        return mission
    if "platform" in frame.columns and not frame.empty and frame["platform"].notna().any():
        platforms = frame["platform"].dropna().unique()
        if len(platforms) == 1:
            return str(platforms[0])
    return "Bhoonidhi"


def _value_counts(frame: pd.DataFrame, column: str) -> list[tuple[str, int]]:
    if frame.empty or column not in frame.columns:
        return []
    series = frame[column].dropna().astype(str)
    if series.empty:
        return []
    return [(str(value), int(count)) for value, count in series.value_counts().items()]


def _polarization_counts(frame: pd.DataFrame) -> list[tuple[str, int]]:
    """Polarization mix, with list-valued cells exploded to their letters."""
    if frame.empty or "polarization" not in frame.columns:
        return []
    letters: list[str] = []
    for value in frame["polarization"].dropna():
        if isinstance(value, str):
            letters.append(value)
        elif isinstance(value, (list, tuple)):
            letters.extend(str(item) for item in value)
    if not letters:
        return []
    counts: dict[str, int] = {}
    for letter in letters:
        counts[letter] = counts.get(letter, 0) + 1
    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))


def _geometry_quality(frame: pd.DataFrame) -> dict[str, int]:
    """Count missing, land and ocean footprints (land vs ocean via the bundled land polygon)."""
    result = {"geom_total": int(len(frame)), "geom_missing": 0, "geom_land": 0, "geom_ocean": 0}
    if frame.empty or "geometry" not in frame.columns:
        return result
    land = _land_polygon()
    for wkt in frame["geometry"].dropna().astype(str):
        try:
            shape = shapely.geometry.shape(wkt) if wkt.startswith("{") else shapely.wkt.loads(wkt)
        except (ValueError, shapely.errors.ShapelyError):
            continue
        if shape.is_empty:
            result["geom_missing"] += 1
            continue
        if land is None:
            result["geom_ocean"] += 1
            continue
        # Point-in-land test on the representative point; a footprint touching both is
        # classified by its representative point (good enough for a catalog overview).
        if land.contains(shape.representative_point()):
            result["geom_land"] += 1
        else:
            result["geom_ocean"] += 1
    return result


# --- HTML sections -------------------------------------------------------------


def _doctype() -> str:
    return '<!doctype html>\n<html lang="en">\n'


def _head() -> str:
    return """<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>NISAR S-band metadata report (Bhoonidhi)</title>
<style>
:root { color-scheme: light; }
body { font-family: -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
       margin: 0; background: #f6f7f9; color: #222; }
header { background: #10233f; color: #fff; padding: 24px 32px; }
header h1 { margin: 0 0 4px; font-size: 24px; }
header p { margin: 0; color: #b8c4d6; font-size: 14px; }
header img.logo { float: right; height: 56px; margin-left: 16px; }
main { max-width: 1080px; margin: 0 auto; padding: 24px 32px 48px; }
section { background: #fff; border: 1px solid #e3e6ea; border-radius: 8px;
          padding: 20px 24px; margin-bottom: 24px; }
h2 { margin-top: 0; font-size: 18px; border-bottom: 2px solid #10233f; padding-bottom: 6px; }
.kpis { display: flex; flex-wrap: wrap; gap: 12px; }
.kpi { flex: 1 1 140px; background: #f0f3f7; border-radius: 6px; padding: 12px 16px; }
.kpi .value { font-size: 22px; font-weight: 600; }
.kpi .label { font-size: 12px; color: #5a6472; text-transform: uppercase; letter-spacing: .04em; }
table { border-collapse: collapse; width: 100%; font-size: 14px; }
th, td { text-align: left; padding: 6px 10px; border-bottom: 1px solid #eef0f3; }
th { color: #5a6472; font-weight: 600; }
figure { margin: 16px 0; text-align: center; }
figure img { max-width: 100%; height: auto; border: 1px solid #e3e6ea; border-radius: 4px; }
figcaption { font-size: 12px; color: #5a6472; margin-top: 4px; }
.mix-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 16px; }
footer { text-align: center; color: #8a93a0; font-size: 12px; padding: 16px; }
.empty { color: #8a93a0; font-style: italic; }
</style>
</head>
<body>
"""


def _e(value: object) -> str:
    """HTML-escape a value for interpolation."""
    return html.escape(str(value))


def _header(stats: CatalogStats) -> str:
    logo = _nisar_logo_data_uri()
    logo_tag = f'<img class="logo" src="{logo}" alt="NISAR">' if logo else ""
    span = ""
    if stats.span_start and stats.span_end:
        span = f" — {stats.span_start:%Y-%m-%d} to {stats.span_end:%Y-%m-%d}"
    return f"""<header>
{logo_tag}
<h1>NISAR S-band (SSAR) metadata report — Bhoonidhi (NRSc)</h1>
<p>{_e(stats.mission)} daily Parquet catalog{span} · generated
{stats.generated_at:%Y-%m-%d %H:%M} UTC</p>
</header>
<main>
"""


def _kpi_cards(stats: CatalogStats) -> str:
    cards = [
        ("Total acquisitions", f"{stats.total_records:,}"),
        ("Daily Parquet files", f"{stats.total_files:,}"),
        ("Catalog size", f"{stats.total_size_bytes / 1024 / 1024:.1f} MB"),
        (
            "First day with data",
            f"{stats.first_day_with_data:%Y-%m-%d}" if stats.first_day_with_data else "—",
        ),
        (
            "Last day with data",
            f"{stats.last_day_with_data:%Y-%m-%d}" if stats.last_day_with_data else "—",
        ),
        ("Mean per day", f"{stats.mean_per_day:.1f}"),
        (
            "Busiest day",
            f"{stats.busiest_day}" if stats.busiest_day_date else "—",
        ),
    ]
    body = "".join(
        f'<div class="kpi"><div class="value">{_e(value)}</div>'
        f'<div class="label">{_e(label)}</div></div>'
        for label, value in cards
    )
    return f'<section><h2>Overview</h2><div class="kpis">{body}</div></section>\n'


def _volume_section(stats: CatalogStats, fig_html: str) -> str:
    per_day_rows = "".join(
        f"<tr><td>{_e(f'{day:%Y-%m-%d}')}</td><td>{_e(count)}</td></tr>"
        for day, count in stats.per_day[-30:]
    )
    recent = (
        "<table><thead><tr><th>Day</th><th>Acquisitions</th></tr></thead>"
        f"<tbody>{per_day_rows}</tbody></table>"
    )
    if not stats.per_day:
        recent = '<p class="empty">No per-day data available.</p>'
    return (
        "<section><h2>Daily acquisition volume</h2>"
        f"{fig_html}"
        f"<details><summary>Last 30 days</summary>{recent}</details>"
        "</section>\n"
    )


def _mix_section(stats: CatalogStats, mix_figs: dict[str, str]) -> str:
    panels = "".join(f"<figure>{fig}</figure>" for fig in mix_figs.values())
    return f'<section><h2>Acquisition mix</h2><div class="mix-grid">{panels}</div></section>\n'


def _geometry_section(stats: CatalogStats, map_html: str) -> str:
    rows = [
        ("Total footprints", f"{stats.geom_total:,}"),
        ("Missing / empty", f"{stats.geom_missing:,}"),
        ("Over land (centroid)", f"{stats.geom_land:,}"),
        ("Over ocean (centroid)", f"{stats.geom_ocean:,}"),
    ]
    table = "".join(f"<tr><td>{_e(label)}</td><td>{_e(value)}</td></tr>" for label, value in rows)
    return (
        "<section><h2>Footprints</h2>"
        f"{map_html}"
        f"<table><thead><tr><th>Quality</th><th>Count</th></tr></thead>"
        f"<tbody>{table}</tbody></table>"
        "</section>\n"
    )


def _footer(stats: CatalogStats) -> str:
    return (
        "</main>\n<footer>Generated by <code>bhoonidhi-metadata report</code> "
        f"on {stats.generated_at:%Y-%m-%d %H:%M} UTC · source: Bhoonidhi STAC catalogue "
        "(bhoonidhi-api.nrsc.gov.in) · L-band counterpart: metadata-asf</footer>\n"
    )


# --- Figure rendering (matplotlib, inlined as base64 PNG) ----------------------


def _mix_draw(title: str, items: list[tuple[str, int]]) -> Callable[[], None]:
    """A zero-argument drawing closure for one mix panel (binds the loop variables)."""

    def draw() -> None:
        _mix_panel_draw(title, items)

    return draw


def _map_draw(catalog: pd.DataFrame) -> Callable[[], None]:
    """A zero-argument drawing closure for the footprint world map."""

    def draw() -> None:
        _fig_map(catalog)

    return draw


def _safe_figure(name: str, draw: Callable[[], None], *, dpi: int = _DEFAULT_FIGURE_DPI) -> str:
    """Render ``draw`` into a base64-PNG ``<figure>``, degrading to a note on failure."""
    try:
        with matplotlib.rc_context(cast(Any, _FIG_STYLE)):
            fig, _ax = plt.subplots(figsize=(9, 4.5))
            draw()
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
            plt.close(fig)
        data = base64.b64encode(buf.getvalue()).decode("ascii")
        return f'<figure><img alt="{_e(name)}" src="data:image/png;base64,{data}"></figure>'
    except Exception as exc:  # noqa: BLE001 - a failing figure must not kill the report.
        logger.warning("Figure %r could not be rendered: %s", name, exc)
        return f'<p class="empty">Figure "{_e(name)}" could not be rendered ({_e(exc)}).</p>'


# matplotlib's date helpers ship no type stubs.
_DATE_FORMATTER: Any = mdates.DateFormatter
_DATE2NUM: Any = mdates.date2num


def _fig_volume(stats: CatalogStats) -> None:
    """Daily acquisition volume as a bar chart."""
    ax = plt.gcf().axes[0]
    if not stats.per_day:
        ax.axis("off")
        ax.text(0.5, 0.5, "No per-day data", ha="center", va="center")
        return
    # Matplotlib date units (days since 0001-01-01), not epoch seconds: the DateFormatter
    # below would overflow trying to convert a raw Unix timestamp.
    days = [_DATE2NUM(day) for day, _count in stats.per_day]
    counts = [count for _day, count in stats.per_day]
    ax.bar(days, counts, width=0.8, color="#1f4e79")
    ax.set_ylabel("Acquisitions")
    ax.xaxis.set_major_formatter(_DATE_FORMATTER("%m/%y"))
    ax.set_title(f"{stats.mission} — daily acquisitions (Bhoonidhi NISAR S-band)")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")


def _mix_panel_draw(title: str, items: list[tuple[str, int]]) -> None:
    """One mix panel: horizontal bars with counts."""
    ax = plt.gcf().axes[0]
    if not items:
        ax.axis("off")
        ax.text(0.5, 0.5, "No data", ha="center", va="center")
        ax.set_title(title)
        return
    labels = [label for label, _count in items][::-1]
    values = [count for _label, count in items][::-1]
    ax.barh(labels, values, color="#2e7d32")
    ax.set_title(title)
    ax.set_xlabel("Acquisitions")
    for tick, value in zip(ax.get_yticklabels(), values, strict=True):
        tick.set_text(f"{tick.get_text()} ({value})")


def _fig_map(catalog: pd.DataFrame) -> None:
    """World map of every footprint, colored by product type."""
    ax = plt.gcf().axes[0]
    shapes: list[tuple[Any, str]] = []
    for wkt, product in zip(catalog["geometry"], catalog.get("product_type", []), strict=True):
        if not isinstance(wkt, str) or not wkt:
            continue
        try:
            shape = shapely.wkt.loads(wkt)
        except (ValueError, shapely.errors.ShapelyError):
            continue
        if not shape.is_empty:
            shapes.append(
                (shape, str(product) if product is not None and not pd.isna(product) else "?")
            )

    colors: dict[str, str] = {}
    palette = ["#1f4e79", "#2e7d32", "#b26a00", "#7b1fa2", "#c62828", "#00838f"]
    for product in sorted({product for _shape, product in shapes}):
        colors[product] = palette[len(colors) % len(palette)]

    land = _land_polygon()
    if land is not None:
        xs: list[float] = []
        ys: list[float] = []
        for geom in shapely.ops.unary_union([land]).geoms:
            if isinstance(geom, shapely.geometry.Polygon):
                exterior = list(geom.exterior.coords)
                xs.extend(c[0] for c in exterior)
                ys.extend(c[1] for c in exterior)
        if xs:
            ax.plot(xs, ys, color="#cccccc", linewidth=0.5)

    def _rings(geom: Any) -> list[Any]:
        """Every ring (exterior + interiors) of a Polygon or MultiPolygon."""
        if isinstance(geom, shapely.geometry.Polygon):
            return [geom.exterior] + list(geom.interiors)
        if isinstance(geom, shapely.geometry.MultiPolygon):
            return [ring for poly in geom.geoms for ring in _rings(poly)]
        return []

    for shape, product in shapes:
        color = colors.get(product, "#888888")
        rings = _rings(shape)
        if rings:
            for ring in rings:
                coords = list(ring.coords)
                ax.plot(
                    [c[0] for c in coords],
                    [c[1] for c in coords],
                    color=color,
                    linewidth=0.8,
                    alpha=0.7,
                )
        elif isinstance(shape, shapely.geometry.Point):
            ax.plot(shape.x, shape.y, marker=".", color=color, markersize=3)
        # Any other geometry type is too rare to be worth rendering.

    handles = [
        matplotlib.lines.Line2D([0], [0], color=colors[product], label=product)
        for product in sorted(colors)
    ]
    ax.legend(handles=handles, loc="upper left", fontsize=8)
    ax.set_xlim(-180, 180)
    ax.set_ylim(-90, 90)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title("NISAR S-band footprints (Bhoonidhi) — one line per footprint edge")
    ax.set_aspect("auto")


__all__ = [
    "CatalogStats",
    "analyze_catalog",
    "read_catalog",
    "render_report_html",
    "write_report",
]

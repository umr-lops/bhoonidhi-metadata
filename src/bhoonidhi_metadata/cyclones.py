"""NISAR inventory colocalized with tropical cyclone tracks.

Cross-matches the NISAR S-band daily Parquet catalog against the tropical cyclone tracks
served by the CyclObs API (https://cyclobs.ifremer.fr/app/api/track, ATCF best-track data)
and produces:

* a colocation table (one row per granule × cyclone pair close enough in space and time),
  with the same columns as the reference ``nisar_datatakes_close_to_tc.csv``
  (``granule_id, cyclone_name, cyclone_year, sid, datatake_id, dtk_min_dist_km, dtk_dt_min``);
* a self-contained HTML report (KPIs, per-cyclone summary, detail table, track + footprint
  map).

Distance: minimum great-circle distance between the granule footprint (boundary sampled) and
the cyclone track points; time: signed minimum offset (hours) between the granule center time
and the track point times (negative = the granule was acquired before the closest track
point).
"""

from __future__ import annotations

import datetime as dt
import io
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # headless: the report is rendered on the HPC without a display.

import base64
import html

import numpy as np
import pandas as pd
import requests
import shapely.errors
import shapely.geometry
import shapely.wkt
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from bhoonidhi_metadata.profiles.nisar import parse_granule_name

logger = logging.getLogger(__name__)

#: CyclObs track API (ATCF best tracks), CSV output.
DEFAULT_TRACKS_URL = "https://cyclobs.ifremer.fr/app/api/track"

#: Number of samples along each footprint edge for the point-to-boundary distance.
_BOUNDARY_SAMPLES = 24

_EARTH_RADIUS_KM = 6371.0088


class TracksError(RuntimeError):
    """The CyclObs track API could not be fetched."""


@dataclass(frozen=True)
class ColocationResult:
    """The output of one colocation run, ready for CSV/HTML export."""

    colocations: pd.DataFrame
    n_granules: int
    n_cyclones: int
    catalog_span: tuple[dt.date, dt.date] | None
    generated_at: dt.datetime
    max_dist_km: float
    max_dt_hours: float


# --- Track fetching -------------------------------------------------------------


def fetch_tracks(
    min_date: dt.date,
    max_date: dt.date,
    *,
    base_url: str = DEFAULT_TRACKS_URL,
    freq: int = 15,
    source: str = "atcf",
    timeout: float = 120.0,
) -> pd.DataFrame:
    """Fetch tropical cyclone track points from the CyclObs API as a DataFrame.

    Args:
        min_date: first day (UTC) to include, inclusive.
        max_date: last day (UTC) to include, exclusive (the API filters strictly below it).
        base_url: the track endpoint (overridable for tests).
        freq: requested interval in minutes between track points (minimum 15 for ATCF).
        source: track data source, ``"atcf"`` (default) or ``"sfmr"``.
        timeout: HTTP timeout in seconds.

    Returns:
        DataFrame with columns ``sid``, ``name``, ``date`` (UTC datetime), ``lon``, ``lat``;
        empty when no track point falls in the window.

    Raises:
        TracksError: on an HTTP failure after all retries.
    """
    params = {
        "min_date": f"{min_date:%Y-%m-%d}",
        "max_date": f"{max_date:%Y-%m-%d}",
        "freq": str(max(15, int(freq))),
        "source": source,
        "include_cols": "sid,name,date,lon,lat",
    }

    @retry(
        retry=retry_if_exception_type((requests.ConnectionError, requests.Timeout)),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, max=30),
        reraise=True,
    )
    def _get() -> requests.Response:
        response = requests.get(base_url, params=params, timeout=timeout)
        if response.status_code != 200:
            raise TracksError(
                f"CyclObs track API returned HTTP {response.status_code}: {response.text[:200]}"
            )
        return response

    response = _get()
    frame: pd.DataFrame = pd.read_csv(io.StringIO(response.text))
    if frame.empty:
        return frame
    frame["date"] = pd.to_datetime(frame["date"], utc=True)
    selected: pd.DataFrame = frame[["sid", "name", "date", "lon", "lat"]]
    return selected


# --- Colocation -----------------------------------------------------------------


def colocate(
    catalog: pd.DataFrame,
    tracks: pd.DataFrame,
    *,
    max_dist_km: float = 1000.0,
    max_dt_hours: float = 72.0,
) -> ColocationResult:
    """Match catalog granules against cyclone track points.

    A granule is colocalized with a cyclone when the minimum footprint-to-track distance is
    below ``max_dist_km`` **and** the minimum |time offset| is below ``max_dt_hours``.

    Args:
        catalog: the combined NISAR catalog (columns ``granule_id``, ``geometry`` WKT,
            ``start_time``, and optionally ``stop_time``).
        tracks: the track points from :func:`fetch_tracks`.
        max_dist_km: spatial threshold (km).
        max_dt_hours: temporal threshold (hours, on the absolute offset).

    Returns:
        The :class:`ColocationResult` (possibly with an empty colocation table).
    """
    if catalog.empty or tracks.empty:
        span = _catalog_span(catalog)
        return ColocationResult(
            colocations=pd.DataFrame(columns=_OUTPUT_COLUMNS),
            n_granules=int(len(catalog)),
            n_cyclones=int(tracks["sid"].nunique()) if not tracks.empty else 0,
            catalog_span=span,
            generated_at=dt.datetime.now(dt.timezone.utc),
            max_dist_km=max_dist_km,
            max_dt_hours=max_dt_hours,
        )

    granules = _prepare_granules(catalog)
    rows: list[dict[str, Any]] = []
    for granule in granules:
        if granule is None:
            continue
        for dist_km, sub in _cyclones_near(granule, tracks, max_dist_km):
            center = granule.center_time
            offset_h = _min_signed_offset_hours(center, sub["date"].to_numpy())
            if offset_h is None or abs(offset_h) > max_dt_hours:
                continue
            rows.append(
                {
                    "granule_id": granule.granule_id,
                    "cyclone_name": str(sub["name"].iloc[0]),
                    "cyclone_year": _cyclone_year(str(sub["sid"].iloc[0])),
                    "sid": str(sub["sid"].iloc[0]),
                    "datatake_id": granule.datatake_id,
                    "dtk_min_dist_km": round(float(dist_km), 1),
                    "dtk_dt_min": round(float(offset_h), 2),
                }
            )

    frame = pd.DataFrame(rows, columns=_OUTPUT_COLUMNS)
    if not frame.empty:
        frame = frame.sort_values(["cyclone_name", "dtk_min_dist_km"]).reset_index(drop=True)

    return ColocationResult(
        colocations=frame,
        n_granules=int(len(catalog)),
        n_cyclones=int(tracks["sid"].nunique()),
        catalog_span=_catalog_span(catalog),
        generated_at=dt.datetime.now(dt.timezone.utc),
        max_dist_km=max_dist_km,
        max_dt_hours=max_dt_hours,
    )


_OUTPUT_COLUMNS: tuple[str, ...] = (
    "granule_id",
    "cyclone_name",
    "cyclone_year",
    "sid",
    "datatake_id",
    "dtk_min_dist_km",
    "dtk_dt_min",
)


@dataclass(frozen=True)
class _Granule:
    granule_id: str
    datatake_id: str | None
    center_time: dt.datetime
    boundary: list[tuple[float, float]]  # sampled (lon, lat) boundary points
    polygon: shapely.geometry.Polygon | shapely.geometry.MultiPolygon | None


def _prepare_granules(catalog: pd.DataFrame) -> list[_Granule | None]:
    """Parse the catalog into granules with sampled footprints (``None`` for unparseable rows)."""
    granules: list[_Granule | None] = []
    for row in catalog.itertuples(index=False):
        granule_id = getattr(row, "granule_id", None)
        geometry = getattr(row, "geometry", None)
        start_time = getattr(row, "start_time", None)
        stop_time = getattr(row, "stop_time", None)
        if not granule_id or not geometry or start_time is None or pd.isna(start_time):
            granules.append(None)
            continue
        try:
            shape = shapely.wkt.loads(str(geometry))
        except (ValueError, shapely.errors.ShapelyError):
            granules.append(None)
            continue
        if shape.is_empty:
            granules.append(None)
            continue
        polygon = shape if shape.geom_type in ("Polygon", "MultiPolygon") else None
        boundary = _sample_boundary(shape)
        start = pd.Timestamp(start_time).to_pydatetime()
        stop = (
            pd.Timestamp(stop_time).to_pydatetime()
            if stop_time is not None and not pd.isna(stop_time)
            else None
        )
        center = start + (stop - start) / 2 if stop is not None else start
        parsed = parse_granule_name(str(granule_id))
        granules.append(
            _Granule(
                granule_id=str(granule_id),
                datatake_id=parsed.datatake_id if parsed is not None else None,
                center_time=center,
                boundary=boundary,
                polygon=polygon,
            )
        )
    return granules


def _sample_boundary(shape: shapely.geometry.BaseGeometry) -> list[tuple[float, float]]:
    """Sample every ring of the footprint into a flat (lon, lat) list."""
    points: list[tuple[float, float]] = []
    rings: list[Any] = []
    if shape.geom_type == "Polygon":
        rings = [shape.exterior] + list(shape.interiors)
    elif shape.geom_type == "MultiPolygon":
        for part in shape.geoms:
            rings.append(part.exterior)
            rings.extend(part.interiors)
    elif shape.geom_type in ("Point", "MultiPoint"):
        geoms = shape.geoms if shape.geom_type == "MultiPoint" else [shape]
        points.extend((g.x, g.y) for g in geoms)
        return points
    for ring in rings:
        coords = list(ring.coords)
        for i in range(len(coords) - 1):
            lon0, lat0 = coords[i]
            lon1, lat1 = coords[i + 1]
            for k in range(_BOUNDARY_SAMPLES):
                t = k / _BOUNDARY_SAMPLES
                points.append((lon0 + (lon1 - lon0) * t, lat0 + (lat1 - lat0) * t))
    return points


def _cyclones_near(
    granule: _Granule, tracks: pd.DataFrame, max_dist_km: float
) -> list[tuple[float, pd.DataFrame]]:
    """The cyclones whose track points come within ``max_dist_km`` of the granule.

    Returns:
        One ``(min_dist_km, cyclone_track_points)`` pair per matching cyclone, where
        ``cyclone_track_points`` is the sub-frame of every track point of that cyclone in the
        (bbox pre-filtered) selection — used to compute the minimum time offset.
    """
    lons = tracks["lon"].to_numpy(dtype=float)
    lats = tracks["lat"].to_numpy(dtype=float)
    sids = tracks["sid"].to_numpy()
    orig_index = tracks.index.to_numpy()

    # Coarse bbox pre-filter: the granule bbox inflated by the threshold (in degrees).
    min_lon, min_lat, max_lon, max_lat = _granule_bbox(granule)
    dlat = max_dist_km / 111.0
    dlon = max_dist_km / max(111.0 * math.cos(math.radians((min_lat + max_lat) / 2)), 1.0)
    mask = (
        (lons >= min_lon - dlon)
        & (lons <= max_lon + dlon)
        & (lats >= min_lat - dlat)
        & (lats <= max_lat + dlat)
    )
    if not mask.any():
        return []

    sel_lons = lons[mask]
    sel_lats = lats[mask]
    sel_sids = sids[mask]
    sel = tracks.iloc[orig_index[mask]]

    # Point-in-polygon containment → distance 0 for every cyclone with a point inside.
    if granule.polygon is not None:
        from shapely import points as shapely_points

        sel_points = shapely_points(sel_lons, sel_lats)
        inside = np.asarray(granule.polygon.contains(sel_points), dtype=bool)
        if inside.any():
            inside_sids = set(sel.loc[inside, "sid"])
            return [(0.0, sel[sel["sid"] == sid]) for sid in inside_sids]

    # Otherwise: minimum haversine distance to the sampled boundary, per cyclone.
    boundary_lons = [p[0] for p in granule.boundary]
    boundary_lats = [p[1] for p in granule.boundary]
    best: dict[str, float] = {}
    for i in range(len(sel_lons)):
        dist = _min_haversine_to_boundary(
            float(sel_lons[i]), float(sel_lats[i]), boundary_lons, boundary_lats
        )
        if dist > max_dist_km:
            continue
        sid = str(sel_sids[i])
        current = best.get(sid)
        if current is None or dist < current:
            best[sid] = dist
    return [(dist, sel[sel["sid"] == sid]) for sid, dist in best.items()]


def _granule_bbox(granule: _Granule) -> tuple[float, float, float, float]:
    if granule.polygon is not None:
        minx, miny, maxx, maxy = granule.polygon.bounds
        return minx, miny, maxx, maxy
    lons = [p[0] for p in granule.boundary]
    lats = [p[1] for p in granule.boundary]
    return min(lons), min(lats), max(lons), max(lats)


def _min_haversine_to_boundary(
    lon: float, lat: float, boundary_lons: list[float], boundary_lats: list[float]
) -> float:
    """Minimum great-circle distance (km) from a point to a sampled boundary."""
    best = math.inf
    for blon, blat in zip(boundary_lons, boundary_lats, strict=True):
        d = _haversine_km(lon, lat, blon, blat)
        if d < best:
            best = d
    return best


def _haversine_km(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    """Great-circle distance in km between two (lon, lat) points."""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = phi2 - phi1
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return 2 * _EARTH_RADIUS_KM * math.asin(min(1.0, math.sqrt(a)))


def _min_signed_offset_hours(center: dt.datetime, point_dates: Any) -> float | None:
    """Signed minimum |offset| (hours) between ``center`` and the track point times.

    The sign follows the closest point: negative when the granule center precedes the
    closest track point (the granule was acquired before the cyclone position).
    """
    if len(point_dates) == 0:
        return None
    center_ts = pd.Timestamp(center)
    offsets = (center_ts - pd.to_datetime(point_dates, utc=True)).total_seconds() / 3600.0
    idx = int(np.argmin(np.abs(offsets)))
    return float(offsets[idx])


def _cyclone_year(sid: str) -> int | str:
    """The cyclone year from its ATCF sid (e.g. ``al022026`` → 2026)."""
    tail = sid[-4:]
    return int(tail) if tail.isdigit() else sid


def _catalog_span(catalog: pd.DataFrame) -> tuple[dt.date, dt.date] | None:
    if catalog.empty or "start_time" not in catalog.columns:
        return None
    times = catalog["start_time"].dropna()
    if times.empty:
        return None
    return (times.min().date(), times.max().date())


# --- HTML report -----------------------------------------------------------------


def render_cyclone_report(result: ColocationResult, tracks: pd.DataFrame) -> str:
    """Render a self-contained HTML report of the NISAR × cyclone colocations."""
    parts: list[str] = [
        _doctype(),
        _head(),
        _header(result),
        _kpi_cards(result),
        _summary_section(result),
        _detail_section(result),
        _map_section(result, tracks),
        _method_section(result),
        _footer(result),
        "</body>\n</html>\n",
    ]
    return "".join(parts)


def write_cyclone_report(
    result: ColocationResult,
    tracks: pd.DataFrame,
    output_file: Path,
    *,
    csv_file: Path | None = None,
) -> Path:
    """Write the HTML report (and optionally the colocation CSV) to disk."""
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(render_cyclone_report(result, tracks), encoding="utf-8")
    logger.info("Wrote cyclone colocation report %s", output_file)
    if csv_file is not None:
        csv_file.parent.mkdir(parents=True, exist_ok=True)
        result.colocations.to_csv(csv_file, index=False)
        logger.info("Wrote colocation CSV %s (%d row(s))", csv_file, len(result.colocations))
    return output_file


def _e(value: object) -> str:
    return html.escape(str(value))


def _doctype() -> str:
    return '<!doctype html>\n<html lang="en">\n'


def _head() -> str:
    return """<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>NISAR S-band × tropical cyclones</title>
<style>
body { font-family: -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
       margin: 0; background: #f6f7f9; color: #222; }
header { background: #3b1f5c; color: #fff; padding: 24px 32px; }
header h1 { margin: 0 0 4px; font-size: 24px; }
header p { margin: 0; color: #d6c4e8; font-size: 14px; }
main { max-width: 1100px; margin: 0 auto; padding: 24px 32px 48px; }
section { background: #fff; border: 1px solid #e3e6ea; border-radius: 8px;
          padding: 20px 24px; margin-bottom: 24px; }
h2 { margin-top: 0; font-size: 18px; border-bottom: 2px solid #3b1f5c; padding-bottom: 6px; }
.kpis { display: flex; flex-wrap: wrap; gap: 12px; }
.kpi { flex: 1 1 150px; background: #f3eefa; border-radius: 6px; padding: 12px 16px; }
.kpi .value { font-size: 22px; font-weight: 600; }
.kpi .label { font-size: 12px; color: #5a6472; text-transform: uppercase; letter-spacing: .04em; }
table { border-collapse: collapse; width: 100%; font-size: 13px; }
th, td { text-align: left; padding: 5px 8px; border-bottom: 1px solid #eef0f3; }
th { color: #5a6472; font-weight: 600; }
figure { margin: 16px 0; text-align: center; }
figure img { max-width: 100%; height: auto; border: 1px solid #e3e6ea; border-radius: 4px; }
footer { text-align: center; color: #8a93a0; font-size: 12px; padding: 16px; }
.empty { color: #8a93a0; font-style: italic; }
</style>
</head>
<body>
"""


def _header(result: ColocationResult) -> str:
    span = ""
    if result.catalog_span:
        span = f" — catalog {result.catalog_span[0]:%Y-%m-%d} to {result.catalog_span[1]:%Y-%m-%d}"
    return (
        "<header>\n<h1>NISAR S-band inventory × tropical cyclone tracks</h1>\n"
        f"<p>Bhoonidhi NISAR SSAR catalog{span} · CyclObs ATCF best tracks · generated "
        f"{result.generated_at:%Y-%m-%d %H:%M} UTC</p>\n</header>\n<main>\n"
    )


def _kpi_cards(result: ColocationResult) -> str:
    cards = [
        ("NISAR granules", f"{result.n_granules:,}"),
        ("Cyclones in window", f"{result.n_cyclones}"),
        ("Colocations", f"{len(result.colocations):,}"),
        ("Spatial threshold", f"{result.max_dist_km:.0f} km"),
        ("Temporal threshold", f"±{result.max_dt_hours:.0f} h"),
    ]
    body = "".join(
        f'<div class="kpi"><div class="value">{_e(value)}</div>'
        f'<div class="label">{_e(label)}</div></div>'
        for label, value in cards
    )
    return f'<section><h2>Overview</h2><div class="kpis">{body}</div></section>\n'


def _summary_section(result: ColocationResult) -> str:
    frame = result.colocations
    if frame.empty:
        return (
            "<section><h2>Per-cyclone summary</h2>"
            '<p class="empty">No granule falls within the thresholds of any cyclone track.</p>'
            "</section>\n"
        )
    summary = (
        frame.groupby(["cyclone_name", "cyclone_year", "sid"])
        .agg(
            n_granules=("granule_id", "nunique"),
            min_dist_km=("dtk_min_dist_km", "min"),
            min_dt_h=("dtk_dt_min", lambda s: float(s.abs().min())),
        )
        .reset_index()
        .sort_values("min_dist_km")
    )
    rows = "".join(
        "<tr>"
        f"<td>{_e(r.cyclone_name)}</td><td>{_e(r.cyclone_year)}</td><td>{_e(r.sid)}</td>"
        f"<td>{r.n_granules}</td><td>{r.min_dist_km:.1f}</td><td>{r.min_dt_h:.1f}</td>"
        "</tr>"
        for r in summary.itertuples(index=False)
    )
    return (
        "<section><h2>Per-cyclone summary</h2>"
        "<table><thead><tr><th>Cyclone</th><th>Year</th><th>SID</th>"
        "<th>Granules</th><th>Min dist (km)</th><th>Min |Δt| (h)</th></tr></thead>"
        f"<tbody>{rows}</tbody></table></section>\n"
    )


def _detail_section(result: ColocationResult) -> str:
    frame = result.colocations
    if frame.empty:
        return "<section><h2>Colocations</h2>" '<p class="empty">Nothing to list.</p></section>\n'
    shown = frame.head(500)
    rows = "".join(
        "<tr>"
        f"<td>{_e(r.granule_id)}</td><td>{_e(r.cyclone_name)}</td><td>{_e(r.sid)}</td>"
        f"<td>{_e(r.datatake_id)}</td><td>{r.dtk_min_dist_km:.1f}</td>"
        f"<td>{r.dtk_dt_min:.2f}</td>"
        "</tr>"
        for r in shown.itertuples(index=False)
    )
    more = (
        f"<p class='empty'>… {len(frame) - 500} more row(s) in the CSV export.</p>"
        if len(frame) > 500
        else ""
    )
    return (
        "<section><h2>Colocations (first 500)</h2>"
        "<table><thead><tr><th>Granule</th><th>Cyclone</th><th>SID</th>"
        "<th>Datatake</th><th>Min dist (km)</th><th>Δt (h)</th></tr></thead>"
        f"<tbody>{rows}</tbody></table>{more}</section>\n"
    )


def _map_section(result: ColocationResult, tracks: pd.DataFrame) -> str:
    try:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(11, 6))
        # matplotlib's named colormaps are not in the type stubs of every supported version,
        # so the tab10 colors are inlined (they are fixed hex values).
        palette = [
            "#1f77b4",
            "#ff7f0e",
            "#2ca02c",
            "#d62728",
            "#9467bd",
            "#8c564b",
            "#e377c2",
            "#7f7f7f",
            "#bcbd22",
            "#17becf",
        ]
        sids = list(tracks["sid"].unique())
        for k, sid in enumerate(sids):
            sub = tracks[tracks["sid"] == sid]
            ax.plot(
                sub["lon"],
                sub["lat"],
                "-",
                color=palette[k % len(palette)],
                linewidth=1.2,
                alpha=0.8,
                label=f"{sub['name'].iloc[0]} ({sid})",
            )
        ax.set_xlim(-180, 180)
        ax.set_ylim(-90, 90)
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        ax.set_title("Tropical cyclone tracks (CyclObs ATCF) — NISAR S-band colocation window")
        ax.legend(fontsize=7, loc="best")
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=120, bbox_inches="tight")
        plt.close(fig)
        data = base64.b64encode(buf.getvalue()).decode("ascii")
        return (
            "<section><h2>Tracks</h2>"
            f'<figure><img src="data:image/png;base64,{data}" alt="cyclone tracks"></figure>'
            "</section>\n"
        )
    except Exception as exc:  # noqa: BLE001 - a failing figure must not kill the report.
        logger.warning("Cyclone map could not be rendered: %s", exc)
        return (
            "<section><h2>Tracks</h2>"
            f'<p class="empty">Map could not be rendered ({_e(exc)}).</p></section>\n'
        )


def _method_section(result: ColocationResult) -> str:
    return (
        "<section><h2>Method</h2><ul>"
        "<li>Catalog: Bhoonidhi NISAR S-band (SSAR) daily Parquet files (RSLC + GSLC).</li>"
        "<li>Tracks: CyclObs ATCF best-track points, 15-min sampling "
        "(cyclobs.ifremer.fr/app/api/track).</li>"
        f"<li>A granule is colocalized with a cyclone when the minimum footprint-to-track "
        f"distance ≤ {result.max_dist_km:.0f} km and the minimum |time offset| between the "
        f"granule center time and a track point ≤ {result.max_dt_hours:.0f} h.</li>"
        "<li>``dtk_min_dist_km``: minimum great-circle distance between the granule footprint "
        "and the cyclone track. ``dtk_dt_min``: signed minimum offset in hours (negative = "
        "the granule was acquired before the closest track point).</li>"
        "</ul></section>\n"
    )


def _footer(result: ColocationResult) -> str:
    return (
        "</main>\n<footer>Generated by <code>bhoonidhi-metadata cyclones</code> on "
        f"{result.generated_at:%Y-%m-%d %H:%M} UTC</footer>\n"
    )

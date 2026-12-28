"""Extraction: raw Bhoonidhi STAC items to a normalized pandas DataFrame.

The normalized schema is deliberately identical to the one of the sibling ``metadata-asf``
project (same columns, same order, same types) so that the NISAR L-band (ASF) and S-band
(Bhoonidhi) catalogs can be cross-matched row by row:

* ``granule_id`` (str) — the STAC item id (a NISAR product file name);
* ``platform`` (str) — e.g. ``NISAR``;
* ``geometry`` (str WKT) — the acquisition footprint;
* ``start_time`` / ``stop_time`` (datetime UTC) — acquisition window;
* ``polarization`` (list[str]) — e.g. ``["HH", "HV"]``;
* ``beam_mode`` (str) — decoded from the granule name (bandwidth + polarization mode);
* ``product_type`` (str) — e.g. ``RSLC``, ``GSLC``;
* ``processing_level`` (str) — ``L1`` / ``L2``.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any, cast

import pandas as pd
import shapely.errors
import shapely.geometry

from bhoonidhi_metadata.profiles import get_profile
from bhoonidhi_metadata.profiles.nisar import expand_polarization, parse_granule_name
from bhoonidhi_metadata.utils import utc_datetime

logger = logging.getLogger(__name__)


#: Schema columns in their guaranteed order (identical to metadata-asf, AGENTS.md section 2).
COLUMNS: tuple[str, ...] = (
    "granule_id",
    "platform",
    "geometry",
    "start_time",
    "stop_time",
    "polarization",
    "beam_mode",
    "product_type",
    "processing_level",
)

#: Columns holding UTC timestamps, coerced to ``datetime64[ns, UTC]`` on the way out.
_DATETIME_COLUMNS: tuple[str, ...] = ("start_time", "stop_time")

#: Columns filled structurally or by derivation, never through a raw property lookup.
_STRUCTURAL_COLUMNS: frozenset[str] = frozenset({"geometry", "product_type", "processing_level"})


def to_dataframe(items: Sequence[dict[str, Any]], mission: str) -> pd.DataFrame:
    """Normalize a list of Bhoonidhi STAC items into the project's tabular schema.

    One row per acquisition with exactly :data:`COLUMNS` in that order. The Bhoonidhi NISAR
    items carry their acquisition start in the STAC-standard ``properties.datetime`` field
    (there is no ``stop_time`` property: the stop is decoded from the granule name), their
    polarization as a single mode code in ``properties.Polarization`` and their product type
    in the collection id (``NISAR_SSAR_RSLC`` → ``RSLC``).

    Args:
        items: raw STAC items returned by :func:`~bhoonidhi_metadata.search.search`.
        mission: CLI identifier of the mission, selecting the profile.

    Returns:
        DataFrame with one row per item and exactly the guaranteed column order/types. A
        missing or unparseable value never aborts the run: that cell stays empty and at most
        one WARNING is logged for each such field across the whole call.

    Raises:
        UnknownMissionError: if no profile is registered for ``mission``.
    """
    profile = get_profile(mission)
    level_by_type = {ptype: level for level, ptype in profile.supported_products}

    rows: dict[str, list[object]] = {column: [] for column in COLUMNS}
    missing: dict[str, int] = {}

    def note_missing(column: str) -> None:
        missing[column] = missing.get(column, 0) + 1

    for item in items:
        properties = dict(item.get("properties") or {})
        granule_id = str(item.get("id") or "")
        rows["granule_id"].append(granule_id or None)
        if not granule_id:
            note_missing("granule_id")

        # platform: the item property, falling back to the profile's value.
        platform = properties.get("Platform") or profile.platform
        rows["platform"].append(str(platform))

        # geometry: GeoJSON → WKT.
        footprint, footprint_missing = _footprint_wkt(item)
        rows["geometry"].append(footprint)
        if footprint_missing:
            note_missing("geometry")

        # start_time: properties.datetime (STAC standard on this catalogue).
        start_raw = properties.get("datetime") or properties.get("start_time")
        start = _safe_utc(start_raw, "start_time")
        rows["start_time"].append(start)
        if start is None:
            note_missing("start_time")

        # stop_time: no STAC property on this catalogue — decoded from the granule name.
        parsed = parse_granule_name(granule_id) if granule_id else None
        stop = parsed.stop_time if parsed is not None else None
        rows["stop_time"].append(stop)
        if stop is None:
            note_missing("stop_time")

        # polarization: the mode code property, expanded to letters; the granule-name POLE
        # mnemonic (first pair) is the fallback.
        pol_code = properties.get("Polarization")
        letters: list[str] = []
        if isinstance(pol_code, str) and pol_code:
            letters = expand_polarization(pol_code)
        if not letters and parsed is not None:
            letters = expand_polarization(parsed.pole_code[:2])
        rows["polarization"].append(letters or None)
        if not letters:
            note_missing("polarization")

        # beam_mode: decoded from the granule name by the profile (bandwidth + mode label).
        beam_mode = None
        if profile.decode_beam_mode is not None and granule_id:
            beam_mode = profile.decode_beam_mode(granule_id)
        rows["beam_mode"].append(beam_mode)
        if beam_mode is None:
            note_missing("beam_mode")

        # product_type: the collection id suffix, restricted to the profile's product types.
        collection = str(item.get("collection") or "")
        product_type = collection.rsplit("_", 1)[-1] if collection else None
        if product_type not in level_by_type:
            product_type = None
        rows["product_type"].append(product_type)
        if product_type is None:
            note_missing("product_type")

        rows["processing_level"].append(level_by_type.get(product_type) if product_type else None)
        if product_type is None:
            note_missing("processing_level")

    frame: pd.DataFrame = pd.DataFrame(rows)
    for column in _DATETIME_COLUMNS:
        frame[column] = pd.to_datetime(frame[column], utc=True)

    for column in sorted(missing):
        logger.warning(
            "%d/%d item(s) have no usable value for %r; the cell is left empty",
            missing[column],
            len(items),
            column,
        )
    return frame


def _footprint_wkt(item: dict[str, Any]) -> tuple[str | None, bool]:
    """Convert the item's GeoJSON footprint to WKT.

    Args:
        item: raw STAC item carrying a ``geometry`` field.

    Returns:
        ``(wkt, missing)``: the WKT string (``None`` when the footprint is absent, empty or
        malformed) and a flag telling whether a warning should be counted for this row.
    """
    geojson: object = item.get("geometry")
    if not geojson:
        return None, True
    try:
        shape = shapely.geometry.shape(cast(Any, geojson))
    except (AttributeError, TypeError, ValueError, shapely.errors.ShapelyError):
        logger.debug("Malformed footprint on %r", item.get("id", "?"))
        return None, True
    if shape.is_empty:
        return None, True
    return shape.wkt, False


def _safe_utc(value: object, column: str) -> Any:
    """Parse a raw timestamp, degrading to ``None`` (empty cell) on failure."""
    if value is None:
        return None
    try:
        return utc_datetime(cast("str", value))
    except ValueError:
        logger.debug("Unparseable %s: %r", column, value)
        return None


__all__ = ["COLUMNS", "to_dataframe"]

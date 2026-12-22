"""Bhoonidhi search wrapper: mission profile + client + window splitting."""

from __future__ import annotations

import datetime as dt
import logging
from typing import Any

import shapely.wkt

from bhoonidhi_metadata.auth import TokenManager, token_cache_default_path
from bhoonidhi_metadata.client import BhoonidhiClient
from bhoonidhi_metadata.config import Config
from bhoonidhi_metadata.credentials import load_credentials
from bhoonidhi_metadata.profiles import get_profile

logger = logging.getLogger(__name__)


def build_client(config: Config) -> BhoonidhiClient:
    """Assemble an authenticated :class:`BhoonidhiClient` from a validated :class:`Config`.

    Loads the credentials file, wires the token manager (with its persistence cache) and the
    shared HTTP session.

    Args:
        config: validated run configuration; must carry a readable :attr:`Config.credentials`.

    Returns:
        The ready-to-use client.

    Raises:
        ValueError: when the configuration carries no credentials path (harvest requires one).
    """
    if config.credentials is None:
        raise ValueError(
            "No Bhoonidhi credentials configured: set `credentials` in the configuration "
            "file or pass --credentials."
        )
    credentials = load_credentials(config.credentials)
    token_manager = TokenManager(
        base_url=config.base_url,
        credentials=credentials,
        cache_path=config.token_cache or token_cache_default_path(config.credentials),
    )
    return BhoonidhiClient(config.base_url, token_manager)


def search(
    client: BhoonidhiClient,
    mission: str,
    start: dt.date,
    end: dt.date,
    intersects_with: str | None = None,
    max_results: int = 500,
    product_types: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Search the Bhoonidhi catalogue for acquisitions of ``mission`` between two dates.

    All mission-specific data — collection ids, product types, default ocean WKT — comes from
    the mission profile. A window whose result set exceeds the per-call cap is searched by
    splitting it in half (see :meth:`BhoonidhiClient.search`), so the full result set is
    returned without relying on the catalogue's pagination links.

    Args:
        client: authenticated client (see :func:`build_client`).
        mission: CLI identifier of the mission, e.g. ``"NISAR"``, which must be registered in
            :data:`~bhoonidhi_metadata.profiles.MISSIONS`.
        start: first day (UTC) of the acquisition window, inclusive.
        end: last day (UTC) of the acquisition window, inclusive.
        intersects_with: WKT restricting to acquisitions that intersect this geometry; falls
            back to ``MissionProfile.default_ocean_wkt`` when `None`.
        max_results: hard cap on items per single API call (clamped to 500 by the API).
        product_types: optional restriction to a subset of the mission's supported product
            types (e.g. ``["RSLC"]``); when `None` every supported type of the profile is
            searched.

    Returns:
        Raw STAC items as plain dicts, not yet normalized. An empty list is a legitimate
        answer, not an error.

    Raises:
        UnknownMissionError: raised if ``mission`` has no registered profile.
    """
    profile = get_profile(mission)
    requested = product_types or profile.product_types
    # Match the requested product types against the collection ids (suffix after the last
    # underscore: NISAR_SSAR_RSLC -> RSLC) so `processing_levels: ["RSLC"]` narrows the
    # query server-side as well as the extraction below.
    collections = [
        collection
        for collection in profile.collections
        if collection.rsplit("_", 1)[-1] in requested
    ]
    if not collections:
        raise ValueError(
            f"No collection of mission {mission!r} matches product types {requested}; "
            f"available collections: {profile.collections}"
        )

    wkt = intersects_with or profile.default_ocean_wkt
    intersects: dict[str, Any] | None = None
    if wkt is not None:
        shape = shapely.wkt.loads(wkt)
        # ``__geo_interface__`` is already a JSON-serializable dict (tuples included).
        intersects = shape.__geo_interface__

    items = client.search(
        collections=collections,
        start=start,
        end=end,
        intersects=intersects,
        limit=max_results,
    )

    logger.info("Bhoonidhi search %s (%s..%s): %d item(s)", mission, start, end, len(items))
    return items


__all__ = ["build_client", "search"]

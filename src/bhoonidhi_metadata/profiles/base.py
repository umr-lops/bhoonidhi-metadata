"""Mission profiles: per-mission static description of the Bhoonidhi catalogue."""

from __future__ import annotations

from collections.abc import Callable


class MissionProfile:
    """Static description of a mission as exposed by the Bhoonidhi STAC catalogue.

    A profile groups every piece of knowledge that is specific to one mission, so that adding
    a new mission never requires touching the core code (search, extraction, export). One
    module per mission lives in this package and is registered in
    :data:`bhoonidhi_metadata.profiles.MISSIONS`.

    Args:
        name: CLI identifier (e.g. ``"NISAR"``).
        collections: STAC collection ids collected for this mission, in preference order
            (e.g. ``["NISAR_SSAR_RSLC", "NISAR_SSAR_GSLC"]``).
        supported_products: list of ``(processing_level, product_type)`` pairs that the
            catalog collects (e.g. ``("L1", "RSLC")``); the product type is matched against
            the collection id suffix and the granule name.
        default_ocean_wkt: WKT used to filter acquisitions towards ocean areas; ``None`` means
            "no geographic filtering".
        platform: normalized ``platform`` column value (default ``"NISAR"``).
        band: human-readable radar band label (e.g. ``"S"``) stored on the profile for
            reporting; ``None`` when not applicable.
        decode_beam_mode: optional callable deriving the ``beam_mode`` column from a
            ``granule_id`` (NISAR encodes the bandwidth and polarization mnemonic in the
            product file name); ``None`` leaves the column empty.
    """

    def __init__(
        self,
        name: str,
        collections: list[str],
        supported_products: list[tuple[str, str]],
        default_ocean_wkt: str | None = None,
        platform: str = "NISAR",
        band: str | None = None,
        decode_beam_mode: Callable[[str], str | None] | None = None,
    ) -> None:
        self.name = name
        self.collections = list(collections)
        self.supported_products = list(supported_products)
        self.default_ocean_wkt = default_ocean_wkt
        self.platform = platform
        self.band = band
        self.decode_beam_mode = decode_beam_mode

    @property
    def product_types(self) -> list[str]:
        """Every product type this profile collects (e.g. ``["RSLC", "GSLC"]``)."""
        return [ptype for _level, ptype in self.supported_products]


__all__ = ["MissionProfile"]

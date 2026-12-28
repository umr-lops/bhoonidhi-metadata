"""NISAR S-band (SSAR) mission profile, as exposed by the Bhoonidhi STAC catalogue.

Collections: ``NISAR_SSAR_RSLC`` (L1) and ``NISAR_SSAR_GSLC`` (L2) — the two products this
project collects, per the ticket scope.

Granule names follow the CATALYST pattern (18 underscore-separated tokens), e.g.::

    NISAR_S1_PR_RSLC_038_156_A_147_1000_DVNA_A_20261222T012712_20261222T012725_P00500_N_P_I_001
    0     1   2   3    4    5  6   7    8      9     10  11               12               ...

Token 1 carries the *band + processing level* (``S1`` for S-band RSLC, ``S2`` for S-band
GSLC, ``L1``/``L2`` for L-band), token 8 the *bandwidth mode code* (first two digits: the
main-band bandwidth in MHz) and token 9 the *polarization mnemonic* (first two characters:
the product band's polarization mode, second two characters: the other band, ``NA`` when not
applicable — the S-band product only carries one band, so only the first pair is used here).
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

from bhoonidhi_metadata.profiles.base import MissionProfile

#: Coarse default geographic filter: the whole planet. A real ocean-only polygon is a
#: deliberate refinement (see ``AGENTS.md`` section 13 on land-vs-ocean filtering).
_FULL_EARTH_WKT = "POLYGON((-180 -90, 180 -90, 180 90, -180 90, -180 -90))"

#: Polarization mode codes → letters, covering both the STAC ``Polarization`` property codes
#: (``HH``, ``VV``, ``CP`` …) and the granule-name ``POLE`` mnemonic codes (``SH``, ``SV``,
#: ``CR`` …). ``CP``/``CR`` is the S-band-only compact (hybrid circular) polarization.
_POL_LETTERS: dict[str, list[str]] = {
    # STAC property codes.
    "HH": ["HH"],
    "VV": ["VV"],
    "CP": ["RH", "RV"],
    "DH": ["HH", "HV"],
    "DV": ["VV", "VH"],
    "QP": ["HH", "HV", "VV", "VH"],
    "QD": ["HH", "VV"],
    "QQ": ["HH", "HV", "VV", "VH"],
    # Granule-name POLE mnemonic codes.
    "SH": ["HH"],
    "SV": ["VV"],
    "CR": ["RH", "RV"],
    "NA": [],
}

#: Human-readable label for each polarization mode code (both code families share labels).
_POL_LABELS: dict[str, str] = {
    "HH": "single-pol HH",
    "SH": "single-pol HH",
    "VV": "single-pol VV",
    "SV": "single-pol VV",
    "DH": "dual-pol HH/HV",
    "DV": "dual-pol VV/VH",
    "CP": "compact-pol RH/RV",
    "CR": "compact-pol RH/RV",
    "QP": "quad-pol HH/HV/VV/VH",
    "QD": "quasi-dual HH/VV",
    "QQ": "quasi-quad HH/HV + VV/VH",
}


@dataclass(frozen=True)
class GranuleName:
    """Parsed fields of a NISAR granule (product file) name.

    Attributes:
        band_level: token 1, e.g. ``"S1"`` (S-band level 1) or ``"S2"``.
        cycle: token 4 (cycle number, as text).
        track: token 5 (track number, as text).
        node: token 6 (``"A"`` ascending / ``"D"`` descending).
        frame: token 7 (frame number, as text).
        mode_code: token 8, the bandwidth mode code (e.g. ``"3700"``).
        pole_code: token 9, the polarization mnemonic (e.g. ``"CRNA"``).
        start_time: token 11, the acquisition start (UTC).
        stop_time: token 12, the acquisition stop (UTC).

        The datatake identifier (token 4..7 plus the start time) is available as
        :attr:`datatake_id`.
    """

    band_level: str
    cycle: str
    track: str
    node: str
    frame: str
    mode_code: str
    pole_code: str
    start_time: dt.datetime
    stop_time: dt.datetime

    @property
    def datatake_id(self) -> str:
        """NISAR datatake identifier: ``<cycle>_<track>_<node>_<start>`` (CATALYST pattern)."""
        return f"{self.cycle}_{self.track}_{self.node}_{self.start_time:%Y%m%dT%H%M%S}"


def parse_granule_name(granule_id: str) -> GranuleName | None:
    """Parse a NISAR granule name into its :class:`GranuleName` fields.

    Strips an optional ``.h5``-style suffix and requires the canonical ``NISAR_`` prefix plus
    18 underscore-separated tokens with well-formed time fields.

    Args:
        granule_id: the STAC item id (a NISAR product file name).

    Returns:
        The parsed fields, or ``None`` when the name does not match the expected shape so
        callers can degrade to empty cells rather than record bogus values.
    """
    stem = granule_id.strip()
    for suffix in (".slc.h5", ".h5"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
    tokens = stem.split("_")
    if len(tokens) < 18 or tokens[0] != "NISAR":
        return None

    def _time(token: str) -> dt.datetime | None:
        try:
            return dt.datetime.strptime(token, "%Y%m%dT%H%M%S").replace(tzinfo=dt.timezone.utc)
        except ValueError:
            return None

    start_time = _time(tokens[11])
    stop_time = _time(tokens[12])
    if start_time is None or stop_time is None:
        return None

    return GranuleName(
        band_level=tokens[1],
        cycle=tokens[4],
        track=tokens[5],
        node=tokens[6],
        frame=tokens[7],
        mode_code=tokens[8],
        pole_code=tokens[9],
        start_time=start_time,
        stop_time=stop_time,
    )


def expand_polarization(code: str) -> list[str]:
    """Expand a NISAR polarization mode code into its sorted list of letters.

    Args:
        code: a mode code such as ``"DH"`` (dual-pol HH/HV), ``"CP"`` (compact-pol RH/RV) or
            the granule-name mnemonic first half (``"SH"``, ``"CR"`` …).

    Returns:
        The de-duplicated sorted letters, e.g. ``["HH", "HV"]``; an empty list for an unknown
        code (the caller leaves the cell empty in that case).
    """
    letters = _POL_LETTERS.get(code.strip().upper(), [])
    return sorted(set(letters))


def polarization_label(code: str) -> str | None:
    """Human-readable polarization mode from its code, or ``None`` when unknown."""
    return _POL_LABELS.get(code.strip().upper())


def _decode_beam_mode(granule_id: str) -> str | None:
    """Decode a NISAR granule name into a ``"<bandwidth> MHz, <mode>"`` beam-mode label.

    The bandwidth is the first two digits of the ``MODE`` token (S-band products carry it in
    the *primary* position, e.g. ``3700`` → 37 MHz) and the polarization is the first pair of
    the ``POLE`` mnemonic (the product band, e.g. ``CRNA`` → compact-pol RH/RV).

    Args:
        granule_id: a NISAR RSLC/GSLC product file name (stem, without extension).

    Returns:
        e.g. ``"37 MHz, compact-pol RH/RV"``; ``None`` when the name does not parse.
    """
    parsed = parse_granule_name(granule_id)
    if parsed is None:
        return None
    parts: list[str] = []
    if parsed.mode_code.isdigit() and len(parsed.mode_code) == 4:
        bandwidth = int(parsed.mode_code[:2])
        if bandwidth:
            parts.append(f"{bandwidth} MHz")
    label = polarization_label(parsed.pole_code[:2])
    if label is not None:
        parts.append(label)
    return ", ".join(parts) if parts else None


#: NISAR S-band profile: the Bhoonidhi (NRSc) catalogue counterpart of the ASF NISAR profile.
nisar_profile = MissionProfile(
    name="NISAR",
    collections=["NISAR_SSAR_RSLC", "NISAR_SSAR_GSLC"],
    supported_products=[("L1", "RSLC"), ("L2", "GSLC")],
    default_ocean_wkt=_FULL_EARTH_WKT,
    platform="NISAR",
    band="S",
    decode_beam_mode=_decode_beam_mode,
)


__all__ = [
    "GranuleName",
    "expand_polarization",
    "nisar_profile",
    "parse_granule_name",
    "polarization_label",
]

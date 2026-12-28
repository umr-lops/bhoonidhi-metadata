"""Tests of the NISAR mission profile: granule-name parsing and polarization codes."""

from __future__ import annotations

import datetime as dt

import pytest

from bhoonidhi_metadata.profiles import MISSIONS, UnknownMissionError, get_profile
from bhoonidhi_metadata.profiles.nisar import (
    expand_polarization,
    nisar_profile,
    parse_granule_name,
    polarization_label,
)

RSLC_NAME = (
    "NISAR_S1_PR_RSLC_038_156_A_147_1000_DVNA_A_" "20261222T012712_20261222T012725_P00500_N_P_I_001"
)
GSLC_NAME = (
    "NISAR_S2_PR_GSLC_038_156_A_147_1000_DVNA_A_" "20261222T012712_20261222T012725_P00500_N_P_I_001"
)
CP_NAME = (
    "NISAR_S1_PR_RSLC_038_151_D_123_2500_CRNA_A_" "20261221T165358_20261221T165433_P00500_N_P_I_001"
)


def test_profile_registered() -> None:
    assert "NISAR" in MISSIONS
    profile = get_profile("NISAR")
    assert profile is nisar_profile
    assert profile.collections == ["NISAR_SSAR_RSLC", "NISAR_SSAR_GSLC"]
    assert profile.product_types == ["RSLC", "GSLC"]
    assert profile.supported_products == [("L1", "RSLC"), ("L2", "GSLC")]
    assert profile.platform == "NISAR"
    assert profile.band == "S"


def test_unknown_mission_lists_available() -> None:
    with pytest.raises(UnknownMissionError) as excinfo:
        get_profile("BIOMASS")
    assert "NISAR" in str(excinfo.value)


def test_parse_rslc_name() -> None:
    parsed = parse_granule_name(RSLC_NAME)
    assert parsed is not None
    assert parsed.band_level == "S1"
    assert parsed.cycle == "038"
    assert parsed.track == "156"
    assert parsed.node == "A"
    assert parsed.frame == "147"
    assert parsed.mode_code == "1000"
    assert parsed.pole_code == "DVNA"
    assert parsed.start_time == dt.datetime(2026, 12, 22, 1, 27, 12, tzinfo=dt.timezone.utc)
    assert parsed.stop_time == dt.datetime(2026, 12, 22, 1, 27, 25, tzinfo=dt.timezone.utc)
    assert parsed.datatake_id == "038_156_A_20261222T012712"


def test_parse_gslc_name_band_level() -> None:
    parsed = parse_granule_name(GSLC_NAME)
    assert parsed is not None
    assert parsed.band_level == "S2"


def test_parse_compact_pol_name() -> None:
    parsed = parse_granule_name(CP_NAME)
    assert parsed is not None
    assert parsed.band_level == "S1"
    assert parsed.node == "D"
    assert parsed.mode_code == "2500"
    assert parsed.pole_code == "CRNA"


def test_parse_strips_h5_suffix() -> None:
    parsed = parse_granule_name(RSLC_NAME + ".slc.h5")
    assert parsed is not None
    assert parsed.band_level == "S1"


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "not-a-nisar-name",
        "NISAR_S1_PR_RSLC_038_156_A_147_1000_DVNA_A_20261222T012712",  # too short
        "NISAR_S1_PR_RSLC_038_156_A_147_1000_DVNA_A_20261222T012712_20261222T012725_P00500_N_P_I",
        "SENTINEL1A_S1_PR_RSLC_038_156_A_147_1000_DVNA_A_"
        "20261222T012712_20261222T012725_P00500_N_P_I_001",
        # malformed time token
        "NISAR_S1_PR_RSLC_038_156_A_147_1000_DVNA_A_20261222T992712_20261222T012725_P00500_N_P_I_001",
    ],
)
def test_parse_rejects_bad_names(bad: str) -> None:
    assert parse_granule_name(bad) is None


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("HH", ["HH"]),
        ("VV", ["VV"]),
        ("DH", ["HH", "HV"]),
        ("DV", ["VH", "VV"]),
        ("CP", ["RH", "RV"]),
        ("CR", ["RH", "RV"]),
        ("SH", ["HH"]),
        ("NA", []),
        ("??", []),
        ("", []),
    ],
)
def test_expand_polarization(code: str, expected: list[str]) -> None:
    assert expand_polarization(code) == expected


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("DV", "dual-pol VV/VH"),
        ("CP", "compact-pol RH/RV"),
        ("CR", "compact-pol RH/RV"),
        ("SH", "single-pol HH"),
        ("XX", None),
    ],
)
def test_polarization_label(code: str, expected: str | None) -> None:
    assert polarization_label(code) == expected


def test_decode_beam_mode() -> None:
    assert nisar_profile.decode_beam_mode is not None
    assert nisar_profile.decode_beam_mode(RSLC_NAME) == "10 MHz, dual-pol VV/VH"
    assert nisar_profile.decode_beam_mode(CP_NAME) == "25 MHz, compact-pol RH/RV"
    assert nisar_profile.decode_beam_mode("garbage") is None

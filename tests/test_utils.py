"""Tests of the UTC timestamp coercion helper."""

from __future__ import annotations

import datetime as dt
from typing import cast

import pandas as pd
import pytest

from bhoonidhi_metadata.utils import utc_datetime


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("2026-12-22T01:27:12Z", dt.datetime(2026, 12, 22, 1, 27, 12, tzinfo=dt.timezone.utc)),
        (
            "2026-12-22T01:27:12.123Z",
            dt.datetime(2026, 12, 22, 1, 27, 12, 123000, tzinfo=dt.timezone.utc),
        ),
        ("2026-12-22T01:27:12+00:00", dt.datetime(2026, 12, 22, 1, 27, 12, tzinfo=dt.timezone.utc)),
        # Non-UTC offset is converted.
        (
            "2026-12-22T07:57:12+06:30",
            dt.datetime(2026, 12, 22, 1, 27, 12, tzinfo=dt.timezone.utc),
        ),
        # Naive input is UTC by project convention.
        (
            "2026-12-22T01:27:12",
            dt.datetime(2026, 12, 22, 1, 27, 12, tzinfo=dt.timezone.utc),
        ),
        (
            dt.datetime(2026, 12, 22, 1, 27, 12),
            dt.datetime(2026, 12, 22, 1, 27, 12, tzinfo=dt.timezone.utc),
        ),
        (
            dt.datetime(2026, 12, 22, 1, 27, 12, tzinfo=dt.timezone(dt.timedelta(hours=2))),
            dt.datetime(2026, 12, 21, 23, 27, 12, tzinfo=dt.timezone.utc),
        ),
        (
            dt.date(2026, 12, 22),
            dt.datetime(2026, 12, 22, 0, 0, 0, tzinfo=dt.timezone.utc),
        ),
    ],
)
def test_utc_datetime_parses(value: object, expected: dt.datetime) -> None:
    result = utc_datetime(cast("str | dt.datetime | dt.date | None", value))
    assert result is not None
    assert result == expected
    assert result.tzinfo is not None


@pytest.mark.parametrize(
    "value",
    [None, "", "   ", "not-a-timestamp", "2026-13-45T99:99:99Z"],
)
def test_utc_datetime_bad_values(value: object) -> None:
    coerced = cast("str | dt.datetime | dt.date | None", value)
    if value is None or (isinstance(value, str) and not value.strip()):
        assert utc_datetime(coerced) is None
    else:
        with pytest.raises(ValueError):
            utc_datetime(coerced)


def test_utc_datetime_pandas_timestamp() -> None:
    stamp = pd.Timestamp("2026-12-22 01:27:12", tz="UTC")
    assert utc_datetime(stamp) == dt.datetime(2026, 12, 22, 1, 27, 12, tzinfo=dt.timezone.utc)

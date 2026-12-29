"""Tests of the Bhoonidhi data client (search, pagination split, 401 re-auth, rate limit)."""

from __future__ import annotations

import datetime as dt
import json
from typing import Any

import pytest

from bhoonidhi_metadata.client import BhoonidhiClient, BhoonidhiError


class FakeResponse:
    def __init__(self, status_code: int, payload: Any = None, text: str = "") -> None:
        self.status_code = status_code
        self._payload = payload
        self.text = text if text else (json.dumps(payload) if payload is not None else "")

    def json(self) -> Any:
        if self._payload is None:
            raise ValueError("no JSON body")
        return self._payload


class FakeSession:
    """Answers ``session.request`` from a scripted list of responses."""

    def __init__(self, responses: list[FakeResponse]) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def request(self, method: str, url: str, **kwargs: Any) -> FakeResponse:
        self.calls.append({"method": method, "url": url, **kwargs})
        if not self.responses:
            raise AssertionError("FakeSession: no scripted response left")
        return self.responses.pop(0)


class StubTokenManager:
    """A TokenManager stand-in with a fixed token and an invalidation counter."""

    def __init__(self, token: str = "tok") -> None:
        self._token = token
        self.invalidations = 0

    def token(self) -> str:
        return self._token

    def invalidate(self) -> None:
        self.invalidations += 1


def _collection(n: int) -> dict[str, Any]:
    return {
        "type": "FeatureCollection",
        "features": [{"id": f"item-{i}"} for i in range(n)],
        "context": {"returned": n},
    }


def _client(
    responses: list[FakeResponse], token: str = "tok"
) -> tuple[BhoonidhiClient, FakeSession]:
    session = FakeSession(responses)
    return (
        BhoonidhiClient(
            "https://api.test",
            StubTokenManager(token),  # type: ignore[arg-type]
            session=session,  # type: ignore[arg-type]
            min_interval_s=0.0,
        ),
        session,
    )


def test_search_returns_features() -> None:
    client, session = _client([FakeResponse(200, _collection(3))])
    items = client.search(["C1"], dt.date(2026, 7, 14), dt.date(2026, 7, 14))
    assert [item["id"] for item in items] == ["item-0", "item-1", "item-2"]
    body = session.calls[0]["json"]
    assert body["collections"] == ["C1"]
    assert body["datetime"] == "2026-07-14T00:00:00Z/2026-07-14T23:59:59Z"
    assert body["limit"] == 500
    assert session.calls[0]["headers"]["Authorization"] == "Bearer tok"


def test_search_empty_404_body() -> None:
    client, _ = _client(
        [FakeResponse(404, {"ErrorCode": "404", "Description": "NO RESULTS FOUND"})]
    )
    assert client.search(["C1"], dt.date(2026, 1, 1), dt.date(2026, 1, 2)) == []


def test_search_splits_when_cap_reached() -> None:
    client, session = _client(
        [
            FakeResponse(200, _collection(500)),  # full window → split
            FakeResponse(200, _collection(200)),  # left half
            FakeResponse(200, _collection(300)),  # right half
        ]
    )
    items = client.search(["C1"], dt.date(2026, 7, 14), dt.date(2026, 7, 20))
    assert len(items) == 500
    assert len(session.calls) == 3
    # The split windows: 14..17 and 18..20.
    assert session.calls[1]["json"]["datetime"] == "2026-07-14T00:00:00Z/2026-07-17T23:59:59Z"
    assert session.calls[2]["json"]["datetime"] == "2026-07-18T00:00:00Z/2026-07-20T23:59:59Z"


def _items(first: int, last: int) -> dict[str, Any]:
    features = [{"type": "Feature", "id": f"g{i}"} for i in range(first, last)]
    return {"type": "FeatureCollection", "features": features}


def test_search_single_day_cap_splits_within_the_day() -> None:
    client, session = _client(
        [
            FakeResponse(200, _items(0, 500)),  # whole day, truncated
            FakeResponse(200, _items(0, 261)),  # morning
            FakeResponse(200, _items(260, 524)),  # afternoon, g260 spans the middle
        ]
    )
    items = client.search(["C1"], dt.date(2026, 9, 10), dt.date(2026, 9, 10))
    assert sorted(i["id"] for i in items) == sorted(f"g{i}" for i in range(524))
    assert [c["json"]["datetime"] for c in session.calls[1:]] == [
        "2026-09-10T00:00:00Z/2026-09-10T11:59:59Z",
        "2026-09-10T11:59:59Z/2026-09-10T23:59:59Z",
    ]


def test_search_within_day_recurses() -> None:
    client, session = _client(
        [
            FakeResponse(200, _items(0, 500)),
            FakeResponse(200, _items(0, 500)),  # morning capped too
            FakeResponse(200, _items(0, 300)),
            FakeResponse(200, _items(300, 600)),
            FakeResponse(200, _items(600, 700)),
        ]
    )
    items = client.search(["C1"], dt.date(2026, 9, 10), dt.date(2026, 9, 10))
    assert len(items) == 700
    assert len(session.calls) == 5


def test_search_within_day_stops_and_warns(caplog: pytest.LogCaptureFixture) -> None:
    client, _ = _client([FakeResponse(200, _items(0, 2)) for _ in range(5000)])
    items = client.search(["C1"], dt.date(2026, 9, 10), dt.date(2026, 9, 10), limit=2)
    assert len(items) == 2
    assert "may be incomplete" in caplog.text


def test_search_rejects_inverted_window() -> None:
    client, _ = _client([])
    with pytest.raises(ValueError):
        client.search(["C1"], dt.date(2026, 7, 20), dt.date(2026, 7, 14))


def test_search_passes_intersects() -> None:
    client, session = _client([FakeResponse(200, _collection(1))])
    geo = {"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 0]]]}
    client.search(["C1"], dt.date(2026, 7, 14), dt.date(2026, 7, 14), intersects=geo)
    assert session.calls[0]["json"]["intersects"] == geo


def test_401_triggers_reauth_and_retry() -> None:
    tokens = StubTokenManager("tok")
    session = FakeSession([FakeResponse(401, text="expired"), FakeResponse(200, _collection(2))])
    client = BhoonidhiClient(
        "https://api.test",
        tokens,  # type: ignore[arg-type]
        session=session,  # type: ignore[arg-type]
        min_interval_s=0.0,
    )
    items = client.search(["C1"], dt.date(2026, 7, 14), dt.date(2026, 7, 14))
    assert len(items) == 2
    assert tokens.invalidations == 1
    assert len(session.calls) == 2


def test_401_twice_is_fatal() -> None:
    session = FakeSession([FakeResponse(401, text="x"), FakeResponse(401, text="x")])
    client = BhoonidhiClient(
        "https://api.test",
        StubTokenManager(),  # type: ignore[arg-type]
        session=session,  # type: ignore[arg-type]
        min_interval_s=0.0,
    )
    with pytest.raises(BhoonidhiError, match="401"):
        client.search(["C1"], dt.date(2026, 7, 14), dt.date(2026, 7, 14))


def test_503_retried_then_success() -> None:
    client, session = _client(
        [FakeResponse(503, text="STAC connection failed"), FakeResponse(200, _collection(1))]
    )
    items = client.search(["C1"], dt.date(2026, 7, 14), dt.date(2026, 7, 14))
    assert len(items) == 1
    assert len(session.calls) == 2


def test_429_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    client, session = _client(
        [FakeResponse(429, text="rate limited"), FakeResponse(200, _collection(1))]
    )
    # The 429 handler sleeps 60 s in production; patch it out in the test.
    monkeypatch.setattr("bhoonidhi_metadata.client.time.sleep", lambda *_: None)
    items = client.search(["C1"], dt.date(2026, 7, 14), dt.date(2026, 7, 14))
    assert len(items) == 1
    assert len(session.calls) == 2


def test_unexpected_status_raises() -> None:
    client, _ = _client([FakeResponse(500, text="boom")])
    with pytest.raises(BhoonidhiError, match="500"):
        client.search(["C1"], dt.date(2026, 7, 14), dt.date(2026, 7, 14))


def test_unexpected_body_shape_raises() -> None:
    client, _ = _client([FakeResponse(200, {"weird": True})])
    with pytest.raises(BhoonidhiError, match="Unexpected"):
        client.search(["C1"], dt.date(2026, 7, 14), dt.date(2026, 7, 14))


def test_collections_list() -> None:
    client, _ = _client([FakeResponse(200, {"collections": [{"id": "A"}, {"id": "B"}]})])
    assert [c["id"] for c in client.collections()] == ["A", "B"]

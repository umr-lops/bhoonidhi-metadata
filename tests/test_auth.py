"""Tests of the token manager (password / refresh grants, cache persistence)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pytest

from bhoonidhi_metadata.auth import AuthenticationError, TokenManager, token_cache_default_path
from bhoonidhi_metadata.credentials import Credentials


class FakeResponse:
    def __init__(
        self, status_code: int, payload: dict[str, Any] | None = None, text: str = ""
    ) -> None:
        self.status_code = status_code
        self._payload = payload or {}
        self.text = text or json.dumps(self._payload)

    def json(self) -> dict[str, Any]:
        return self._payload


class FakeSession:
    """A requests.Session stand-in recording every call and answering from a script."""

    def __init__(self, responses: list[FakeResponse]) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def post(self, url: str, **kwargs: Any) -> FakeResponse:
        self.calls.append({"url": url, **kwargs})
        if not self.responses:
            raise AssertionError("FakeSession: no scripted response left")
        return self.responses.pop(0)


def _token_payload(
    access: str = "tok-1", expires_in: float = 1200.0, refresh: str = "ref-1"
) -> dict[str, Any]:
    return {"access_token": access, "expires_in": expires_in, "refresh_token": refresh}


def test_password_grant_persists_cache(tmp_path: Path) -> None:
    cache = tmp_path / ".credentials.token.json"
    session = FakeSession([FakeResponse(200, _token_payload())])
    manager = TokenManager(
        "https://api.test",
        Credentials(user_id="user", password="pass"),
        cache_path=cache,
        session=session,  # type: ignore[arg-type]
    )
    assert manager.token() == "tok-1"
    assert len(session.calls) == 1
    assert session.calls[0]["url"] == "https://api.test/auth/token"
    assert session.calls[0]["json"]["grant_type"] == "password"
    document = json.loads(cache.read_text())
    assert document["access_token"] == "tok-1"
    assert document["refresh_token"] == "ref-1"
    assert document["expires_at"] > time.time()


def test_cached_token_reused_without_network(tmp_path: Path) -> None:
    cache = tmp_path / ".credentials.token.json"
    cache.write_text(
        json.dumps(
            {
                "access_token": "cached",
                "expires_at": time.time() + 600,
                "refresh_token": "ref",
            }
        )
    )
    session = FakeSession([])
    manager = TokenManager(
        "https://api.test",
        Credentials(user_id="user", password="pass"),
        cache_path=cache,
        session=session,  # type: ignore[arg-type]
    )
    assert manager.token() == "cached"
    assert session.calls == []


def test_expired_token_triggers_refresh(tmp_path: Path) -> None:
    cache = tmp_path / ".credentials.token.json"
    cache.write_text(
        json.dumps(
            {
                "access_token": "stale",
                "expires_at": time.time() - 10,
                "refresh_token": "ref",
            }
        )
    )
    session = FakeSession([FakeResponse(200, _token_payload(access="fresh"))])
    manager = TokenManager(
        "https://api.test",
        Credentials(user_id="user", password="pass"),
        cache_path=cache,
        session=session,  # type: ignore[arg-type]
    )
    assert manager.token() == "fresh"
    assert session.calls[0]["json"]["grant_type"] == "refresh_token"
    assert session.calls[0]["json"]["refresh_token"] == "ref"


def test_refresh_failure_falls_back_to_password(tmp_path: Path) -> None:
    cache = tmp_path / ".credentials.token.json"
    cache.write_text(
        json.dumps(
            {
                "access_token": "stale",
                "expires_at": time.time() - 10,
                "refresh_token": "ref",
            }
        )
    )
    session = FakeSession(
        [
            FakeResponse(401, text="invalid refresh token"),
            FakeResponse(200, _token_payload(access="pw")),
        ]
    )
    manager = TokenManager(
        "https://api.test",
        Credentials(user_id="user", password="pass"),
        cache_path=cache,
        session=session,  # type: ignore[arg-type]
    )
    assert manager.token() == "pw"
    assert len(session.calls) == 2
    assert session.calls[1]["json"]["grant_type"] == "password"


def test_password_grant_rejection_raises(tmp_path: Path) -> None:
    session = FakeSession([FakeResponse(401, text="bad credentials")])
    manager = TokenManager(
        "https://api.test",
        Credentials(user_id="user", password="wrong"),
        cache_path=tmp_path / "t.json",
        session=session,  # type: ignore[arg-type]
    )
    with pytest.raises(AuthenticationError, match="401"):
        manager.token()


def test_malformed_payload_raises(tmp_path: Path) -> None:
    session = FakeSession([FakeResponse(200, {"unexpected": True})])
    manager = TokenManager(
        "https://api.test",
        Credentials(user_id="user", password="pass"),
        cache_path=tmp_path / "t.json",
        session=session,  # type: ignore[arg-type]
    )
    with pytest.raises(AuthenticationError, match="malformed"):
        manager.token()


def test_invalidate_removes_cache_file(tmp_path: Path) -> None:
    cache = tmp_path / ".credentials.token.json"
    cache.write_text(json.dumps({"access_token": "x", "expires_at": time.time() + 600}))
    manager = TokenManager(
        "https://api.test",
        Credentials(user_id="user", password="pass"),
        cache_path=cache,
        session=FakeSession([]),  # type: ignore[arg-type]
    )
    manager.invalidate()
    assert not cache.exists()


def test_unreadable_cache_reauthenticates(tmp_path: Path) -> None:
    cache = tmp_path / ".credentials.token.json"
    cache.write_text("not json")
    session = FakeSession([FakeResponse(200, _token_payload(access="re"))])
    manager = TokenManager(
        "https://api.test",
        Credentials(user_id="user", password="pass"),
        cache_path=cache,
        session=session,  # type: ignore[arg-type]
    )
    assert manager.token() == "re"


def test_default_cache_path_next_to_credentials(tmp_path: Path) -> None:
    creds = tmp_path / "credentials.yaml"
    assert token_cache_default_path(creds) == tmp_path / ".credentials.token.json"


def test_no_cache_keeps_token_in_memory() -> None:
    session = FakeSession([FakeResponse(200, _token_payload())])
    manager = TokenManager(
        "https://api.test",
        Credentials(user_id="user", password="pass"),
        session=session,  # type: ignore[arg-type]
    )
    assert manager.token() == "tok-1"
    assert manager.token() == "tok-1"
    assert len(session.calls) == 1

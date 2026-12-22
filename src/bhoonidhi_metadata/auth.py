"""Authentication against the Bhoonidhi API (OAuth 2.0 password / refresh grants).

The Bhoonidhi API issues short-lived JWT access tokens (``expires_in`` is around 1200 s) plus
long-lived refresh tokens. Token retrieval is rate limited (20 requests/hour per IP), so this
manager caches the token pair in a small JSON file and only talks to the token endpoint when
the cached access token is close to expiry — never once per API call, as the API specification
explicitly warns against.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import requests
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from bhoonidhi_metadata.credentials import Credentials

logger = logging.getLogger(__name__)

#: Error classes retried with exponential backoff before giving up.
_RETRYABLE: tuple[type[Exception], ...] = (
    requests.ConnectionError,
    requests.Timeout,
)


class AuthenticationError(RuntimeError):
    """The Bhoonidhi API rejected every credential strategy available to the token manager."""


class TokenManager:
    """Manage the Bhoonidhi access token: fetch, refresh, persist, invalidate.

    Args:
        base_url: Bhoonidhi API root, e.g. ``"https://bhoonidhi-api.nrsc.gov.in"``.
        credentials: the ``userId``/``password`` pair used for the password grant.
        cache_path: where the token pair is persisted between runs; ``None`` disables caching
            (the token is then fetched at most once per process lifetime, in memory).
        session: optional :class:`requests.Session` shared with the data client.
        safety_margin_s: an access token less than this many seconds from expiry is proactively
            refreshed.

    The persistence file holds ``{"access_token": ..., "expires_at": <unix epoch>,
    "refresh_token": ...}`` and is written atomically (tmp file + rename).
    """

    _TOKEN_PATH_SUFFIX = "/auth/token"

    def __init__(
        self,
        base_url: str,
        credentials: Credentials,
        cache_path: Path | None = None,
        session: requests.Session | None = None,
        safety_margin_s: float = 120.0,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._credentials = credentials
        self._cache_path = cache_path
        self._session = session or requests.Session()
        self._safety_margin_s = safety_margin_s
        self._memory: dict[str, float | str] = {}

    @property
    def cache_path(self) -> Path | None:
        """The persistence file, when enabled."""
        return self._cache_path

    def token(self) -> str:
        """Return a valid access token, refreshing it only when necessary.

        Resolution order: a still-valid cached token, then the refresh grant when a refresh
        token is cached, then the password grant. Every success is persisted (when caching is
        enabled) so the next process re-use avoids any network round trip.

        Returns:
            The bearer access token.

        Raises:
            AuthenticationError: when the API rejects both the refresh and the password grant
                (wrong credentials, or the account/IP is not authorized).
        """
        cached = self._load_cache()
        if cached is not None:
            access = str(cached["access_token"])
            expires_at = float(cached["expires_at"])
            if expires_at - time.time() > self._safety_margin_s:
                logger.debug(
                    "Reusing cached Bhoonidhi access token (expires in %.0f s).",
                    expires_at - time.time(),
                )
                return access
            if cached.get("refresh_token"):
                refreshed = self._try_refresh(str(cached["refresh_token"]))
                if refreshed is not None:
                    return refreshed
            logger.debug("Cached token expired; falling back to the password grant.")

        return self._password_grant()

    def invalidate(self) -> None:
        """Drop the cached token (used after an HTTP 401 on a data request)."""
        self._memory.clear()
        if self._cache_path is not None and self._cache_path.exists():
            try:
                self._cache_path.unlink()
            except OSError as exc:  # pragma: no cover - filesystem edge case.
                logger.debug("Could not remove token cache %s: %s", self._cache_path, exc)
        logger.info("Bhoonidhi token cache invalidated; a fresh token will be requested.")

    # -- internals ---------------------------------------------------------

    def _load_cache(self) -> dict[str, float | str] | None:
        """Read the in-memory or on-disk token state, or ``None`` when nothing is usable."""
        if self._memory:
            return dict(self._memory)
        if self._cache_path is None or not self._cache_path.exists():
            return None
        try:
            with self._cache_path.open(encoding="utf-8") as handle:
                document = json.load(handle)
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning(
                "Unreadable Bhoonidhi token cache %s (%s); re-authenticating.",
                self._cache_path,
                exc,
            )
            return None
        if not isinstance(document, dict):
            return None
        access = document.get("access_token")
        expires_at = document.get("expires_at")
        if not isinstance(access, str) or not access or not isinstance(expires_at, (int, float)):
            return None
        return {
            "access_token": access,
            "expires_at": float(expires_at),
            "refresh_token": document.get("refresh_token", ""),
        }

    def _persist(self, access_token: str, expires_in: float, refresh_token: str | None) -> None:
        expires_at = time.time() + float(expires_in)
        self._memory = {
            "access_token": access_token,
            "expires_at": expires_at,
            "refresh_token": refresh_token or "",
        }
        if self._cache_path is None:
            return
        try:
            self._cache_path.parent.mkdir(parents=True, exist_ok=True)
            payload: dict[str, Any] = {
                "access_token": access_token,
                "expires_at": expires_at,
                "refresh_token": refresh_token or "",
            }
            tmp = self._cache_path.with_suffix(".tmp")
            with tmp.open("w", encoding="utf-8") as handle:
                json.dump(payload, handle)
            tmp.replace(self._cache_path)
        except OSError as exc:  # pragma: no cover - filesystem edge case.
            logger.warning("Could not persist the Bhoonidhi token cache: %s", exc)

    def _request_token(self, payload: dict[str, str]) -> dict[str, Any]:
        """POST one grant to ``/auth/token`` with retry on network failures.

        Raises:
            AuthenticationError: on an HTTP 4xx (the API says the credentials are wrong or
                the session cap is reached); network errors after all retries are re-raised
                as-is (they are :class:`requests` exceptions, handled one layer up).
        """
        url = self._base_url + self._TOKEN_PATH_SUFFIX

        @retry(
            retry=retry_if_exception_type(_RETRYABLE),
            stop=stop_after_attempt(3),
            wait=wait_exponential(multiplier=1, max=60),
            reraise=True,
        )
        def attempt() -> dict[str, Any]:
            response = self._session.post(
                url, json=payload, timeout=60, headers={"Content-Type": "application/json"}
            )
            if response.status_code == 401:
                raise AuthenticationError(
                    f"Bhoonidhi /auth/token rejected the grant (HTTP 401): {response.text[:300]}"
                )
            if response.status_code != 200:
                raise AuthenticationError(
                    f"Bhoonidhi /auth/token returned HTTP {response.status_code}: "
                    f"{response.text[:300]}"
                )
            data: dict[str, Any] = response.json()
            return data

        return attempt()

    def _try_refresh(self, refresh_token: str) -> str | None:
        """Attempt the refresh grant; ``None`` when it fails (password grant is the fallback)."""
        try:
            data = self._request_token(
                {
                    "userId": self._credentials.user_id,
                    "refresh_token": refresh_token,
                    "grant_type": "refresh_token",
                }
            )
        except AuthenticationError as exc:
            logger.warning("Bhoonidhi refresh grant failed (%s); using the password grant.", exc)
            return None
        access = data.get("access_token")
        expires_in = data.get("expires_in")
        if not isinstance(access, str) or not access or expires_in is None:
            logger.warning("Bhoonidhi refresh grant returned a malformed token payload.")
            return None
        self._persist(access, float(expires_in), data.get("refresh_token"))
        logger.info("Bhoonidhi access token refreshed (valid %.0f s).", float(expires_in))
        return access

    def _password_grant(self) -> str:
        """Obtain a fresh token pair from the password grant and persist it."""
        data = self._request_token(
            {
                "userId": self._credentials.user_id,
                "password": self._credentials.password,
                "grant_type": "password",
            }
        )
        access = data.get("access_token")
        expires_in = data.get("expires_in")
        if not isinstance(access, str) or not access or expires_in is None:
            raise AuthenticationError(
                "Bhoonidhi password grant returned a malformed token payload "
                f"(keys: {sorted(data)})"
            )
        self._persist(access, float(expires_in), data.get("refresh_token"))
        logger.info(
            "Bhoonidhi access token obtained for user %s (valid %.0f s).",
            self._credentials.user_id,
            float(expires_in),
        )
        return access


def token_cache_default_path(credentials_path: Path) -> Path:
    """Default token cache location: next to the credentials file, hidden, machine-local."""
    return credentials_path.parent / f".{credentials_path.stem}.token.json"


__all__ = ["AuthenticationError", "TokenManager", "token_cache_default_path"]

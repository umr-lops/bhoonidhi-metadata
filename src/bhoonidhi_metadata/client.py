"""Data client for the Bhoonidhi STAC catalogue.

The Bhoonidhi Search API works on a STAC catalogue and follows the STAC search specifications:
a ``POST /data/search`` with a JSON body (``collections``, ``datetime``, ``intersects``,
``limit`` …) answered with a STAC ``FeatureCollection``. The API enforces a 3 requests/second
per IP rate limit on the search endpoint; the client throttles itself below that and backs off
60 s on an HTTP 429, as the specification recommends.
"""

from __future__ import annotations

import datetime as dt
import logging
import time
from typing import Any

import requests

from bhoonidhi_metadata.auth import TokenManager

logger = logging.getLogger(__name__)

#: Search results at or above the cap are re-queried over a smaller window (see
#: :meth:`BhoonidhiClient.search`); the API clamps ``limit`` to this value anyway.
MAX_PAGE_LIMIT = 500

#: Shortest window (seconds) still split when a single day hits the cap.
_MIN_SPLIT_S = 60

#: The catalogue answers HTTP 404 with a JSON error body when a search matches nothing; that is
#: a legitimate empty result, not a missing endpoint.
_EMPTY_MARKERS = ("NO RESULTS FOUND", "No results found")


class BhoonidhiError(RuntimeError):
    """The Bhoonidhi API returned an error that retries cannot fix."""


class _TransientError(RuntimeError):
    """A transient HTTP failure (429 rate limit, 503, …) worth retrying."""


class BhoonidhiClient:
    """Authenticated client of the Bhoonidhi data endpoints.

    Args:
        base_url: Bhoonidhi API root, e.g. ``"https://bhoonidhi-api.nrsc.gov.in"``.
        token_manager: the :class:`~bhoonidhi_metadata.auth.TokenManager` providing bearer
            tokens (and their invalidation on a 401).
        session: optional shared :class:`requests.Session`.
        min_interval_s: minimum spacing between two HTTP requests; keeps the client under the
            3 requests/second search rate limit with a safety margin.
    """

    def __init__(
        self,
        base_url: str,
        token_manager: TokenManager,
        session: requests.Session | None = None,
        min_interval_s: float = 0.4,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._tokens = token_manager
        self._session = session or requests.Session()
        self._min_interval_s = min_interval_s
        self._last_request_at = 0.0

    # -- public API ---------------------------------------------------------

    def collections(self) -> list[dict[str, Any]]:
        """List every STAC collection exposed by the catalogue.

        Returns:
            The collection documents (id, title, description, license, …).
        """
        data: Any = self._get("/data/collections")
        if isinstance(data, dict):
            raw: Any = data.get("collections", data.get("features", []))
        else:
            raw = data
        return [dict(item) for item in raw]

    def collection(self, collection_id: str) -> dict[str, Any]:
        """Fetch the document of one collection.

        Raises:
            BhoonidhiError: when the collection id is unknown.
        """
        document: dict[str, Any] = self._get(f"/data/collections/{collection_id}")
        return document

    def search(
        self,
        collections: list[str],
        start: dt.date,
        end: dt.date,
        intersects: dict[str, Any] | None = None,
        limit: int = MAX_PAGE_LIMIT,
    ) -> list[dict[str, Any]]:
        """Search STAC items of ``collections`` whose time of acquisition overlaps ``[start, end]``.

        A single query answers at most ``limit`` items (the API clamps ``limit`` to 500). When
        the cap is reached the window is split in half on calendar-day boundaries and the two
        halves are searched recursively; a single day at the cap is split further by time of
        day (see :meth:`_search_within_day`). No match escapes the result set, without relying
        on the catalogue's ``rel="next"`` pagination links (observed to be incomplete in the
        deployed version of the API).

        Args:
            collections: STAC collection ids, e.g. ``["NISAR_SSAR_RSLC", "NISAR_SSAR_GSLC"]``.
            start: first day (UTC) of the window, inclusive.
            end: last day of the window, inclusive; must not be before ``start``.
            intersects: optional GeoJSON geometry; items whose geometry intersects it.
            limit: page cap for one HTTP query (clamped to :data:`MAX_PAGE_LIMIT`).

        Returns:
            Every matching STAC item, as plain dicts, in catalogue order. An empty list is a
            legitimate answer, not an error.
        """
        if end < start:
            raise ValueError(f"Window end {end} is before its start {start}")
        cap = max(1, min(int(limit), MAX_PAGE_LIMIT))
        body: dict[str, Any] = {
            "collections": list(collections),
            "datetime": f"{start:%Y-%m-%d}T00:00:00Z/{end:%Y-%m-%d}T23:59:59Z",
            "limit": cap,
        }
        if intersects is not None:
            body["intersects"] = intersects

        items = self._search_once(body, window=(start, end))
        if len(items) < cap:
            return items

        if start == end:
            day_start = dt.datetime.combine(start, dt.time(0, 0, 0))
            day_end = dt.datetime.combine(start, dt.time(23, 59, 59))
            return self._search_within_day(body, day_start, day_end, items)

        mid = start + (end - start) // 2
        left = self.search(collections, start, mid, intersects=intersects, limit=cap)
        right = self.search(
            collections, mid + dt.timedelta(days=1), end, intersects=intersects, limit=cap
        )
        logger.info(
            "Bhoonidhi search hit the %d-item cap over %s..%s; the split windows returned %d "
            "+ %d item(s).",
            cap,
            start,
            end,
            len(left),
            len(right),
        )
        return left + right

    # -- internals ----------------------------------------------------------

    def _search_within_day(
        self,
        body: dict[str, Any],
        start: dt.datetime,
        end: dt.datetime,
        capped: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Split a window of at most one day whose query returned the cap (``capped``).

        Both halves include the middle instant, so an item there cannot be lost; items found
        in both halves are kept once. A window too short to split is returned as is, with a
        warning.
        """
        if (end - start).total_seconds() <= _MIN_SPLIT_S:
            logger.warning(
                "Bhoonidhi search returned the %d-item cap between %s and %s; the result may "
                "be incomplete.",
                len(capped),
                start,
                end,
            )
            return capped

        mid = (start + (end - start) / 2).replace(microsecond=0)
        unique: dict[str, dict[str, Any]] = {}
        for low, high in ((start, mid), (mid, end)):
            window = f"{low:%Y-%m-%dT%H:%M:%SZ}/{high:%Y-%m-%dT%H:%M:%SZ}"
            items = self._search_once({**body, "datetime": window}, window=(low, high))
            if len(items) >= body["limit"]:
                items = self._search_within_day(body, low, high, items)
            unique.update((str(item["id"]), item) for item in items)
        logger.info(
            "Bhoonidhi search hit the %d-item cap within %s..%s; the split returned %d item(s).",
            body["limit"],
            start,
            end,
            len(unique),
        )
        return list(unique.values())

    def _search_once(
        self, body: dict[str, Any], window: tuple[dt.date, dt.date]
    ) -> list[dict[str, Any]]:
        """Run one search query (retries included) and return its ``features``."""
        data = self._post("/data/search", body)
        if isinstance(data, dict) and data.get("type") == "FeatureCollection":
            features = data.get("features", [])
            context = data.get("context", {})
            logger.debug(
                "Bhoonidhi search %s..%s: %s (limit %s, SID %s).",
                window[0],
                window[1],
                context.get("returned"),
                body.get("limit"),
                context.get("SID"),
            )
            return list(features)
        if isinstance(data, dict) and str(data.get("Description", "")) in _EMPTY_MARKERS:
            logger.debug("Bhoonidhi search %s..%s: no result.", window[0], window[1])
            return []
        raise BhoonidhiError(
            f"Unexpected Bhoonidhi search response over {window[0]}..{window[1]}: "
            f"{str(data)[:300]}"
        )

    def _throttle(self) -> None:
        """Sleep just enough to stay under the configured request rate."""
        elapsed = time.monotonic() - self._last_request_at
        if elapsed < self._min_interval_s:
            time.sleep(self._min_interval_s - elapsed)
        self._last_request_at = time.monotonic()

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._tokens.token()}"}

    def _request(self, method: str, path: str, json_body: dict[str, Any] | None = None) -> Any:
        """Perform one authenticated HTTP call with 401 re-authentication and retry on 429/503.

        The first 401 of the call invalidates the cached token and retries once; a second 401
        is fatal (wrong credentials or non-whitelisted IP). A 429 waits 60 s (the API
        specification's recommendation) up to three times; a 503 or a network error is retried
        with exponential backoff (1 s, 2 s, 4 s …).
        """
        url = self._base_url + path
        reauth_done = False
        for attempt_no in range(4):
            self._throttle()
            try:
                response = self._session.request(
                    method,
                    url,
                    json=json_body,
                    headers=self._headers(),
                    timeout=120,
                )
            except (requests.ConnectionError, requests.Timeout) as exc:
                if attempt_no == 3:
                    raise BhoonidhiError(f"Bhoonidhi API {path} unreachable: {exc}") from exc
                wait_s = 2.0**attempt_no
                logger.warning(
                    "Bhoonidhi API %s network error (%s); retrying in %.0f s.", path, exc, wait_s
                )
                time.sleep(wait_s)
                continue

            if response.status_code == 401:
                if reauth_done:
                    raise BhoonidhiError(
                        "Bhoonidhi API returned HTTP 401 even after re-authentication: the "
                        "credentials are wrong or this system's IP is not whitelisted. "
                        f"Body: {response.text[:300]}"
                    )
                logger.warning(
                    "Bhoonidhi API returned HTTP 401; invalidating the token and retrying once."
                )
                self._tokens.invalidate()
                reauth_done = True
                continue
            if response.status_code == 429:
                if attempt_no == 3:
                    raise BhoonidhiError(
                        f"Bhoonidhi API {path} kept returning HTTP 429 (rate limit) after "
                        "three 60 s waits."
                    )
                logger.warning("Bhoonidhi API rate limit (HTTP 429); waiting 60 s before retrying.")
                time.sleep(60)
                continue
            if response.status_code == 503:
                if attempt_no == 3:
                    raise BhoonidhiError(
                        f"Bhoonidhi API {path} returned HTTP 503 (STAC connection failed) "
                        f"after all retries: {response.text[:200]}"
                    )
                wait_s = 2.0**attempt_no
                logger.warning(
                    "Bhoonidhi API %s unavailable (HTTP 503); retrying in %.0f s.", path, wait_s
                )
                time.sleep(wait_s)
                continue
            if response.status_code == 404:
                # The catalogue uses 404 for "no results"; let the caller interpret the body.
                return _safe_json(response)
            if response.status_code != 200:
                raise BhoonidhiError(
                    f"Bhoonidhi API {path} returned HTTP {response.status_code}: "
                    f"{response.text[:300]}"
                )
            return _safe_json(response)
        raise BhoonidhiError(f"Bhoonidhi API {path}: retries exhausted.")

    def _get(self, path: str) -> Any:
        return self._request("GET", path)

    def _post(self, path: str, json_body: dict[str, Any]) -> Any:
        return self._request("POST", path, json_body)


def _safe_json(response: requests.Response) -> Any:
    """Parse a JSON response body, degrading to the raw text on a non-JSON answer."""
    try:
        return response.json()
    except ValueError:
        return {"_raw": response.text[:500]}


__all__ = ["BhoonidhiClient", "BhoonidhiError", "MAX_PAGE_LIMIT"]

import logging
import threading
from collections.abc import Collection, Mapping
from datetime import datetime
from email.utils import parsedate_to_datetime
from urllib.parse import urljoin

import httpx

from arxiv_scaled.core.errors import DownloadLimitError, SourceError
from arxiv_scaled.core.ports import Clock
from arxiv_scaled.core.security import check_url

logger = logging.getLogger(__name__)

_RETRY_STATUS = frozenset({429, 500, 502, 503, 504})
_MAX_RETRY_AFTER = 300.0
_MAX_REDIRECTS = 5


class RateLimiter:
    """Holds a lock during each request, so there is one request at a time."""

    def __init__(self, clock: Clock, interval: float) -> None:
        self.clock = clock
        self.interval = interval
        self.lock = threading.Lock()
        self._last: float | None = None

    def wait(self) -> None:
        if self._last is not None:
            delay = self._last + self.interval - self.clock.monotonic()
            if delay > 0:
                self.clock.sleep(delay)

    def mark(self) -> None:
        self._last = self.clock.monotonic()


def _retry_after(value: str | None, now: datetime) -> float:
    if not value:
        return 0.0
    if value.strip().isdigit():
        return float(value)
    try:
        return max(0.0, (parsedate_to_datetime(value) - now).total_seconds())
    except (TypeError, ValueError):
        logger.warning("Ignored a Retry-After header that is not valid: %r", value)
        return 0.0


class Fetcher:
    def __init__(
        self,
        client: httpx.Client,
        limiter: RateLimiter,
        allowed_hosts: Collection[str],
        max_retries: int,
    ) -> None:
        self.client = client
        self.limiter = limiter
        self.allowed_hosts = allowed_hosts
        self.max_retries = max_retries

    def get(self, url: str, max_bytes: int, params: Mapping[str, str] | None = None) -> bytes:
        target = str(httpx.URL(url, params=params)) if params else url
        for _ in range(_MAX_REDIRECTS + 1):
            check_url(target, self.allowed_hosts)
            response_body, location = self._get_one(target, max_bytes)
            if location is None:
                return response_body
            target = urljoin(target, location)
        raise SourceError(f"'{url}' redirected too many times.", "Try again later.")

    def _get_one(self, url: str, max_bytes: int) -> tuple[bytes, str | None]:
        clock = self.limiter.clock
        for attempt in range(self.max_retries + 1):
            backoff = self.limiter.interval * 2**attempt
            with self.limiter.lock:
                self.limiter.wait()
                try:
                    with self.client.stream("GET", url, follow_redirects=False) as response:
                        status = response.status_code
                        if response.is_redirect:
                            return b"", response.headers.get("location", "")
                        if status == 200:
                            return self._read(response, url, max_bytes), None
                        retry_after = _retry_after(response.headers.get("retry-after"), clock.now())
                    fault = f"The server answered HTTP {status} for '{url}'."
                    if status not in _RETRY_STATUS:
                        raise SourceError(fault, "Check the ID or the query, then try again.")
                except httpx.TransportError as error:
                    fault = f"The request to '{url}' failed ({type(error).__name__})."
                    retry_after = 0.0
                finally:
                    self.limiter.mark()
            if attempt == self.max_retries or retry_after > _MAX_RETRY_AFTER:
                break
            logger.warning("%s Retry %d of %d.", fault, attempt + 1, self.max_retries)
            clock.sleep(max(backoff, retry_after))
        raise SourceError(fault, "Check the network connection, or try again later.")

    def _read(self, response: httpx.Response, url: str, max_bytes: int) -> bytes:
        limit = DownloadLimitError(
            f"'{url}' is larger than the limit of {max_bytes} bytes.",
            "Raise ARXIV_SCALED_INGEST__MAX_PDF_BYTES if you trust this file.",
        )
        declared = response.headers.get("content-length", "")
        if declared.isdigit() and int(declared) > max_bytes:
            raise limit
        body = bytearray()
        for piece in response.iter_bytes():
            body += piece
            if len(body) > max_bytes:
                raise limit
        return bytes(body)

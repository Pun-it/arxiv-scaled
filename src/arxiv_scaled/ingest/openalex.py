import json
import logging
from collections.abc import Iterator, Sequence
from datetime import date
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

import httpx

from arxiv_scaled.core.database import Database
from arxiv_scaled.core.errors import CreditBudgetError, SourceError
from arxiv_scaled.core.models import Work, parse_arxiv_id
from arxiv_scaled.core.ports import Clock
from arxiv_scaled.core.security import check_url
from arxiv_scaled.ingest.http import _retry_after

if TYPE_CHECKING:
    from arxiv_scaled.core.container import Container

logger = logging.getLogger(__name__)

# The API accepts 100 values in one OR filter and 100 results on one page.
BATCH = 100
_SELECT = (
    "id,doi,ids,title,publication_date,cited_by_count,counts_by_year,referenced_works,"
    "locations,is_retracted,primary_topic"
)
_MAX_BYTES = 20_000_000
# A longer wait means that the daily budget is used up.
_MAX_WAIT = 60.0
# Deep paging without a key stops here.
_MAX_RESULTS = 10_000


def short_id(value: str) -> str:
    return value.rsplit("/", 1)[-1]


def _arxiv_id(data: dict[str, Any]) -> str | None:
    urls = [(data.get("ids") or {}).get("arxiv")]
    urls += [(place or {}).get("landing_page_url") for place in data.get("locations") or []]
    for url in urls:
        parts = urlsplit(url or "")
        if parts.hostname in ("arxiv.org", "export.arxiv.org"):
            try:
                return parse_arxiv_id(f"https://arxiv.org{parts.path}")[0]
            except ValueError:
                logger.warning("Ignored an arXiv URL that has no valid ID: %r", url)
    return None


def parse_work(data: dict[str, Any]) -> Work:
    published = data.get("publication_date")
    doi = data.get("doi")
    topic = (data.get("primary_topic") or {}).get("field") or {}
    return Work(
        openalex_id=short_id(data["id"]),
        arxiv_id=_arxiv_id(data),
        doi=doi.removeprefix("https://doi.org/").lower() if doi else None,
        title=data.get("title") or "",
        published=date.fromisoformat(published) if published else None,
        cited_by_count=data.get("cited_by_count"),
        counts_by_year=tuple(
            sorted((y["year"], y["cited_by_count"]) for y in data.get("counts_by_year") or [])
        ),
        referenced_works=tuple(short_id(w) for w in data.get("referenced_works") or []),
        field=topic.get("display_name") or "",
        retracted=bool(data.get("is_retracted")),
    )


class OpenAlexClient:
    def __init__(
        self,
        client: httpx.Client,
        url: str,
        database: Database,
        clock: Clock,
        daily_credits: int,
        max_retries: int = 3,
        api_key: str | None = None,
    ) -> None:
        self.client = client
        self.url = url.rstrip("/")
        self.database = database
        self.clock = clock
        self.daily_credits = daily_credits
        self.max_retries = max_retries
        self._api_key = api_key
        with database.transaction() as connection:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS openalex_credits "
                "(day TEXT PRIMARY KEY, used INTEGER NOT NULL)"
            )

    def _today(self) -> str:
        return self.clock.now().date().isoformat()

    def credits_used_today(self) -> int:
        with self.database.read() as connection:
            row = connection.execute(
                "SELECT used FROM openalex_credits WHERE day = ?", (self._today(),)
            ).fetchone()
        return int(row["used"]) if row else 0

    def _spend(self, credits: int) -> None:
        with self.database.transaction() as connection:
            connection.execute(
                "INSERT INTO openalex_credits VALUES (?, ?) "
                "ON CONFLICT(day) DO UPDATE SET used = used + excluded.used",
                (self._today(), credits),
            )

    def _stop(self) -> CreditBudgetError:
        return CreditBudgetError(
            f"The OpenAlex budget for {self._today()} is used up.",
            "Run the command again after midnight UTC. It continues where it stopped.",
        )

    def _get(self, params: dict[str, str]) -> list[dict[str, Any]]:
        check_url(self.url, ("api.openalex.org",))
        if self._api_key:
            params = params | {"api_key": self._api_key}
        for attempt in range(self.max_retries + 1):
            if self.credits_used_today() >= self.daily_credits:
                raise self._stop()
            wait = float(2**attempt)
            try:
                with self.client.stream(
                    "GET", self.url, params=params, follow_redirects=False
                ) as response:
                    status = response.status_code
                    headers = response.headers
                    if status == 200:
                        body = bytearray()
                        for piece in response.iter_bytes():
                            body += piece
                            if len(body) > _MAX_BYTES:
                                raise SourceError(
                                    "The OpenAlex response is too large.",
                                    "Ask for fewer papers in one run.",
                                )
                        cost = headers.get("x-ratelimit-credits-used", "")
                        self._spend(int(cost) if cost.isdigit() else 1)
                        if headers.get("x-ratelimit-remaining") == "0":
                            self._spend(max(0, self.daily_credits - self.credits_used_today()))
                        results: list[dict[str, Any]] = json.loads(bytes(body))["results"]
                        return results
                if status != 429 and status < 500:
                    raise SourceError(
                        f"OpenAlex answered HTTP {status}.",
                        "Check ARXIV_SCALED_CITATIONS__API_KEY, then try again.",
                    )
                wait = max(wait, _retry_after(headers.get("retry-after"), self.clock.now()))
                if wait > _MAX_WAIT:
                    raise self._stop()
                fault = f"OpenAlex answered HTTP {status}."
            except httpx.TransportError as error:
                fault = f"The request to OpenAlex failed ({type(error).__name__})."
            except (ValueError, KeyError, TypeError) as error:
                raise SourceError(
                    "OpenAlex sent a response that cannot be read.", "Try again later."
                ) from error
            if attempt < self.max_retries:
                self.clock.sleep(wait)
        raise SourceError(fault, "Check the network connection, or try again later.")

    # Page numbers, because cursor paging needs a key.
    def _works(self, filter: str, limit: int, sort: str | None = None) -> list[Work]:
        works: list[Work] = []
        for page in range(1, _MAX_RESULTS // BATCH + 1):
            params = {"filter": filter, "select": _SELECT, "per-page": str(BATCH)}
            params |= {"page": str(page)} | ({"sort": sort} if sort else {})
            results = self._get(params)
            try:
                works += [parse_work(item) for item in results]
            except (ValueError, KeyError, TypeError, AttributeError) as error:
                raise SourceError(
                    "OpenAlex sent a work that cannot be read.", "Try again later."
                ) from error
            if len(results) < BATCH or len(works) >= limit:
                break
        return works[:limit]

    def _batches(self, name: str, values: Sequence[str]) -> Iterator[tuple[list[str], list[Work]]]:
        for start in range(0, len(values), BATCH):
            batch = list(values[start : start + BATCH])
            yield batch, self._works(f"{name}:{'|'.join(batch)}", _MAX_RESULTS)

    def by_arxiv(self, arxiv_ids: Sequence[str]) -> Iterator[tuple[list[str], list[Work]]]:
        # The IDs come from parse_arxiv_id, so they cannot change the filter syntax.
        return self._batches("arxiv", [parse_arxiv_id(value)[0] for value in arxiv_ids])

    def by_id(self, work_ids: Sequence[str]) -> Iterator[tuple[list[str], list[Work]]]:
        return self._batches("openalex", work_ids)

    def citing(self, work_ids: Sequence[str], limit: int) -> list[Work]:
        if not work_ids or limit <= 0:
            return []
        return self._works(f"cites:{'|'.join(work_ids[:BATCH])}", limit, "cited_by_count:desc")

    def close(self) -> None:
        self.client.close()


def build(container: "Container") -> OpenAlexClient:
    settings = container.settings
    key = settings.citations.api_key
    client = httpx.Client(
        headers={"User-Agent": settings.ingest.user_agent},
        timeout=settings.ingest.timeout_seconds,
    )
    return OpenAlexClient(
        client,
        settings.citations.url,
        container.database(),
        container.clock(),
        settings.citations.daily_credits,
        settings.ingest.max_retries,
        key.get_secret_value() if key else None,
    )

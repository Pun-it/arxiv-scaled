import re
from collections.abc import Callable
from datetime import UTC, date, datetime, time

from arxiv_scaled.core.errors import ArxivScaledError
from arxiv_scaled.core.models import Chunk, SearchFilter, parse_arxiv_id
from arxiv_scaled.core.taxonomy import load_taxonomy

_TOKEN = re.compile(
    r'(?<!\S)(cat|group|label|author|after|before|section|id|min_citations):("[^"]*"?|\S+)',
    re.IGNORECASE,
)
SQL_COLUMNS = ("arxiv_id", "categories", "labels", "authors", "section", "published")


class FilterError(ArxivScaledError):
    pass


def _category(value: str) -> str:
    for code in load_taxonomy():
        if code.casefold() == value.casefold():
            return code
    raise FilterError(f"'{value}' is not an arXiv category.", "Use a code such as cat:cs.LG.")


def _group(value: str) -> list[str]:
    wanted = value.casefold()
    codes = [
        code
        for code, category in load_taxonomy().items()
        if wanted in (category.group.casefold(), code.casefold())
        or code.casefold().startswith(f"{wanted}.")
    ]
    if not codes:
        raise FilterError(
            f"'{value}' is not an arXiv group.", "Use a form such as group:cs or group:math."
        )
    return codes


def _day(value: str, at: time) -> datetime:
    try:
        return datetime.combine(date.fromisoformat(value), at, UTC)
    except ValueError:
        raise FilterError(
            f"'{value}' is not a date.", "Use the form YYYY-MM-DD, such as after:2026-01-31."
        ) from None


# Splits "attention cat:cs.LG after:2026-01-01" into search words and a filter.
def parse_query(text: str) -> tuple[str, SearchFilter]:
    lists: dict[str, list[str]] = {
        name: [] for name in ("categories", "labels", "authors", "sections", "arxiv_ids")
    }
    dates: dict[str, datetime] = {}
    minimum: int | None = None

    def take(match: re.Match[str]) -> str:
        nonlocal minimum
        key, value = match[1].lower(), match[2].strip('"')
        if not value:
            raise FilterError(f"The filter '{key}:' has no value.", f"Write a value after {key}:.")
        if key == "cat":
            lists["categories"].append(_category(value))
        elif key == "group":
            lists["categories"].extend(_group(value))
        elif key == "label":
            lists["labels"].append(_category(value))
        elif key == "author":
            lists["authors"].append(value)
        elif key == "section":
            lists["sections"].append(value)
        elif key == "min_citations":
            if not (value.isascii() and value.isdigit()):
                raise FilterError(
                    f"'{value}' is not a citation count.", "Use a form such as min_citations:50."
                )
            minimum = int(value)
        elif key == "id":
            try:
                lists["arxiv_ids"].append(parse_arxiv_id(value)[0])
            except ValueError as error:
                raise FilterError(str(error), "Correct the id: filter.") from None
        elif key == "after":
            dates["published_after"] = _day(value, time.min)
        else:
            dates["published_before"] = _day(value, time.max)
        return " "

    words = " ".join(_TOKEN.sub(take, text).split())
    values = {name: tuple(dict.fromkeys(items)) for name, items in lists.items()}
    return words, SearchFilter(**values, **dates, min_citations=minimum)


# Values of one list field add up. The tighter date wins.
def merge_filters(first: SearchFilter, second: SearchFilter) -> SearchFilter:
    after = [d for d in (first.published_after, second.published_after) if d]
    before = [d for d in (first.published_before, second.published_before) if d]
    return SearchFilter(
        categories=tuple(dict.fromkeys(first.categories + second.categories)),
        labels=tuple(dict.fromkeys(first.labels + second.labels)),
        authors=tuple(dict.fromkeys(first.authors + second.authors)),
        arxiv_ids=tuple(dict.fromkeys(first.arxiv_ids + second.arxiv_ids)),
        sections=tuple(dict.fromkeys(first.sections + second.sections)),
        published_after=max(after, default=None),
        published_before=min(before, default=None),
        min_citations=max(
            (n for n in (first.min_citations, second.min_citations) if n is not None),
            default=None,
        ),
    )


def _codes(values: tuple[str, ...]) -> str:
    return f"|{'|'.join(values)}|"


# The values of SQL_COLUMNS. Python casefolds here because SQLite lower() is ASCII only.
def sql_row(chunk: Chunk) -> tuple[str, str, str, str, str, float]:
    meta = chunk.metadata
    return (
        chunk.arxiv_id,
        _codes(meta.categories),
        _codes(meta.labels),
        "\n".join(name.casefold() for name in meta.authors),
        chunk.section.casefold(),
        meta.published.timestamp(),
    )


def to_sql(filter: SearchFilter) -> tuple[str, list[str | float]]:
    clauses: list[str] = []
    params: list[str | float] = []

    def any_of(column: str, needles: list[str]) -> None:
        if needles:
            clauses.append("(" + " OR ".join([f"instr({column}, ?) > 0"] * len(needles)) + ")")
            params.extend(needles)

    any_of("categories", [f"|{code}|" for code in filter.categories])
    any_of("labels", [f"|{code}|" for code in filter.labels])
    any_of("authors", [name.casefold() for name in filter.authors])
    any_of("section", [name.casefold() for name in filter.sections])
    if filter.arxiv_ids:
        clauses.append(f"arxiv_id IN ({','.join('?' * len(filter.arxiv_ids))})")
        params.extend(filter.arxiv_ids)
    if filter.published_after:
        clauses.append("published >= ?")
        params.append(filter.published_after.timestamp())
    if filter.published_before:
        clauses.append("published <= ?")
        params.append(filter.published_before.timestamp())
    return " AND ".join(clauses) or "1", params


# The "query_parser" component, so that other packages use the same filter tokens.
def build_parser(container: object) -> Callable[[str, SearchFilter], tuple[str, SearchFilter]]:
    def parse(text: str, filter: SearchFilter) -> tuple[str, SearchFilter]:
        words, parsed = parse_query(text)
        return words, merge_filters(filter, parsed)

    return parse

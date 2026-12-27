"""Change of category and term shares over time. Shares correct for paper volume."""

import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from itertools import pairwise
from typing import TYPE_CHECKING, Literal

from arxiv_scaled.core.models import Paper, PaperStatus, SearchFilter

if TYPE_CHECKING:
    from arxiv_scaled.core.container import Container

_WORD = re.compile(r"[a-z][a-z-]{1,}[a-z]")
_STOP_WORDS = (
    "the and for with that this are from our have has can which these their its not but also "
    "such more than show shows paper propose proposed approach method methods results using use "
    "used based new novel model models however both while into over between across when where "
    "been being was were will may they them then thus each other one two three first second "
    "well often several many most all any some only very how what why who there here via "
    "work study studies present presents introduce achieves achieve performance demonstrate"
)
_STOP = frozenset(_STOP_WORDS.split())


@dataclass(frozen=True)
class Trend:
    kind: Literal["category", "term"]
    name: str
    earlier_count: int
    recent_count: int
    earlier_share: float
    recent_share: float
    # Two-proportion z score. A positive value is a rise.
    z: float


@dataclass(frozen=True)
class TrendReport:
    since: datetime
    until: datetime
    earlier_papers: int
    recent_papers: int
    # (period start, papers)
    volume: tuple[tuple[str, int], ...]
    rising: tuple[Trend, ...]
    falling: tuple[Trend, ...]


def terms(text: str) -> set[str]:
    words = _WORD.findall(text.lower())
    found = {w for w in words if w not in _STOP}
    found |= {f"{a} {b}" for a, b in pairwise(words) if a not in _STOP and b not in _STOP}
    return found


def z_score(earlier: int, earlier_total: int, recent: int, recent_total: int) -> float:
    if not earlier_total or not recent_total:
        return 0.0
    pooled = (earlier + recent) / (earlier_total + recent_total)
    spread = math.sqrt(pooled * (1 - pooled) * (1 / earlier_total + 1 / recent_total))
    return (recent / recent_total - earlier / earlier_total) / spread if spread else 0.0


def compare(
    kind: Literal["category", "term"],
    earlier: Sequence[set[str]],
    recent: Sequence[set[str]],
    min_count: int,
) -> list[Trend]:
    before = Counter(name for items in earlier for name in items)
    after = Counter(name for items in recent for name in items)
    return [
        Trend(
            kind,
            name,
            before[name],
            after[name],
            before[name] / len(earlier) if earlier else 0.0,
            after[name] / len(recent) if recent else 0.0,
            z_score(before[name], len(earlier), after[name], len(recent)),
        )
        for name in before.keys() | after.keys()
        if before[name] + after[name] >= min_count
    ]


# The window is cut in two halves of equal length.
def analyze(
    papers: Sequence[Paper],
    since: datetime,
    until: datetime,
    bucket_days: int = 7,
    top_k: int = 10,
    min_count: int = 3,
) -> TrendReport:
    middle = since + (until - since) / 2
    halves: tuple[list[Paper], list[Paper]] = ([], [])
    volume: Counter[int] = Counter()
    for paper in papers:
        if since <= paper.published <= until:
            halves[paper.published > middle].append(paper)
            volume[(paper.published - since).days // bucket_days] += 1
    earlier, recent = halves
    trends = compare(
        "category",
        [set(p.categories) for p in earlier],
        [set(p.categories) for p in recent],
        min_count,
    ) + compare(
        "term",
        [terms(f"{p.title}. {p.abstract}") for p in earlier],
        [terms(f"{p.title}. {p.abstract}") for p in recent],
        min_count,
    )
    ordered = sorted(trends, key=lambda t: (-t.z, t.name))
    buckets = (until - since).days // bucket_days + 1
    return TrendReport(
        since=since,
        until=until,
        earlier_papers=len(earlier),
        recent_papers=len(recent),
        volume=tuple(
            (f"{since + timedelta(days=i * bucket_days):%Y-%m-%d}", volume[i])
            for i in range(buckets)
        ),
        rising=tuple(t for t in ordered if t.z > 0)[:top_k],
        falling=tuple(t for t in reversed(ordered) if t.z < 0)[:top_k],
    )


def trend_report(
    container: "Container", days: int = 28, bucket_days: int = 7, top_k: int = 10
) -> TrendReport:
    until = container.clock().now()
    since = until - timedelta(days=days)
    records = container.state().list_papers(SearchFilter(published_after=since), limit=None)
    papers = [r.paper for r in records if r.status is PaperStatus.INDEXED]
    return analyze(papers, since, until, bucket_days, top_k)

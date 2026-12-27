import dataclasses
import math
from collections import Counter
from collections.abc import Iterable, Sequence
from datetime import date

import networkx as nx

from arxiv_scaled.core.models import BridgePaper, CategoryFlow, MissingPaper

# A citation speed from snapshots needs this many days between the first and the last.
_MIN_SPAN_DAYS = 14


@dataclasses.dataclass
class Node:
    key: str
    arxiv_id: str | None = None
    title: str = ""
    published: date | None = None
    count: int | None = None
    category: str = ""
    field: str = ""
    doi: str | None = None
    in_library: bool = False
    retracted: bool = False
    as_of: date | None = None
    counts_by_year: tuple[tuple[int, int], ...] = ()
    work_ids: list[str] = dataclasses.field(default_factory=list)


class CitationGraph:
    def __init__(self, nodes: dict[str, Node], edges: Iterable[tuple[str, str]]) -> None:
        self.nodes = nodes
        self.out: dict[str, set[str]] = {}
        self.into: dict[str, set[str]] = {}
        for citing, cited in edges:
            if citing == cited:
                continue
            for key in (citing, cited):
                nodes.setdefault(key, Node(key))
            self.out.setdefault(citing, set()).add(cited)
            self.into.setdefault(cited, set()).add(citing)

    def edges(self) -> list[tuple[str, str]]:
        return sorted((a, b) for a, targets in self.out.items() for b in targets)

    def library(self) -> list[str]:
        return sorted(key for key, node in self.nodes.items() if node.in_library)

    # Shared references over the geometric mean of the two reference counts.
    def coupling(self, first: str, second: str) -> float:
        return _cosine(self.out.get(first, set()), self.out.get(second, set()))

    # Shared citers over the geometric mean of the two citer counts.
    def cocitation(self, first: str, second: str) -> float:
        return _cosine(self.into.get(first, set()), self.into.get(second, set()))

    def relatedness(self, first: str, second: str) -> tuple[bool, float, float, float]:
        direct = second in self.out.get(first, ()) or first in self.out.get(second, ())
        coupling = self.coupling(first, second)
        cocitation = self.cocitation(first, second)
        return direct, coupling, cocitation, 0.2 * direct + 0.4 * coupling + 0.4 * cocitation

    def category_flows(self) -> list[CategoryFlow]:
        pairs: Counter[tuple[str, str]] = Counter()
        for citing, cited in self.edges():
            first, second = self.nodes[citing].category, self.nodes[cited].category
            if first and second:
                pairs[first, second] += 1
        total = sum(pairs.values())
        out: Counter[str] = Counter()
        into: Counter[str] = Counter()
        for (first, second), count in pairs.items():
            out[first] += count
            into[second] += count
        # Expected count if a citation chose its target by category size only.
        return [
            CategoryFlow(
                citing=first,
                cited=second,
                citations=count,
                lift=count * total / (out[first] * into[second]),
            )
            for (first, second), count in sorted(pairs.items(), key=lambda p: (-p[1], p[0]))
        ]

    # Participation coefficient: high when the neighbors of a paper are spread over categories.
    def bridges(self, top_k: int) -> list[BridgePaper]:
        found = []
        for key, node in self.nodes.items():
            near = self.out.get(key, set()) | self.into.get(key, set())
            counts = Counter(self.nodes[k].category or self.nodes[k].field for k in near)
            counts.pop("", None)
            links = sum(counts.values())
            if len(counts) < 2:
                continue
            spread = 1 - sum((c / links) ** 2 for c in counts.values())
            found.append(
                BridgePaper(
                    paper=key,
                    title=node.title,
                    categories=tuple(sorted(counts)),
                    links=links,
                    score=spread * math.log2(1 + links),
                )
            )
        return sorted(found, key=lambda b: (-b.score, b.paper))[:top_k]

    def missing(self, min_citers: int, top_k: int) -> list[MissingPaper]:
        found = []
        for key, citers in self.into.items():
            node = self.nodes[key]
            count = sum(self.nodes[c].in_library for c in citers)
            if not node.in_library and count >= min_citers:
                found.append(
                    MissingPaper(
                        paper=key,
                        arxiv_id=node.arxiv_id,
                        title=node.title,
                        cited_by_library=count,
                        citation_count=node.count,
                    )
                )
        found.sort(key=lambda m: (-m.cited_by_library, -(m.citation_count or -1), m.paper))
        return found[:top_k]

    def communities(self, keys: Sequence[str]) -> dict[str, int]:
        graph = nx.Graph()
        graph.add_nodes_from(sorted(keys))
        wanted = set(keys)
        graph.add_edges_from((a, b) for a, b in self.edges() if a in wanted and b in wanted)
        groups = nx.community.louvain_communities(graph, seed=0)
        ordered = sorted(groups, key=lambda g: (-len(g), min(g)))
        return {key: number for number, group in enumerate(ordered) for key in group}

    # Search path count: the path that most source-to-sink paths pass through.
    def main_path(self, keys: Sequence[str]) -> list[str]:
        def when(key: str) -> tuple[date, str]:
            return self.nodes[key].published or date.max, key

        order = sorted(keys, key=when)
        wanted = set(order)
        # Ideas flow from the older paper to the newer one. This order has no cycles.
        forward = {
            k: sorted(c for c in self.into.get(k, ()) if c in wanted and when(c) > when(k))
            for k in order
        }
        back: dict[str, list[str]] = {k: [] for k in order}
        for first, targets in forward.items():
            for second in targets:
                back[second].append(first)
        before: dict[str, int] = {}
        for key in order:
            before[key] = sum(before[p] for p in back[key]) or 1
        after: dict[str, int] = {}
        for key in reversed(order):
            after[key] = sum(after[n] for n in forward[key]) or 1
        best: dict[str, tuple[int, list[str]]] = {}
        for key in reversed(order):
            options = [
                (before[key] * after[n] + best[n][0], [key, *best[n][1]]) for n in forward[key]
            ]
            best[key] = max(options, default=(0, [key]), key=lambda o: (o[0], o[1]))
        score, path = max(
            (best[k] for k in order if not back[k]), default=(0, []), key=lambda o: (o[0], o[1])
        )
        return path if score else []


def _cosine(first: set[str], second: set[str]) -> float:
    if not first or not second:
        return 0.0
    return len(first & second) / math.sqrt(len(first) * len(second))


# Citations per year. None means unknown.
def speed(
    snapshots: Sequence[tuple[date, int]],
    counts_by_year: Sequence[tuple[int, int]],
    published: date | None,
    as_of: date,
) -> float | None:
    if len(snapshots) >= 2:
        (first_day, first), (last_day, last) = snapshots[0], snapshots[-1]
        days = (last_day - first_day).days
        if days >= _MIN_SPAN_DAYS:
            return (last - first) * 365 / days
    # The last full year. A year without citations is not in the list.
    year = as_of.year - 1
    if not counts_by_year or published is None or published.year > year:
        return None
    return float(dict(counts_by_year).get(year, 0))


# Share of the cohort with a lower count. Ties count one half.
def percentile(count: int, cohort: Sequence[int]) -> float:
    below = sum(c < count for c in cohort)
    equal = sum(c == count for c in cohort)
    return (below + 0.5 * equal) / len(cohort)

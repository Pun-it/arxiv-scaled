import logging
import threading
from collections.abc import Callable, Sequence
from datetime import date, timedelta
from itertools import combinations
from pathlib import Path
from typing import TYPE_CHECKING

from arxiv_scaled.citations import benchmark, export
from arxiv_scaled.citations.graph import CitationGraph, Node, percentile, speed
from arxiv_scaled.citations.intext import map_document
from arxiv_scaled.citations.store import CitationStore
from arxiv_scaled.core.errors import NotFoundError, SourceError
from arxiv_scaled.core.models import (
    BridgePaper,
    CategoryFlow,
    CitationContext,
    CitationMap,
    CitationSync,
    IngestReport,
    IngestRequest,
    MapNode,
    MissingPaper,
    PaperImpact,
    PaperRecord,
    PaperStatus,
    ReferenceBenchmark,
    ReferenceMap,
    Relatedness,
    Work,
    parse_arxiv_id,
)

if TYPE_CHECKING:
    from arxiv_scaled.core.container import Container

logger = logging.getLogger(__name__)

# A work that more library papers cite than this says little about any pair of them.
_MAX_COUPLING_CITERS = 50
# Frontier papers that get their own forward request. More of them share one request.
_SINGLE_REQUESTS = 5


def _arxiv_ids(values: Sequence[str]) -> list[str]:
    try:
        return list(dict.fromkeys(parse_arxiv_id(value)[0] for value in values))
    except ValueError as error:
        raise NotFoundError(str(error), "Correct the ID, then try again.") from None


# The rule for two works of one paper: most citations first, then the oldest (lowest) ID.
def _preference(work: Work) -> tuple[int, int]:
    count = -1 if work.cited_by_count is None else work.cited_by_count
    return -count, int(work.openalex_id[1:])


class DefaultCitationLibrary:
    def __init__(self, container: "Container") -> None:
        self._container = container
        self._store = CitationStore(container.database())
        self._settings = container.settings.citations
        self._lock = threading.RLock()
        self._cached: tuple[tuple[int, int], CitationGraph] | None = None

    def _records(self) -> list[PaperRecord]:
        records = self._container.state().list_papers(limit=None)
        return [r for r in records if r.status is PaperStatus.INDEXED]

    def _version(self) -> tuple[int, int]:
        with self._container.database().read() as connection:
            other = connection.execute("PRAGMA data_version").fetchone()[0]
            return connection.total_changes, other

    def graph(self) -> CitationGraph:
        with self._lock:
            state = self._container.state()
            version = self._version()
            if self._cached and self._cached[0] == version:
                return self._cached[1]
            groups: dict[str, list[Work]] = {}
            alias: dict[str, str] = {}
            fetched: dict[str, date] = {}
            for work, day in self._store.works():
                key = work.arxiv_id or work.openalex_id
                alias[work.openalex_id] = key
                fetched[work.openalex_id] = day
                groups.setdefault(key, []).append(work)
            nodes: dict[str, Node] = {}
            for key, group in groups.items():
                works = sorted(group, key=_preference)
                best = works[0]
                nodes[key] = Node(
                    key,
                    arxiv_id=best.arxiv_id,
                    title=best.title,
                    published=best.published,
                    count=best.cited_by_count,
                    field=best.field,
                    doi=best.doi,
                    retracted=any(w.retracted for w in works),
                    as_of=fetched[best.openalex_id],
                    counts_by_year=best.counts_by_year,
                    work_ids=[w.openalex_id for w in works],
                )
            for record in state.list_papers(limit=None):
                if record.status is not PaperStatus.INDEXED:
                    continue
                paper = record.paper
                node = nodes.setdefault(paper.arxiv_id, Node(paper.arxiv_id))
                node.arxiv_id, node.title, node.in_library = paper.arxiv_id, paper.title, True
                node.category = paper.primary_category
                # The arXiv date is the first version. OpenAlex can give a later venue date.
                node.published = paper.published.date()
            edges = [(alias.get(a, a), alias.get(b, b)) for a, b in self._store.edges()]
            for name in {n for edge in edges for n in edge} - nodes.keys():
                nodes[name] = Node(name, arxiv_id=None if name.startswith("W") else name)
            self._cached = version, CitationGraph(nodes, edges)
            return self._cached[1]

    # Saves each batch at once, so that a later run continues after a stop.
    def sync(self, arxiv_ids: Sequence[str] | None = None, force: bool = False) -> CitationSync:
        with self._lock:
            source = self._container.citation_source()
            now = self._container.clock().now()
            before = source.credits_used_today()
            ids = (
                [r.paper.arxiv_id for r in self._records()]
                if arxiv_ids is None
                else _arxiv_ids(arxiv_ids)
            )
            fresh = now - timedelta(days=self._settings.refresh_days)
            checked = set() if force else self._store.checked_since(fresh)
            stale = [i for i in ids if i not in checked]
            matched: dict[str, set[str]] = {}
            missing: list[str] = []
            references = 0
            stopped = None
            try:
                for batch, works in source.by_arxiv(stale):
                    self._store.save_works(works, now)
                    self._store.mark_checked(batch, now)
                    for work in works:
                        if work.arxiv_id in batch:
                            matched.setdefault(work.arxiv_id, set()).add(work.openalex_id)
                    missing += [i for i in batch if i not in matched]
                wanted = self._unknown_references(ids, checked)
                for batch, works in source.by_id(wanted):
                    self._store.save_works(works, now)
                    self._store.mark_checked(batch, now)
                    references += len(works)
            except SourceError as error:
                stopped = str(error)
                logger.warning("The citation sync stopped early. %s", error)
            return CitationSync(
                requested=len(stale),
                found=len(matched),
                missing=tuple(missing),
                references=references,
                duplicates=tuple(sorted(k for k, v in matched.items() if len(v) > 1)),
                credits_used=max(0, source.credits_used_today() - before),
                stopped=stopped,
            )

    # References of these papers that have no work record. Most cited by the set first.
    def _unknown_references(self, ids: Sequence[str], checked: set[str]) -> list[str]:
        graph = self.graph()
        counts: dict[str, int] = {}
        for paper in ids:
            for key in graph.out.get(paper, ()):
                node = graph.nodes[key]
                if key.startswith("W") and not node.work_ids and key not in checked:
                    counts[key] = counts.get(key, 0) + 1
        ordered = sorted(counts, key=lambda k: (-counts[k], k))
        return ordered[: self._settings.max_reference_fetch]

    def impacts(self, arxiv_ids: Sequence[str]) -> dict[str, PaperImpact]:
        graph = self.graph()
        cohorts: dict[tuple[int, str], list[int]] = {}
        for peer in graph.nodes.values():
            if peer.in_library and peer.count is not None and peer.published:
                cohorts.setdefault((peer.published.year, peer.category), []).append(peer.count)
        snapshots = self._store.snapshots()
        found = {}
        for arxiv_id in set(arxiv_ids):
            node = graph.nodes.get(arxiv_id)
            if node is None or not node.work_ids or node.as_of is None:
                continue
            share = None
            if node.count is not None and node.published:
                cohort = cohorts.get((node.published.year, node.category), [])
                if len(cohort) >= self._settings.min_cohort:
                    share = percentile(node.count, cohort)
            found[arxiv_id] = PaperImpact(
                arxiv_id=arxiv_id,
                citation_count=node.count,
                as_of=node.as_of,
                published=node.published,
                percentile=share,
                citations_per_year=speed(
                    snapshots.get(node.work_ids[0], []),
                    node.counts_by_year,
                    node.published,
                    node.as_of,
                ),
                retracted=node.retracted,
            )
        return found

    def cited_at_least(self, count: int) -> list[str]:
        graph = self.graph()
        return [
            key
            for key in graph.library()
            if (number := graph.nodes[key].count) is not None and number >= count
        ]

    def links(self) -> list[tuple[str, str, float]]:
        graph = self.graph()
        library = set(graph.library())
        weights: dict[tuple[str, str], float] = {}
        for citing, cited in graph.edges():
            if citing in library and cited in library:
                weights[citing, cited] = weights.get((citing, cited), 0.0) + 1.0
                # A walk goes back to the citing paper less often.
                weights[cited, citing] = weights.get((cited, citing), 0.0) + 0.5
        pairs: set[tuple[str, str]] = set()
        for citers in graph.into.values():
            inside = sorted(citers & library)
            if len(inside) <= _MAX_COUPLING_CITERS:
                pairs.update(combinations(inside, 2))
        for first, second in pairs:
            strength = graph.coupling(first, second)
            for edge in ((first, second), (second, first)):
                weights[edge] = weights.get(edge, 0.0) + strength
        return [(a, b, w) for (a, b), w in sorted(weights.items())]

    def direct_citations(self) -> list[tuple[str, str]]:
        graph = self.graph()
        library = set(graph.library())
        return [(a, b) for a, b in graph.edges() if a in library and b in library]

    def neighbors(self, arxiv_id: str) -> tuple[list[MapNode], list[MapNode]]:
        (key,) = _arxiv_ids([arxiv_id])
        graph = self.graph()
        if key not in graph.nodes:
            raise NotFoundError(
                f"There is no citation data for {key}.", "Run a citation sync for it first."
            )

        def nodes(keys: set[str]) -> list[MapNode]:
            found = [
                MapNode(
                    paper=k,
                    arxiv_id=(n := graph.nodes[k]).arxiv_id,
                    title=n.title,
                    published=n.published,
                    citation_count=n.count,
                    category=n.category,
                    field=n.field,
                    in_library=n.in_library,
                    retracted=n.retracted,
                )
                for k in keys
            ]
            return sorted(found, key=lambda n: (-(n.citation_count or 0), n.paper))

        return nodes(graph.out.get(key, set())), nodes(graph.into.get(key, set()))

    def related(self, arxiv_id: str, top_k: int = 10) -> list[Relatedness]:
        graph = self.graph()
        (key,) = _arxiv_ids([arxiv_id])
        if key not in graph.nodes:
            raise NotFoundError(f"There is no citation data for {key}.", "Sync the paper first.")
        found = []
        for other in graph.library():
            if other == key:
                continue
            direct, coupling, cocitation, score = graph.relatedness(key, other)
            if score:
                found.append(
                    Relatedness(
                        arxiv_id=other,
                        title=graph.nodes[other].title,
                        direct=direct,
                        coupling=coupling,
                        cocitation=cocitation,
                        score=score,
                    )
                )
        return sorted(found, key=lambda r: (-r.score, r.arxiv_id))[:top_k]

    def category_flows(self) -> list[CategoryFlow]:
        return self.graph().category_flows()

    def bridge_papers(self, top_k: int = 10) -> list[BridgePaper]:
        return self.graph().bridges(top_k)

    def missing_papers(self, min_citers: int = 2, top_k: int = 20) -> list[MissingPaper]:
        return self.graph().missing(min_citers, top_k)

    def ingest_missing(self, limit: int = 10, min_citers: int = 2) -> IngestReport:
        found = self.graph().missing(min_citers, len(self.graph().nodes))
        ids = tuple(m.arxiv_id for m in found if m.arxiv_id)[:limit]
        if not ids:
            raise NotFoundError(
                f"No missing paper with an arXiv ID has {min_citers} or more library citers.",
                "Sync more papers, or lower the minimum.",
            )
        return self._container.pipeline().run(IngestRequest(arxiv_ids=ids))

    def map_references(self, arxiv_id: str) -> ReferenceMap:
        (key,) = _arxiv_ids([arxiv_id])
        record = self._container.state().get(key)
        if record is None:
            raise NotFoundError(f"The paper {key} is not in the library.", "Ingest it first.")
        # Titles of the references make the title match possible.
        self.sync([key])
        data = self._container.source().download_pdf(record.paper)
        document = self._container.parser().parse(record.paper, data)
        result = map_document(document, list(self.graph().nodes.values()))
        targets = sorted({e.target for e in result.entries if e.target and e.target != key})
        self._store.save_references(key, targets, result.contexts)
        return result

    def _aliases(self, key: str) -> list[str]:
        node = self.graph().nodes.get(key)
        return [key, *(w for w in (node.work_ids if node else []) if w != key)]

    def why_cites(self, citing: str, cited: str) -> list[CitationContext]:
        first, second = _arxiv_ids([citing])[0], _arxiv_ids([cited])[0]
        found = [c for k in self._aliases(second) for c in self._store.contexts(k, first)]
        if found:
            return found
        self.map_references(first)
        return [c for k in self._aliases(second) for c in self._store.contexts(k, first)]

    def said_about(self, cited: str) -> list[CitationContext]:
        (key,) = _arxiv_ids([cited])
        return [c for k in self._aliases(key) for c in self._store.contexts(k)]

    def build_map(
        self,
        seeds: Sequence[str],
        backward: int = 1,
        forward: int = 1,
        max_nodes: int = 200,
        max_credits: int = 20,
    ) -> CitationMap:
        roots = _arxiv_ids(seeds)
        source = self._container.citation_source()
        start = source.credits_used_today()
        notes: list[str] = []
        synced = self.sync(roots)
        if synced.stopped:
            notes.append(synced.stopped)
        graph = self.graph()
        unknown = [r for r in roots if r not in graph.nodes]
        if unknown:
            notes.append(f"OpenAlex has no data for: {', '.join(unknown)}.")
        roots = [r for r in roots if r in graph.nodes]
        if not roots:
            raise NotFoundError(
                "No seed paper has citation data. " + " ".join(notes),
                "Check the IDs, then try again.",
            )
        selected = dict.fromkeys(roots[:max_nodes])
        up, down = list(selected), list(selected)

        def spent() -> bool:
            if source.credits_used_today() - start < max_credits:
                return False
            note = f"The map stopped at its limit of {max_credits} credits."
            if note not in notes:
                notes.append(note)
            return True

        try:
            for depth in range(max(backward, forward)):
                room = max_nodes - len(selected)
                if depth < backward and up and room > 0:
                    share = (room + 1) // 2 if depth < forward else room
                    up = self._step_back(up, selected, share, spent)
                    selected.update(dict.fromkeys(up))
                room = max_nodes - len(selected)
                if depth < forward and down and room > 0:
                    down = self._step_forward(down, selected, room, spent)
                    selected.update(dict.fromkeys(down))
        except SourceError as error:
            notes.append(str(error))
        if len(selected) >= max_nodes:
            notes.append(f"The map holds the limit of {max_nodes} papers. There can be more.")
        graph = self.graph()
        keys = [k for k in selected if k in graph.nodes]
        groups = graph.communities(keys)
        wanted = set(keys)
        return CitationMap(
            nodes=tuple(
                MapNode(
                    paper=k,
                    arxiv_id=(n := graph.nodes[k]).arxiv_id,
                    title=n.title,
                    published=n.published,
                    citation_count=n.count,
                    category=n.category,
                    field=n.field,
                    community=groups[k],
                    in_library=n.in_library,
                    seed=k in roots,
                    retracted=n.retracted,
                )
                for k in keys
            ),
            edges=tuple((a, b) for a, b in graph.edges() if a in wanted and b in wanted),
            main_path=tuple(graph.main_path(keys)),
            notes=tuple(notes),
        )

    def _step_back(
        self, frontier: list[str], selected: dict[str, None], room: int, spent: Callable[[], bool]
    ) -> list[str]:
        graph = self.graph()
        links: dict[str, int] = {}
        for key in frontier:
            for cited in graph.out.get(key, ()):
                if cited not in selected:
                    links[cited] = links.get(cited, 0) + 1
        chosen = sorted(links, key=lambda k: (-links[k], k))[:room]
        unknown = [k for k in chosen if k.startswith("W") and not graph.nodes[k].work_ids]
        if unknown and not spent():
            now = self._container.clock().now()
            for _, works in self._container.citation_source().by_id(unknown):
                self._store.save_works(works, now)
                if spent():
                    break
        graph = self.graph()
        # A work ID can turn into an arXiv ID after the fetch.
        renamed = {w: key for key, node in graph.nodes.items() for w in node.work_ids}
        return list(dict.fromkeys(k for c in chosen if (k := renamed.get(c, c)) not in selected))

    def _step_forward(
        self, frontier: list[str], selected: dict[str, None], room: int, spent: Callable[[], bool]
    ) -> list[str]:
        graph = self.graph()
        groups = [graph.nodes[k].work_ids for k in frontier if graph.nodes[k].work_ids]
        if len(groups) > _SINGLE_REQUESTS:
            groups = [[w for group in groups for w in group]]
        limit = min(self._settings.forward_limit, max(1, room // max(1, len(groups))))
        source = self._container.citation_source()
        now = self._container.clock().now()
        found: list[str] = []
        for work_ids in groups:
            if spent():
                break
            works = source.citing(work_ids, limit)
            self._store.save_works(works, now)
            found += [w.arxiv_id or w.openalex_id for w in works]
        return [k for k in dict.fromkeys(found) if k not in selected][:room]

    def export_map(self, citation_map: CitationMap, directory: Path) -> list[Path]:
        return export.export(citation_map, directory)

    def benchmark(
        self, k: int = 20, hidden_share: float = 0.2, seed: int = 0
    ) -> ReferenceBenchmark:
        embed = self._container.embedder().embed_documents
        return benchmark.run(self.graph(), embed, k, hidden_share, seed)


def build(container: "Container") -> DefaultCitationLibrary:
    return DefaultCitationLibrary(container)

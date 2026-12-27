import math
import random
from collections.abc import Callable, Mapping, Sequence

import numpy as np

from arxiv_scaled.citations.graph import CitationGraph
from arxiv_scaled.core.errors import NotFoundError
from arxiv_scaled.core.models import MethodScore, ReferenceBenchmark
from arxiv_scaled.core.ports import Vectors
from arxiv_scaled.index.fusion import reciprocal_rank_fusion

_MIN_REFERENCES = 5


def without_leaks(graph: CitationGraph, paper: str, hidden: set[str]) -> CitationGraph:
    """Removes each edge that tells the answer: the hidden ones, and all from later or
    citing papers, which can copy the reference list of the paper."""
    published = graph.nodes[paper].published
    later = {
        key
        for key, node in graph.nodes.items()
        if key != paper and published and node.published and node.published > published
    }
    blocked = later | graph.into.get(paper, set())
    edges = [
        (citing, cited)
        for citing, cited in graph.edges()
        if citing not in blocked
        and not (citing == paper and cited in hidden)
        and not (citing in hidden and cited == paper)
    ]
    return CitationGraph(dict(graph.nodes), edges)


def by_cocitation(graph: CitationGraph, paper: str) -> dict[str, float]:
    scores: dict[str, float] = {}
    for reference in graph.out.get(paper, set()):
        near = {c for citer in graph.into.get(reference, ()) for c in graph.out[citer]}
        for candidate in near:
            scores[candidate] = scores.get(candidate, 0.0) + graph.cocitation(reference, candidate)
    return scores


def by_coupling(graph: CitationGraph, paper: str) -> dict[str, float]:
    peers = {p for r in graph.out.get(paper, set()) for p in graph.into[r]} - {paper}
    scores: dict[str, float] = {}
    for peer in peers:
        weight = graph.coupling(paper, peer)
        for candidate in graph.out[peer]:
            scores[candidate] = scores.get(candidate, 0.0) + weight
    return scores


def _ranking(scores: Mapping[str, float], excluded: set[str]) -> list[str]:
    kept = [k for k, v in scores.items() if v > 0 and k not in excluded]
    return sorted(kept, key=lambda k: (-scores[k], k))


def run(
    graph: CitationGraph,
    embed: Callable[[Sequence[str]], Vectors],
    k: int,
    hidden_share: float,
    seed: int,
) -> ReferenceBenchmark:
    papers = [p for p in graph.library() if len(graph.out.get(p, ())) >= _MIN_REFERENCES]
    if not papers:
        raise NotFoundError(
            f"No indexed paper has {_MIN_REFERENCES} or more known references.",
            "Run a citation sync, or map the references of some papers, then try again.",
        )
    # Titles only, so that each candidate has the same kind of text.
    titled = sorted(key for key, node in graph.nodes.items() if node.title)
    vectors = embed([graph.nodes[key].title for key in titled])
    position = {key: n for n, key in enumerate(titled)}
    rng = random.Random(seed)  # noqa: S311
    methods = ("coupling", "cocitation", "embedding", "combined")
    recall: dict[str, list[float]] = {method: [] for method in methods}
    reciprocal: dict[str, list[float]] = {method: [] for method in methods}
    total_hidden = 0
    for paper in papers:
        references = sorted(graph.out[paper])
        count = min(len(references) - 1, max(1, math.ceil(hidden_share * len(references))))
        hidden = set(rng.sample(references, count))
        total_hidden += count
        cut = without_leaks(graph, paper, hidden)
        published = graph.nodes[paper].published
        # A later paper cannot be a reference. Hidden ones stay, whatever their date says.
        excluded = {paper, *cut.out.get(paper, set())} | {
            key
            for key, node in graph.nodes.items()
            if published and node.published and node.published > published and key not in hidden
        }
        similarity: dict[str, float] = {}
        if paper in position:
            values = np.asarray(vectors @ vectors[position[paper]])
            similarity = {key: float(values[n]) for key, n in position.items()}
        rankings = {
            "coupling": _ranking(by_coupling(cut, paper), excluded),
            "cocitation": _ranking(by_cocitation(cut, paper), excluded),
            "embedding": _ranking(similarity, excluded),
        }
        fused = reciprocal_rank_fusion(list(rankings.values()), _RRF_K)
        rankings["combined"] = _ranking(fused, excluded)
        for method, ranking in rankings.items():
            recall[method].append(len(hidden & set(ranking[:k])) / count)
            first = next((n for n, key in enumerate(ranking, start=1) if key in hidden), 0)
            reciprocal[method].append(1 / first if first else 0.0)
    return ReferenceBenchmark(
        cases=len(papers),
        hidden=total_hidden,
        k=k,
        scores=tuple(
            MethodScore(
                method=m,
                recall=sum(recall[m]) / len(papers),
                mrr=sum(reciprocal[m]) / len(papers),
                recalls=tuple(recall[m]),
                reciprocal_ranks=tuple(reciprocal[m]),
            )
            for m in methods
        ),
        case_dates=tuple(graph.nodes[paper].published for paper in papers),
    )


_RRF_K = 60

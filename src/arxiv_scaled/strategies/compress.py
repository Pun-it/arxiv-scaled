from collections.abc import Sequence
from itertools import combinations

import numpy as np
from scipy import sparse  # type: ignore[import-untyped]
from scipy.sparse.csgraph import shortest_path  # type: ignore[import-untyped]

from arxiv_scaled.core.container import Container
from arxiv_scaled.core.models import RetrievalRequest, SearchHit
from arxiv_scaled.strategies.base import traced
from arxiv_scaled.strategies.text import sentence_spans, terms

_MAX_QUESTION_TERMS = 8
_UNREACHED = -9999


# Returns the sentences on the short paths between the question terms in the sentence-term graph.
def walk(sentences: Sequence[set[str]], question: Sequence[str], max_hops: int) -> set[int]:
    vocabulary = {
        t: n for n, t in enumerate(dict.fromkeys(t for s in sentences for t in sorted(s)))
    }
    asked = [t for t in dict.fromkeys(question) if t in vocabulary][:_MAX_QUESTION_TERMS]
    if len(asked) < 2:
        return {n for n, words in enumerate(sentences) if asked and asked[0] in words}
    first = len(vocabulary)
    edges = [(vocabulary[t], first + n) for n, words in enumerate(sentences) for t in words]
    rows, columns = zip(*edges, strict=True)
    size = first + len(sentences)
    graph = sparse.csr_matrix((np.ones(len(edges)), (rows, columns)), shape=(size, size))
    sources = [vocabulary[t] for t in asked]
    distance, previous = shortest_path(
        graph, directed=False, unweighted=True, indices=sources, return_predecessors=True
    )
    kept: set[int] = set()
    for (i, _), (_, end) in combinations(enumerate(sources), 2):
        if distance[i, end] > max_hops:
            continue
        node = end
        while previous[i, node] != _UNREACHED:
            node = previous[i, node]
            if node >= first:
                kept.add(int(node) - first)
    # A question term that no path reaches still needs its sentences.
    for n, term in enumerate(asked):
        if not any(distance[n, other] <= max_hops for other in sources if other != sources[n]):
            kept |= {s for s, words in enumerate(sentences) if term in words}
    return kept


class CompressStrategy:
    """Keeps sentences on short paths between question terms. No LLM call."""

    def __init__(self, container: Container) -> None:
        self._container = container

    def retrieve(
        self, request: RetrievalRequest, hits: Sequence[SearchHit] = ()
    ) -> list[SearchHit]:
        settings = self._container.settings.strategies
        kept_hits = list(hits[: request.top_k])
        spans = [sentence_spans(hit.chunk.text) for hit in kept_hits]
        flat = [
            (h, s, set(terms(hit.chunk.text[start:end])))
            for h, hit in enumerate(kept_hits)
            for s, (start, end) in enumerate(spans[h])
        ]
        found = walk([w for _, _, w in flat], terms(request.query), settings.compress_max_hops)
        chosen: list[set[int]] = [set() for _ in kept_hits]
        width = settings.compress_neighbors
        for index in found:
            h, s, _ = flat[index]
            # The answer often follows the sentence that names the subject.
            chosen[h].update(range(s, min(len(spans[h]), s + width + 1)))
        result = []
        for rank, (hit, sentences, keep) in enumerate(zip(kept_hits, spans, chosen, strict=True)):
            if not keep:
                # With no match, the best hit stays complete. A missed answer costs more.
                if rank == 0 or not found:
                    result.append(traced(hit, "compress", hit.score))
                continue
            offsets = tuple(sentences[s] for s in sorted(keep))
            text = " ".join(hit.chunk.text[start:end] for start, end in offsets)
            short = hit.model_copy(
                update={"chunk": hit.chunk.model_copy(update={"text": text}), "spans": offsets}
            )
            result.append(traced(short, "compress", hit.score))
        return result


def _holds(texts: Sequence[str], answer: str) -> bool:
    return " ".join(answer.casefold().split()) in " ".join(" ".join(texts).casefold().split())


# Of the answers that the full passages hold, the share that the short passages still hold.
def answer_retention(
    full: Sequence[Sequence[str]], short: Sequence[Sequence[str]], answers: Sequence[str]
) -> float | None:
    held = [
        _holds(after, answer)
        for before, after, answer in zip(full, short, answers, strict=True)
        if _holds(before, answer)
    ]
    return sum(held) / len(held) if held else None


def build(container: Container) -> CompressStrategy:
    return CompressStrategy(container)

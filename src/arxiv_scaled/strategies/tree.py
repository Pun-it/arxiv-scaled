import json
import logging
import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from arxiv_scaled.core.container import Container
from arxiv_scaled.core.errors import LLMError
from arxiv_scaled.core.models import LLMTask, RetrievalRequest, SearchHit
from arxiv_scaled.core.ports import Vectors
from arxiv_scaled.strategies.base import Corpus, merge, pool_size
from arxiv_scaled.strategies.prompting import block, clean
from arxiv_scaled.strategies.prompting import request as llm_request
from arxiv_scaled.strategies.text import sentence_spans, terms

logger = logging.getLogger(__name__)

_SUMMARY_SENTENCES = 3
_LEVELS = 4


@dataclass
class Tree:
    # Nodes 0 to len(leaves)-1 are the chunks. The others are summaries.
    leaves: list[tuple[str, str]]
    children: list[list[int]]
    vectors: Vectors
    roots: list[int]
    summaries: list[str]


# The sentences whose words are most frequent in the group.
def extractive_summary(texts: Sequence[str]) -> str:
    sentences = [t[a:b] for t in texts for a, b in sentence_spans(t)]
    words = [terms(s) for s in sentences]
    frequency = Counter(w for found in words for w in found)
    scores = [sum(frequency[w] for w in found) / (len(found) or 1) for found in words]
    best = sorted(range(len(sentences)), key=lambda n: (-scores[n], n))[:_SUMMARY_SENTENCES]
    return " ".join(sentences[n] for n in sorted(best))


class TreeStrategy:
    """A tree of clusters. Summaries guide the search. Each hit is an original chunk."""

    def __init__(self, container: Container) -> None:
        self._container = container
        self._corpus = Corpus(container)
        self._built: tuple[str, Tree] | None = None
        with container.database().transaction() as connection:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS strategy_tree (signature TEXT PRIMARY KEY, "
                "summaries TEXT NOT NULL)"
            )

    def _summarize(self, texts: Sequence[str]) -> str:
        llm = self._container.llm()
        if llm is not None:
            data = "\n".join(block("passage", text[:1500]) for text in texts[:8])
            try:
                reply = llm.complete(
                    llm_request(
                        "Summarize the passages in three sentences.", data, LLMTask.SUMMARIZE
                    )
                )
                return clean(reply.text)
            except LLMError as error:
                logger.warning("Summary by model failed, using extracted sentences: %s", error)
        return extractive_summary(texts)

    def tree(self) -> Tree:
        signature = json.dumps(sorted(self._corpus.signatures().items()))
        if self._built is None or self._built[0] != signature:
            self._built = (signature, self._build(signature))
        return self._built[1]

    def _build(self, signature: str) -> Tree:
        from sklearn.cluster import KMeans

        branch = self._container.settings.strategies.tree_branch
        chunks = [
            c for paper in sorted(self._corpus.signatures()) for c in self._corpus.chunks(paper)
        ]
        leaves = [(c.arxiv_id, c.chunk_id) for c in chunks]
        embedder = self._container.embedder()
        stored = self._container.vector_store().get_vectors([c.chunk_id for c in chunks])
        vectors = [stored[c.chunk_id] for c in chunks]
        texts = [c.text for c in chunks]
        children: list[list[int]] = [[] for _ in chunks]
        with self._container.database().read() as connection:
            row = connection.execute(
                "SELECT summaries FROM strategy_tree WHERE signature = ?", (signature,)
            ).fetchone()
        saved: list[str] = json.loads(row[0]) if row else []
        summaries: list[str] = []
        level = list(range(len(chunks)))
        for _ in range(_LEVELS):
            if len(level) <= branch:
                break
            matrix = np.vstack([vectors[n] for n in level])
            count = math.ceil(len(level) / branch)
            labels = KMeans(count, n_init=1, random_state=0).fit_predict(matrix)
            above = []
            for label in sorted(set(labels.tolist())):
                members = [n for n, found in zip(level, labels, strict=True) if found == label]
                number = len(summaries)
                summary = (
                    saved[number]
                    if number < len(saved)
                    else self._summarize([texts[n] for n in members])
                )
                summaries.append(summary)
                above.append(len(texts))
                texts.append(summary)
                children.append(members)
                vectors.append(embedder.embed_documents([summary])[0])
            level = above
        with self._container.database().transaction() as connection:
            connection.execute("DELETE FROM strategy_tree")
            connection.execute(
                "INSERT INTO strategy_tree VALUES (?, ?)", (signature, json.dumps(summaries))
            )
        matrix = (
            np.vstack(vectors) if vectors else np.zeros((0, embedder.dimension), dtype=np.float32)
        )
        return Tree(leaves, children, matrix, level, summaries)

    def retrieve(
        self, request: RetrievalRequest, hits: Sequence[SearchHit] = ()
    ) -> list[SearchHit]:
        tree = self.tree()
        if not tree.leaves:
            return list(hits)
        leaves = len(tree.leaves)
        everything = self._corpus.hits(
            [(paper, chunk_id, 0.0) for paper, chunk_id in tree.leaves], request.filter, leaves
        )
        passing = {hit.chunk.chunk_id for hit in everything}
        # A node is open when a chunk below it passes the filter. Children come before parents.
        open_nodes = [False] * len(tree.children)
        for node, below in enumerate(tree.children):
            open_nodes[node] = (
                tree.leaves[node][1] in passing
                if node < leaves
                else any(open_nodes[child] for child in below)
            )
        similarity = tree.vectors @ self._container.embedder().embed_query(request.query)
        beam = self._container.settings.strategies.tree_beam
        size = pool_size(self._container, request)
        frontier = [n for n in tree.roots if open_nodes[n]]
        reached: set[int] = set()
        while frontier:
            reached |= {n for n in frontier if n < leaves}
            inner = sorted((n for n in frontier if n >= leaves), key=lambda n: -similarity[n])
            frontier = [c for n in inner[:beam] for c in tree.children[n] if open_nodes[c]]
        best = sorted(reached, key=lambda n: (-similarity[n], n))[:size]
        found = self._corpus.hits(
            [(tree.leaves[n][0], tree.leaves[n][1], float(similarity[n])) for n in best],
            request.filter,
            size,
        )
        return merge(hits, found, "tree")


def build(container: Container) -> TreeStrategy:
    return TreeStrategy(container)

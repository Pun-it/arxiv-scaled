from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from arxiv_scaled.core.errors import StorageError
from arxiv_scaled.core.models import Chunk, SearchFilter
from arxiv_scaled.index.embedders import HashingEmbedder
from arxiv_scaled.index.lexical import Fts5Index
from arxiv_scaled.index.vector_pinecone import PineconeVectorStore
from arxiv_scaled.index.vector_qdrant import QdrantVectorStore
from arxiv_scaled.index.vector_sqlite import SqliteVectorStore


class FakeIndex:
    """Implements the Pinecone calls and filter operators that the adapter uses."""

    def __init__(self) -> None:
        self.spaces: dict[str, dict[str, dict[str, Any]]] = {}

    def upsert(self, vectors: list[dict[str, Any]], namespace: str) -> None:
        self.spaces.setdefault(namespace, {}).update({v["id"]: v for v in vectors})

    def fetch(self, ids: list[str], namespace: str) -> Any:
        space = self.spaces.get(namespace, {})
        return SimpleNamespace(vectors={i: SimpleNamespace(**space[i]) for i in ids if i in space})

    def query(
        self,
        vector: list[float],
        top_k: int,
        namespace: str,
        filter: dict[str, Any] | None,
        include_metadata: bool,
    ) -> Any:
        def passes(meta: dict[str, Any]) -> bool:
            for key, rule in (filter or {}).items():
                values = meta[key] if isinstance(meta[key], list) else [meta[key]]
                if "$in" in rule and not set(values) & set(rule["$in"]):
                    return False
                if "$gte" in rule and meta[key] < rule["$gte"]:
                    return False
                if "$lte" in rule and meta[key] > rule["$lte"]:
                    return False
            return True

        matches = [
            SimpleNamespace(score=float(np.dot(vector, r["values"])), metadata=r["metadata"])
            for r in self.spaces.get(namespace, {}).values()
            if passes(r["metadata"])
        ]
        return SimpleNamespace(matches=sorted(matches, key=lambda m: -m.score)[:top_k])

    def list(self, prefix: str | None, namespace: str) -> Iterator[Any]:
        ids = [i for i in self.spaces.get(namespace, {}) if i.startswith(prefix or "")]
        yield SimpleNamespace(vectors=[SimpleNamespace(id=i) for i in ids])

    def delete(self, ids: list[str], namespace: str) -> None:
        for item in ids:
            del self.spaces[namespace][item]

    def describe_index_stats(self) -> Any:
        return SimpleNamespace(
            namespaces={
                name: SimpleNamespace(vector_count=len(s)) for name, s in self.spaces.items()
            }
        )


class FakePinecone:
    def __init__(self) -> None:
        self.indexes: dict[str, FakeIndex] = {}

    def list_indexes(self) -> Any:
        return SimpleNamespace(names=lambda: list(self.indexes))

    def create_index(self, name: str, dimension: int, metric: str, spec: object) -> None:
        self.indexes[name] = FakeIndex()

    def Index(self, name: str) -> FakeIndex:
        return self.indexes[name]

    def delete_index(self, name: str) -> None:
        del self.indexes[name]


@pytest.fixture(params=["sqlite", "qdrant", "pinecone"])
def store(request, container) -> Iterator[Any]:
    embedder = container.embedder()
    if request.param == "sqlite":
        yield SqliteVectorStore(container.database(), embedder, batch_size=2)
    elif request.param == "qdrant":
        pytest.importorskip("qdrant_client")
        built = QdrantVectorStore(":memory:", "test", embedder)
        yield built
        built.close()
    else:
        yield PineconeVectorStore(
            FakePinecone(), None, "test_index", embedder, container.database()
        )


@pytest.fixture
def corpus(make_paper) -> list[Chunk]:
    first = make_paper("2601.00001", authors=("Ada Lovelace", "Émile Zola"))
    second = make_paper(
        "2601.00002",
        title="Graph algorithms",
        authors=("Grace Hopper",),
        categories=("cs.DS",),
        primary_category="cs.DS",
        published=datetime(2025, 3, 1, tzinfo=UTC),
    )
    old = make_paper("hep-th/9901001", categories=("hep-th",), primary_category="hep-th")
    return [
        Chunk.build(first, 0, "sparse attention in transformers", section="Abstract"),
        Chunk.build(first, 1, "experiments on long documents", section="3 Results"),
        Chunk.build(second, 0, "shortest path graph search", section="Method", labels=("cs.LG",)),
        Chunk.build(old, 0, "string theory and branes", section="Introduction"),
    ]


def _fill(store: Any, container: Any, corpus: list[Chunk]) -> None:
    store.upsert(corpus, container.embedder().embed_documents([c.text for c in corpus]))


FILTERS = [
    SearchFilter(),
    SearchFilter(categories=("cs.DS",)),
    SearchFilter(categories=("cs.CL", "hep-th")),
    SearchFilter(labels=("cs.LG",)),
    SearchFilter(authors=("LOVE",)),
    SearchFilter(authors=("émile",)),
    SearchFilter(authors=("nobody",)),
    SearchFilter(sections=("result",)),
    SearchFilter(arxiv_ids=("hep-th/9901001",)),
    SearchFilter(published_after=datetime(2026, 1, 1, tzinfo=UTC)),
    SearchFilter(published_before=datetime(2025, 3, 1, tzinfo=UTC)),
    SearchFilter(categories=("cs.LG",), sections=("abstract",)),
]


@pytest.mark.parametrize("filter", FILTERS)
def test_search_filter_agrees_with_reference(store, container, corpus, filter) -> None:
    _fill(store, container, corpus)
    hits = store.search(container.embedder().embed_query("graph attention"), 10, filter)
    assert {h.chunk.chunk_id for h in hits} == {
        c.chunk_id for c in corpus if filter.matches_chunk(c)
    }


def test_filter_applies_before_top_k(store, container, corpus) -> None:
    _fill(store, container, corpus)
    query = container.embedder().embed_query("sparse attention in transformers")
    hits = store.search(query, 1, SearchFilter(categories=("hep-th",)))
    assert [h.chunk.arxiv_id for h in hits] == ["hep-th/9901001"]


def test_search_is_exact_cosine_best_first(store, container, corpus) -> None:
    _fill(store, container, corpus)
    embedder = container.embedder()
    query = embedder.embed_query("shortest path graph search")
    hits = store.search(query, 3, SearchFilter())
    expected = sorted((embedder.embed_documents([c.text for c in corpus]) @ query), reverse=True)
    assert [h.score for h in hits] == pytest.approx(expected[:3], abs=1e-5)
    assert hits[0].chunk == corpus[2]
    assert hits[0].scores.dense == hits[0].score


def test_paper_operations(store, container, corpus) -> None:
    assert store.count() == 0
    assert store.search(container.embedder().embed_query("x"), 3, SearchFilter()) == []
    _fill(store, container, corpus)
    _fill(store, container, corpus)
    assert store.count() == 4
    assert store.paper_chunks("2601.00001") == corpus[:2]
    found = store.get_vectors([corpus[0].chunk_id, "missing"])
    assert list(found) == [corpus[0].chunk_id]
    assert store.chunk_ids()["hep-th/9901001"] == {corpus[3].chunk_id}
    assert store.delete_paper("2601.00001") == 2
    assert store.delete_paper("2601.00001") == 0
    assert store.count() == 2
    store.reset()
    assert (store.count(), store.stored_model()) == (0, None)


def test_refuses_another_model(store, container, corpus) -> None:
    _fill(store, container, corpus)
    assert store.stored_model() == ("fake", 64)
    other = HashingEmbedder(64)
    store._embedder = other
    with pytest.raises(StorageError, match="rebuild"):
        store.upsert(corpus[:1], other.embed_documents(["x"]))
    with pytest.raises(StorageError, match="'fake'"):
        store.search(other.embed_query("x"), 1, SearchFilter())


@pytest.mark.parametrize("filter", FILTERS)
def test_lexical_filter_agrees_with_reference(container, corpus, filter) -> None:
    index = Fts5Index(container.database())
    index.upsert(corpus)
    hits = index.search("sparse experiments graph string", 10, filter)
    assert {h.chunk.chunk_id for h in hits} == {
        c.chunk_id for c in corpus if filter.matches_chunk(c)
    }


@pytest.mark.parametrize(
    "query", ['"', "a AND (", "title:graph", "NEAR(graph, 2)", "graph*", "- ^ { }", "OR NOT"]
)
def test_lexical_query_is_never_syntax(container, corpus, query) -> None:
    index = Fts5Index(container.database())
    index.upsert(corpus)
    index.search(query, 5, SearchFilter())


def test_lexical_field_weights_order_title_abstract_body(container, make_paper) -> None:
    def chunk(number: int, title: str, text: str, section: str) -> Chunk:
        paper = make_paper(f"2601.0001{number}", title=title)
        return Chunk.build(paper, 0, text, section=section)

    index = Fts5Index(container.database())
    index.upsert(
        [
            chunk(1, "other words here", "quantum other words", "Method"),
            chunk(2, "other words here", "quantum other words", "Abstract"),
            chunk(3, "quantum other words", "other words here", "Method"),
        ]
    )
    hits = index.search("quantum", 3, SearchFilter())
    assert [h.chunk.arxiv_id[-1] for h in hits] == ["3", "2", "1"]
    assert hits[0].scores.lexical == hits[0].score > 0

import base64
import gzip
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest

from arxiv_scaled.core.errors import NotFoundError, StorageError
from arxiv_scaled.core.models import (
    Chunk,
    RetrievalOptions,
    RetrievalRequest,
    SearchFilter,
    SearchHit,
    StageScores,
)
from arxiv_scaled.index.classes import boost_hits
from arxiv_scaled.index.embedders import HashingEmbedder
from arxiv_scaled.index.filters import FilterError, merge_filters, parse_query
from arxiv_scaled.index.fusion import reciprocal_rank_fusion, select, weighted_fusion
from arxiv_scaled.index.rerank import CrossEncoderReranker
from arxiv_scaled.index.retriever import join_text

PLAIN = RetrievalOptions(class_aware=False, mmr=False)


def test_parse_query() -> None:
    words, found = parse_query('cat:cs.lg graph after:2026-01-01 author:"Ashish Vaswani" nets')
    assert words == "graph nets"
    assert found.categories == ("cs.LG",)
    assert found.authors == ("Ashish Vaswani",)
    assert found.published_after == datetime(2026, 1, 1, tzinfo=UTC)


def test_parse_query_group_id_section_before_label() -> None:
    _, found = parse_query("x group:cs id:arXiv:2401.01234v2 section:method before:2026-02-01")
    assert {"cs.LG", "cs.DS"} <= set(found.categories)
    assert all(code.startswith("cs.") for code in found.categories)
    assert found.arxiv_ids == ("2401.01234",)
    assert found.sections == ("method",)
    assert found.published_before is not None and found.published_before.hour == 23
    assert parse_query("x label:stat.ML")[1].labels == ("stat.ML",)


@pytest.mark.parametrize(
    "text", ["x cat:cs.NOPE", "x after:yesterday", "x group:zz", 'x author:""', "x id:abc"]
)
def test_parse_query_reports_bad_values(text) -> None:
    with pytest.raises(FilterError):
        parse_query(text)


def test_parse_query_leaves_other_colons() -> None:
    assert parse_query("BERT: a study of mycat:x") == ("BERT: a study of mycat:x", SearchFilter())


def test_merge_filters_keeps_tighter_dates() -> None:
    early, late = datetime(2026, 1, 1, tzinfo=UTC), datetime(2026, 2, 1, tzinfo=UTC)
    merged = merge_filters(
        SearchFilter(categories=("cs.LG",), published_after=early, published_before=early),
        SearchFilter(categories=("cs.CL",), published_after=late, published_before=late),
    )
    assert merged.categories == ("cs.LG", "cs.CL")
    assert (merged.published_after, merged.published_before) == (late, early)


def test_reciprocal_rank_fusion_by_hand() -> None:
    scores = reciprocal_rank_fusion([["a", "b"], ["b", "c"]], k=60)
    assert scores == pytest.approx({"a": 1 / 61, "b": 1 / 62 + 1 / 61, "c": 1 / 62})


def test_weighted_fusion_by_hand() -> None:
    # Dense min-max: a=1, b=0.5, c=0. Lexical: c=1, a=0.
    scores = weighted_fusion({"a": 0.9, "b": 0.7, "c": 0.5}, {"c": 10, "a": 2}, 0.6)
    assert scores == pytest.approx({"a": 0.6, "b": 0.3, "c": 0.4})


def test_select_mmr_and_group_cap() -> None:
    relevance = {"a": 1.0, "b": 0.9, "c": 0.5, "d": 0.0}
    groups = {"a": "p1", "b": "p2", "c": "p3", "d": "p4"}
    x, y = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    vectors = {"a": x, "b": x, "c": y, "d": y}
    # After a: b = 0.5*0.9 - 0.5*1 = -0.05, c = 0.5*0.5 - 0 = 0.25.
    assert select(relevance, groups, 3, 5, 0.5, vectors) == ["a", "c", "b"]
    assert select(relevance, groups, 3, 5) == ["a", "b", "c"]
    assert select(relevance, dict.fromkeys(relevance, "p"), 3, 2) == ["a", "b"]


def _hit(make_paper, number: int, score: float, category: str) -> SearchHit:
    paper = make_paper(f"2601.{number:05d}", categories=(category,), primary_category=category)
    return SearchHit(
        chunk=Chunk.build(paper, 0, "text"), score=score, scores=StageScores(fused=score)
    )


def test_class_boost_reorders_without_removal(make_paper) -> None:
    hits = [_hit(make_paper, 1, 1.0, "math.CO"), _hit(make_paper, 2, 0.95, "cs.LG")]
    boosted = boost_hits(hits, {"cs.LG": 1.0}, 0.1)
    assert [h.score for h in boosted] == pytest.approx([1.045, 1.0])
    assert boosted[0].scores.class_boost == pytest.approx(0.095)
    assert boosted[1].scores.class_boost == 0
    # A wrong prediction cannot pass a much better hit.
    far = boost_hits([hits[0], _hit(make_paper, 3, 0.5, "cs.LG")], {"cs.LG": 1.0}, 0.1)
    assert far[0].chunk.arxiv_id == "2601.00001"


def test_cross_encoder_orders_by_model_score(make_paper) -> None:
    hits = [_hit(make_paper, 1, 0.9, "cs.LG"), _hit(make_paper, 2, 0.1, "cs.LG")]
    ranked = CrossEncoderReranker(lambda query, passages: [-2.0, 3.0]).rerank("q", hits, 1)
    assert [h.chunk.arxiv_id for h in ranked] == ["2601.00002"]
    assert ranked[0].scores.rerank == 3.0
    assert ranked[0].score == pytest.approx(0.95257, abs=1e-4)


def test_join_text_writes_overlap_once() -> None:
    shared = "the shared sentence between chunks."
    assert join_text(f"Start. {shared}", f"{shared} End.") == f"Start. {shared} End."
    assert join_text("abc", "def") == "abc\ndef"


@pytest.fixture
def indexed(container, make_paper):
    texts = {
        "2601.00001": ["sparse attention for transformers", "attention results on long documents"],
        "2601.00002": ["graph neural networks on molecules"],
        "2601.00003": ["sparse attention for transformers", "attention results on long documents"],
    }
    for arxiv_id, parts in texts.items():
        paper = make_paper(arxiv_id, title=f"Paper {parts[0]}")
        chunks = [Chunk.build(paper, i, text) for i, text in enumerate(parts)]
        assert container.indexer().index(paper, chunks) == len(parts)
    return container


def test_hybrid_retrieval_keeps_stage_scores(indexed) -> None:
    hits = indexed.retriever().retrieve(
        RetrievalRequest(query="graph molecules", top_k=2, options=PLAIN)
    )
    top = hits[0]
    assert top.chunk.arxiv_id == "2601.00002"
    assert top.scores.dense is not None and top.scores.lexical is not None
    assert top.score == top.scores.fused == pytest.approx(2 / 61)


def test_retrieval_inline_filter_and_switches(indexed) -> None:
    retriever = indexed.retriever()
    only = retriever.retrieve(
        RetrievalRequest(query="attention id:2601.00002", options=RetrievalOptions(dense=False))
    )
    assert only == []
    hits = retriever.retrieve(
        RetrievalRequest(
            query="attention id:2601.00003", options=RetrievalOptions(class_aware=True)
        )
    )
    assert {h.chunk.arxiv_id for h in hits} == {"2601.00003"}
    assert hits[0].scores.class_boost is not None
    lexical = retriever.retrieve(
        RetrievalRequest(query="attention", options=RetrievalOptions(dense=False, mmr=False))
    )
    assert all(h.scores.dense is None for h in lexical)


def test_rerank_option_uses_the_reranker(indexed) -> None:
    indexed._instances["reranker"] = CrossEncoderReranker(
        lambda query, passages: [float("molecules" in p) for p in passages]
    )
    options = RetrievalOptions(rerank=True, class_aware=False, mmr=False)
    hits = indexed.retriever().retrieve(RetrievalRequest(query="sparse attention", options=options))
    assert hits[0].chunk.arxiv_id == "2601.00002"
    assert hits[0].scores.rerank == 1.0 and hits[0].scores.fused is not None


def test_weighted_fusion_and_neighbor_expansion(indexed) -> None:
    indexed.settings.retrieval.fusion = "weighted"
    indexed.settings.retrieval.expand_neighbors = 1
    hits = indexed.retriever().retrieve(
        RetrievalRequest(query="sparse transformers id:2601.00001", top_k=1, options=PLAIN)
    )
    assert hits[0].score == pytest.approx(1.0)
    assert "long documents" in hits[0].chunk.text and "sparse" in hits[0].chunk.text


def test_reindex_replaces_one_paper(indexed, make_paper) -> None:
    paper = make_paper("2601.00001", version=2)
    indexed.indexer().index(paper, [Chunk.build(paper, 0, "new text")])
    assert [c.text for c in indexed.vector_store().paper_chunks("2601.00001")] == ["new text"]
    assert indexed.lexical_index().count() == 4
    indexed.indexer().delete("2601.00001")
    assert indexed.vector_store().count() == 3


def test_similar_returns_one_hit_per_other_paper(indexed) -> None:
    hits = indexed.retriever().similar("2601.00001", top_k=5)
    assert [h.chunk.arxiv_id for h in hits] == ["2601.00003", "2601.00002"]
    with pytest.raises(NotFoundError):
        indexed.retriever().similar("2601.09999")


def test_duplicates(indexed) -> None:
    pairs = indexed.maintenance().duplicates()
    assert [(p.first, p.second) for p in pairs] == [("2601.00001", "2601.00003")]


def test_check_and_rebuild_repair_both_indexes(indexed) -> None:
    maintenance = indexed.maintenance()
    assert maintenance.check().consistent
    indexed.vector_store().delete_paper("2601.00001")
    indexed.lexical_index().delete_paper("2601.00002")
    report = maintenance.check()
    assert (len(report.missing_in_vector), len(report.missing_in_lexical)) == (2, 1)
    assert maintenance.rebuild() == 5
    assert maintenance.check().consistent
    assert maintenance.stats().model_dump() == {
        "papers": 3,
        "vector_chunks": 5,
        "lexical_chunks": 5,
        "vector_backend": "sqlite",
        "model": "fake",
        "dimension": 64,
    }


def test_rebuild_changes_the_model(indexed) -> None:
    indexed.lexical_index().delete_paper("2601.00002")
    maintenance = indexed.maintenance()
    new = HashingEmbedder(32)
    maintenance._embedder = new
    indexed.vector_store()._embedder = new
    assert maintenance.rebuild() == 5
    assert indexed.vector_store().stored_model() == ("hashing-32", 32)
    assert maintenance.check().consistent


def test_snapshot_round_trip(indexed, tmp_path: Path) -> None:
    path = tmp_path / "index.jsonl.gz"
    maintenance = indexed.maintenance()
    assert maintenance.export_snapshot(path) == 5
    before = indexed.vector_store().chunk_ids()
    indexed.vector_store().reset()
    assert maintenance.import_snapshot(path) == 5
    assert indexed.vector_store().chunk_ids() == before
    assert maintenance.check().consistent


def _damage(lines: list[dict], kind: str) -> list[dict]:
    if kind == "format":
        lines[0]["format"] = "other"
    elif kind == "model":
        lines[0]["model"] = "other"
    elif kind == "count":
        lines.pop()
    elif kind == "repeat":
        lines.append(lines[1])
    elif kind == "nan":
        lines[-1]["vector"] = base64.b64encode(np.full(64, np.nan, np.float32).tobytes()).decode()
    elif kind == "size":
        lines[-1]["vector"] = base64.b64encode(b"1234").decode()
    elif kind == "chunk":
        lines[-1]["chunk"]["extra"] = 1
    elif kind == "id":
        lines[-1]["chunk"]["chunk_id"] = "2601.00001v1:0000:x"
    return lines


@pytest.mark.parametrize(
    "kind", ["format", "model", "count", "repeat", "nan", "size", "chunk", "id"]
)
def test_snapshot_import_writes_nothing_for_a_bad_file(indexed, tmp_path: Path, kind) -> None:
    path = tmp_path / "index.jsonl.gz"
    indexed.maintenance().export_snapshot(path)
    with gzip.open(path, "rt", encoding="utf-8") as file:
        lines = [json.loads(line) for line in file]
    with gzip.open(path, "wt", encoding="utf-8") as file:
        file.writelines(json.dumps(line) + "\n" for line in _damage(lines, kind))
    indexed.vector_store().delete_paper("2601.00001")
    with pytest.raises(StorageError, match="snapshot"):
        indexed.maintenance().import_snapshot(path)
    assert indexed.vector_store().count() == 3


def test_snapshot_rejects_a_non_gzip_file(indexed, tmp_path: Path) -> None:
    path = tmp_path / "bad"
    path.write_bytes(b"not gzip")
    with pytest.raises(StorageError):
        indexed.maintenance().import_snapshot(path)

import json
from datetime import UTC, datetime

import numpy as np
import pytest

from arxiv_scaled.citations.store import CitationStore
from arxiv_scaled.core.container import Container
from arxiv_scaled.core.errors import ConfigError
from arxiv_scaled.core.models import (
    Chunk,
    DevCase,
    LLMResponse,
    PaperRecord,
    PaperStatus,
    RetrievalRequest,
    SearchFilter,
    Work,
)
from arxiv_scaled.core.settings import Settings, load_settings
from arxiv_scaled.llm.structured import parse_json
from arxiv_scaled.strategies.late import LateStrategy, SpladeStrategy
from arxiv_scaled.strategies.pipeline import Pipeline

PAPERS = {
    "2601.00001": (
        "cs.LG",
        [
            ("Abstract", "Sparse attention reduces memory use in long documents."),
            (
                "Results",
                "The sparse attention model reaches 91 percent accuracy. "
                "We thank the reviewers. Funding came from a grant.",
            ),
        ],
    ),
    "2601.00002": (
        "cs.CL",
        [("Abstract", "Graph retrieval improves question answering for small models.")],
    ),
    "2601.00003": ("cs.CV", [("Abstract", "Image segmentation with convolution filters.")]),
}


def add(container, make_paper, arxiv_id, category, parts, **changes):
    paper = make_paper(
        arxiv_id,
        title=f"Study {arxiv_id[-1]}",
        categories=(category,),
        primary_category=category,
        **changes,
    )
    chunks = [
        Chunk.build(paper, n, text, section=section) for n, (section, text) in enumerate(parts)
    ]
    container.indexer().index(paper, chunks)
    container.state().save(
        PaperRecord(
            paper=paper,
            status=PaperStatus.INDEXED,
            chunk_count=len(chunks),
            indexed_at=datetime(2026, 1, 12, tzinfo=UTC),
        )
    )


def fill(container, make_paper):
    for arxiv_id, (category, parts) in PAPERS.items():
        add(container, make_paper, arxiv_id, category, parts)


@pytest.fixture
def corpus(tmp_path, fake_embedder, make_paper):
    settings = Settings(data_dir=tmp_path / "data", strategies={"tree_branch": 2})
    container = Container(settings, overrides={"embedder": fake_embedder})
    fill(container, make_paper)
    yield container
    container.close()


def ask(container, stages, query="sparse attention accuracy", **changes):
    return Pipeline(container, stages).retrieve(RetrievalRequest(query=query, **changes))


@pytest.mark.parametrize("stage", ["hybrid", "graph", "tree", "sections", "contextual"])
def test_each_search_stage_returns_original_chunks_and_honors_filters(corpus, stage):
    hits = ask(corpus, (stage,))
    assert hits[0].chunk.arxiv_id == "2601.00001"
    assert hits[0].trace[-1][0] == stage
    originals = {text for _, parts in PAPERS.values() for _, text in parts}
    assert {h.chunk.text for h in hits} <= originals
    filtered = ask(corpus, (stage,), "sparse attention accuracy cat:cs.CL")
    assert {h.chunk.arxiv_id for h in filtered} <= {"2601.00002"}
    narrow = ask(corpus, (stage,), filter=SearchFilter(sections=("Results",)))
    assert {h.chunk.section for h in narrow} <= {"Results"}


def test_graph_and_context_follow_new_and_deleted_papers(corpus, make_paper):
    graph = Pipeline(corpus, ("graph",))
    request = RetrievalRequest(query="quantum annealing")
    assert not any(h.chunk.arxiv_id == "2601.00004" for h in graph.retrieve(request))
    add(corpus, make_paper, "2601.00004", "cs.LG", [("Abstract", "Quantum annealing schedules.")])
    assert graph.retrieve(request)[0].chunk.arxiv_id == "2601.00004"
    corpus.indexer().delete("2601.00004")
    corpus.state().delete("2601.00004")
    assert not any(h.chunk.arxiv_id == "2601.00004" for h in graph.retrieve(request))


def test_compression_keeps_offsets_into_the_original_text(corpus):
    corpus.settings.strategies.compress_neighbors = 0
    hits = ask(corpus, ("hybrid", "compress"))
    short = next(h for h in hits if h.chunk.section == "Results")
    original = PAPERS["2601.00001"][1][1][1]
    assert "91 percent" in short.chunk.text
    assert "Funding" not in short.chunk.text
    assert " ".join(original[a:b] for a, b in short.spans) == short.chunk.text


def test_late_stage_reorders_by_maxsim(corpus):
    class Encoder:
        def encode_query(self, text):
            return np.array([[1.0, 0.0]], dtype=np.float32)

        def encode_documents(self, texts):
            return [np.array([["Graph" in t, 0]], dtype=np.float32) for t in texts]

    hybrid = ask(corpus, ("hybrid",))
    reranked = LateStrategy(corpus, Encoder()).retrieve(RetrievalRequest(query="x"), hybrid)
    assert reranked[0].chunk.arxiv_id == "2601.00002"
    assert [name for name, _ in reranked[0].trace] == ["hybrid", "late"]


def test_splade_ranks_by_dot_product_and_encodes_each_paper_once(corpus):
    calls = []

    class Encoder:
        def encode_query(self, text):
            return {1: 2.0}

        def encode_documents(self, texts):
            calls.append(len(texts))
            return [{1: float("segmentation" in t)} for t in texts]

    stage = SpladeStrategy(corpus, Encoder())
    for _ in range(2):
        (hit,) = stage.retrieve(RetrievalRequest(query="x"))
    assert (hit.chunk.arxiv_id, hit.score) == ("2601.00003", 2.0)
    assert len(calls) == 3


def test_citation_stage_needs_citation_data(corpus):
    def stages(hits):
        return {h.chunk.arxiv_id for h in hits if "citation" in dict(h.trace)}

    assert not stages(ask(corpus, ("hybrid", "citation")))
    works = [
        Work(openalex_id="W1", arxiv_id="2601.00001", referenced_works=("W3",)),
        Work(openalex_id="W3", arxiv_id="2601.00003"),
    ]
    CitationStore(corpus.database()).save_works(works, datetime(2026, 1, 12, tzinfo=UTC))
    assert stages(ask(corpus, ("hybrid", "citation"))) == {"2601.00001", "2601.00003"}


def test_corrective_stops_when_a_round_adds_nothing(corpus):
    hits = ask(corpus, ("hybrid", "corrective"), "sparse attention zebra")
    assert dict(hits[0].trace)["corrective:grade"] == pytest.approx(2 / 3)
    corpus.settings.strategies.corrective_threshold = 0.5
    assert ask(corpus, ("hybrid", "corrective"), "sparse attention zebra")


def test_pipeline_is_the_retriever_when_the_settings_say_so(corpus):
    corpus.settings.retrieval.retriever = "pipeline"
    corpus.settings.strategies.pipeline = ("hybrid", "graph")
    retriever = corpus.retriever()
    assert retriever.retrieve(RetrievalRequest(query="graph retrieval"))
    assert retriever.similar("2601.00001", top_k=2)
    with pytest.raises(ConfigError, match="must start"):
        Pipeline(corpus, ("compress",))
    with pytest.raises(ConfigError, match="Unknown pipeline stage"):
        Pipeline(corpus, ("hybird",))
    with pytest.raises(ConfigError, match="language model"):
        ask(corpus, ("tools",))


class FakeLLM:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.requests = []

    def complete(self, request):
        self.requests.append(request)
        return LLMResponse(text=self.replies.pop(0), provider="fake", model="fake")

    def complete_structured(self, request, schema):
        return parse_json(self.complete(request).text, schema)


def test_tools_run_until_done_and_keep_paper_text_out_of_the_system_message(corpus):
    llm = FakeLLM(
        json.dumps({"tool": "find", "arxiv_id": "2601.00001", "query": "91 percent"}),
        json.dumps({"tool": "done"}),
    )
    corpus._instances["llm"] = llm
    (hit,) = ask(corpus, ("tools",))
    assert hit.chunk.section == "Results"
    assert "91 percent" not in llm.requests[1].messages[0].content
    assert "91 percent" in llm.requests[1].messages[1].content


def test_evidence_report_without_a_model_cites_and_finds_disagreement(corpus, make_paper):
    add(
        corpus,
        make_paper,
        "2601.00005",
        "cs.CL",
        [("Abstract", "Graph retrieval does not improve question answering for small models.")],
    )
    report = corpus.researcher().research("graph retrieval for question answering")
    markers = {c.marker for c in report.citations}
    assert markers and all(set(s.markers) <= markers for s in report.sections)
    assert report.conflicts and not report.written_by_model


def test_a_model_sentence_without_a_known_marker_is_removed(corpus):
    corpus.settings.strategies.research_questions = 1
    corpus._instances["llm"] = FakeLLM(
        json.dumps({"questions": ["graph retrieval"]}),
        "It helps small models. [1] It cures everything. It is free [99].",
    )
    report = corpus.researcher().research("graph retrieval")
    assert report.sections[0].text == "It helps small models [1]."
    assert report.written_by_model


def test_composer_refuses_test_data_and_saves_a_loadable_profile(corpus, tmp_path):
    corpus.settings.strategies.composer_stages = ("hybrid", "graph", "compress", "tools")
    corpus.settings.strategies.composer_budget = 5
    composer = corpus.composer()
    cases = tmp_path / "dev.jsonl"
    row = {"question": "sparse attention accuracy", "relevant": ["2601.00001"], "answer": "91"}
    cases.write_text(json.dumps(row | {"split": "test"}), encoding="utf-8")
    with pytest.raises(ConfigError, match="refuses the split"):
        composer.load_cases(cases)
    with pytest.raises(ConfigError):
        composer.compose([DevCase(**row, split="Test")])
    cases.write_text(json.dumps(row | {"split": "dev"}), encoding="utf-8")
    report = composer.compose(composer.load_cases(cases))
    assert len(report.tried) <= 5
    assert any(t.error for t in report.tried if "tools" in t.stages)
    assert any(len(t.stages) > 1 for t in report.tried)
    assert report.best.answer_retention == 1.0
    profile = tmp_path / "best.env"
    composer.save(report, profile)
    loaded = load_settings(_env_file=profile)
    assert loaded.retrieval.retriever == "pipeline"
    assert loaded.strategies.pipeline == report.best.stages

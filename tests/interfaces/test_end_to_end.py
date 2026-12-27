import csv
import io
import json

from arxiv_scaled.interfaces import service
from arxiv_scaled.research.digest import build_digest, to_html, write_digest
from arxiv_scaled.research.exports import export, select_papers


def test_papers_go_from_ingest_to_cited_answer_digest_and_export(library, tmp_path):
    hits = service.search(library, "sparse attention memory")
    assert hits[0].chunk.arxiv_id == "2601.00001"
    assert "dense" in service.explain(hits[0])

    request = service.ask_request(library, "What reduces memory use? cat:cs.LG")
    assert request.question == "What reduces memory use?"
    assert request.filter.categories == ("cs.LG",)
    answer = library.agent().ask(request)
    assert answer.status == "answered"
    assert {c.arxiv_id for c in answer.citations} == {"2601.00001"}

    digest = build_digest(library, "sparse attention", days=30)
    assert digest.entries[0].paper.arxiv_id == "2601.00001"
    page = to_html(digest)
    assert "<script>" not in page and "&lt;script&gt;" in page
    markdown, _ = write_digest(library, digest, tmp_path / "out")
    assert "[x](http://evil.test)" not in markdown.read_text(encoding="utf-8")

    items = json.loads(export(select_papers(library), "csl"))
    assert {i["id"] for i in items} == {"2601.00001", "2601.00002", "2601.00003"}
    assert select_papers(library, query="black hole entropy")[0].arxiv_id == "2601.00003"
    assert list(csv.reader(io.StringIO(export(select_papers(library), "ris"))))


def test_a_variant_shares_storage_and_changes_only_the_pipeline(library):
    variant = library.variant(("hybrid", "compress"))
    assert variant is library.variant(("hybrid", "compress"))
    assert variant.vector_store() is library.vector_store()
    assert variant.database() is library.database()
    hits = variant.retriever().retrieve(service.RetrievalRequest(query="sparse attention", top_k=2))
    assert hits[0].trace[-1][0] == "compress"
    assert library.variant() is library
    assert library.settings.retrieval.retriever == "hybrid"


def test_automatic_boost_needs_a_named_small_model(library):
    assert library.agent_backend("auto") == "langgraph"
    library.settings.boost = library.settings.boost.model_copy(update={"model": "tiny"})
    assert library.agent_backend("auto") == "boost"
    assert library.agent_backend("off") == "langgraph"

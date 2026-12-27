import json
import zipfile

from arxiv_scaled.core.models import Chunk, SearchHit
from arxiv_scaled.evaluation import scifact
from arxiv_scaled.evaluation.runner import search_run, summarize


def test_a_stopped_search_run_continues(tmp_path, make_paper):
    hit = SearchHit(chunk=Chunk.build(make_paper(), 0, "text"), score=1.0)
    asked = []

    def search(request):
        asked.append(request.query)
        return [hit]

    path = tmp_path / "run.jsonl"
    search_run(path, search, {"q1": "one"}, 5, progress=lambda _: None)
    asked.clear()
    run = search_run(path, search, {"q1": "one", "q2": "two"}, 5, progress=lambda _: None)
    # One warm-up call and one measured call, both for the new query only.
    assert asked == ["two", "two"]
    assert list(run) == ["q1", "q2"]
    summary = summarize(run, {"q1": {hit.chunk.arxiv_id: 1}, "q2": {"other": 1}})
    assert summary["recall@10"]["mean"] == 0.5


def test_scifact_reader_reads_members_by_name(tmp_path):
    with zipfile.ZipFile(tmp_path / "scifact.zip", "w") as archive:
        archive.writestr(
            "scifact/corpus.jsonl", json.dumps({"_id": "d1", "title": "T", "text": "a\u2028b"})
        )
        archive.writestr("scifact/queries.jsonl", json.dumps({"_id": "7", "text": "claim"}))
        for split in ("test", "train"):
            archive.writestr(f"scifact/qrels/{split}.tsv", "query-id\tcorpus-id\tscore\n7\td1\t1\n")
    data = scifact.load(tmp_path)
    assert data.documents == {"d1": ("T", "a\u2028b")}
    assert data.test == {"7": {"d1": 1}}

import json
import os

import pytest

from arxiv_scaled.core.errors import SourceError
from arxiv_scaled.core.models import SourceQuery
from arxiv_scaled.ingest.local import LocalSource


def test_local_source_reads_sidecar_and_filters(tmp_path) -> None:
    (tmp_path / "2601.00002.md").write_text("# Title\ntext", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("graph retrieval notes", encoding="utf-8")
    (tmp_path / "notes.json").write_text(
        json.dumps({"title": "Graphs", "categories": ["cs.IR"]}), encoding="utf-8"
    )
    (tmp_path / "broken.txt").write_text("x", encoding="utf-8")
    (tmp_path / "broken.json").write_text("{", encoding="utf-8")
    (tmp_path / "image.png").write_bytes(b"x")
    source = LocalSource(tmp_path, 1000)

    papers = list(source.search(SourceQuery()))
    assert [p.title for p in papers] == ["2601.00002", "Graphs"]
    assert papers[0].arxiv_id == "2601.00002"
    assert papers[1].arxiv_id.startswith("local/")
    assert [p.title for p in source.search(SourceQuery(categories=("cs.IR",)))] == ["Graphs"]
    assert [p.title for p in source.search(SourceQuery(text="GRAPH retrieval"))] == ["Graphs"]
    assert source.download_pdf(papers[1]) == b"graph retrieval notes"


def test_local_file_change_gives_a_new_version(tmp_path) -> None:
    path = tmp_path / "a.txt"
    path.write_text("one", encoding="utf-8")
    os.utime(path, (1000, 1000))
    source = LocalSource(tmp_path, 1000)
    first = next(source.search(SourceQuery()))
    os.utime(path, (2000, 2000))
    second = next(source.search(SourceQuery()))
    assert (first.arxiv_id, second.version) == (second.arxiv_id, 2000)
    assert first.version == 1000


def test_local_download_stays_in_the_folder(tmp_path, make_paper) -> None:
    folder = tmp_path / "in"
    folder.mkdir()
    (tmp_path / "secret.txt").write_text("secret", encoding="utf-8")
    paper = make_paper(pdf_url=(tmp_path / "secret.txt").as_uri())
    with pytest.raises(SourceError):
        LocalSource(folder, 1000).download_pdf(paper)

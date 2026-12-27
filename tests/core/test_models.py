from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from arxiv_scaled.core.models import (
    Answer,
    AnswerStatus,
    Chunk,
    Citation,
    SearchFilter,
    parse_arxiv_id,
)


@pytest.mark.parametrize(
    ("reference", "expected"),
    [
        ("2401.01234", ("2401.01234", None)),
        ("arXiv:2401.01234v3", ("2401.01234", 3)),
        ("https://arxiv.org/abs/2401.01234v2", ("2401.01234", 2)),
        ("https://export.arxiv.org/pdf/0704.0001v1.pdf", ("0704.0001", 1)),
        ("hep-th/9901001", ("hep-th/9901001", None)),
        ("math.GT/0309136v2", ("math.GT/0309136", 2)),
    ],
)
def test_parse_arxiv_id(reference, expected):
    assert parse_arxiv_id(reference) == expected


@pytest.mark.parametrize(
    "reference", ["", "2401.1", "2401.01234v0", "https://evil.test/abs/2401.01234", "../x/1234567 "]
)
def test_parse_arxiv_id_rejects(reference):
    with pytest.raises(ValueError, match="not an arXiv ID"):
        parse_arxiv_id(reference)


def test_chunk_id_is_stable_and_changes_with_text(make_paper):
    paper = make_paper(version=2)
    first = Chunk.build(paper, 3, "alpha")
    assert first.chunk_id == Chunk.build(paper, 3, "alpha").chunk_id
    assert first.chunk_id.startswith("2601.00001v2:0003:")
    assert first.chunk_id != Chunk.build(paper, 3, "beta").chunk_id


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({}, True),
        ({"categories": ("cs.CV", "cs.CL")}, True),
        ({"categories": ("cs.CV",)}, False),
        ({"labels": ("cs.IR",)}, True),
        ({"labels": ("cs.CV",)}, False),
        ({"authors": ("example",)}, True),
        ({"authors": ("nobody",)}, False),
        ({"arxiv_ids": ("2601.00002",)}, False),
        ({"published_after": datetime(2026, 1, 10, tzinfo=UTC)}, True),
        ({"published_after": datetime(2026, 1, 11, tzinfo=UTC)}, False),
        ({"published_before": datetime(2026, 1, 9, tzinfo=UTC)}, False),
        ({"categories": ("cs.LG",), "authors": ("nobody",)}, False),
    ],
)
def test_filter_semantics(make_paper, changes, expected):
    chunk = Chunk.build(make_paper(), 0, "text", labels=("cs.IR",))
    assert SearchFilter(**changes).matches_chunk(chunk) is expected


def test_answer_without_citations_is_rejected():
    with pytest.raises(ValidationError, match="citation"):
        Answer(status=AnswerStatus.ANSWERED, text="Trust me.")
    with pytest.raises(ValidationError, match="reason"):
        Answer(status=AnswerStatus.ABSTAINED, text="")


def test_answer_rejects_duplicate_markers():
    citation = Citation(
        marker=1, arxiv_id="2601.00001", version=1, chunk_id="c", title="t", url="u", quote="q"
    )
    with pytest.raises(ValidationError, match="unique"):
        Answer(status=AnswerStatus.ANSWERED, text="x [1]", citations=(citation, citation))

import pytest

from arxiv_scaled.core.errors import ParseError
from arxiv_scaled.ingest.pdf import PdfiumParser, join_lines, split_sections

FILLER = "The model reads long documents with a sparse pattern of attention."


def pages() -> list[list[str]]:
    header = "Running Header of the Paper"
    return [
        [header, "A Study of Sparse Models", "Abstract", FILLER, "We show an exam-", "1"],
        [header, "ple of repair.", "1 Introduction", FILLER, FILLER, "2"],
        [header, FILLER, "2 Method", FILLER, FILLER, "3"],
        [header, "References", "A. Author, B. Writer. A title. 2020.", FILLER, "4"],
        [header, "A Proofs", FILLER, FILLER, "5"],
    ]


def test_pdf_sections_pages_and_cleanup(make_pdf, make_paper) -> None:
    document = PdfiumParser(80).parse(make_paper(), make_pdf(pages()))
    titles = [s.title for s in document.sections]
    assert titles == ["", "Abstract", "1 Introduction", "2 Method", "References", "A Proofs"]
    text = " ".join(s.text for s in document.sections)
    assert "Running Header" not in text
    assert "example" in text
    abstract = document.sections[1]
    # The abstract continues on page 2.
    assert abstract.page_start == 1
    assert abstract.text[abstract.page_breaks[0] :].startswith("ple of repair")
    assert (document.page_count, document.truncated) == (5, False)


def test_page_limit_marks_truncation(make_pdf, make_paper) -> None:
    body = [[f"Page {n} says: {FILLER}", FILLER, FILLER] for n in "abc"]
    document = PdfiumParser(2).parse(make_paper(), make_pdf(body))
    assert (document.page_count, document.truncated) == (3, True)
    assert "Page c" not in document.sections[0].text


@pytest.mark.parametrize("data", [b"%PDF-1.4 garbage", b"<html></html>"])
def test_bad_file_raises(data, make_paper) -> None:
    with pytest.raises(ParseError):
        PdfiumParser(5).parse(make_paper(), data)


def test_scan_without_text_raises(make_pdf, make_paper) -> None:
    with pytest.raises(ParseError, match="almost no text"):
        PdfiumParser(5).parse(make_paper(), make_pdf([[]]))


def test_hyphen_repair_keeps_compounds() -> None:
    assert join_lines(["a state-of-", "the-art, pre-", "Trained exam-", "ple"]) == (
        "a state-of-the-art, pre-\nTrained example"
    )


def test_numbered_prose_is_not_a_heading() -> None:
    lines = [["Intro text", "3 We then run the model on each of the inputs.", "A A) DB"]]
    assert [s.title for s in split_sections(lines)] == [""]


def test_local_markdown_sections(make_paper) -> None:
    paper = make_paper(pdf_url="file:///tmp/a.md")
    document = PdfiumParser(5).parse(paper, b"# One\nalpha\n## References\nbeta\n")
    assert [(s.title, s.text) for s in document.sections] == [
        ("One", "alpha"),
        ("References", "beta"),
    ]

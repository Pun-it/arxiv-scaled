import pytest

from arxiv_scaled.core.models import ParsedDocument, Section
from arxiv_scaled.ingest.chunking import (
    SectionChunker,
    SemanticChunker,
    WindowChunker,
    count_tokens,
)

LONG = " ".join(f"Sentence number {n} talks about attention." for n in range(30))
SECOND = "Second section text."


def document() -> ParsedDocument:
    return ParsedDocument(
        arxiv_id="2601.00001",
        version=1,
        page_count=3,
        sections=(
            Section(title="Intro", text=LONG, page_start=1, page_breaks=(len(LONG) // 2,)),
            Section(title="References", text="Ref one. Ref two.", page_start=3),
            Section(title="Appendix", text=SECOND, page_start=3),
        ),
    )


def full_text() -> str:
    return "\n\n".join(s.text for s in document().sections)


@pytest.mark.parametrize(
    "chunker",
    [SectionChunker(300, 60), WindowChunker(300, 60), SectionChunker(60, 10, count_tokens)],
)
def test_offsets_size_and_references(chunker, make_paper) -> None:
    chunks = chunker.chunk(make_paper(), document(), ("cs.LG",))
    assert len(chunks) > 2
    for chunk in chunks:
        assert full_text()[chunk.char_start : chunk.char_end] == chunk.text
        assert chunker.length(chunk.text) <= chunker.size
        assert "Ref one" not in chunk.text
        assert chunk.metadata.labels == ("cs.LG",)
    assert chunks[0].page_start == 1
    assert chunks[-2].page_start == 2
    assert (chunks[-1].section, chunks[-1].page_start) == ("Appendix", 3)
    assert chunks[1].char_start < chunks[0].char_end
    assert [c.chunk_id for c in chunks] == [
        c.chunk_id for c in chunker.chunk(make_paper(), document())
    ]


def test_word_longer_than_the_limit_is_cut(make_paper) -> None:
    text = ParsedDocument(
        arxiv_id="2601.00001",
        version=1,
        page_count=0,
        sections=(Section(title="", text="x" * 500),),
    )
    chunks = SectionChunker(200, 0).chunk(make_paper(), text)
    assert [len(c.text) for c in chunks] == [200, 200, 100]


def test_semantic_chunker_splits_at_the_topic_change(make_paper, fake_embedder) -> None:
    text = "Cats purr softly. " * 4 + "Quantum fields fluctuate wildly. " * 4
    parsed = ParsedDocument(
        arxiv_id="2601.00001",
        version=1,
        page_count=0,
        sections=(Section(title="", text=text.strip()),),
    )
    chunks = SemanticChunker(fake_embedder, 1000, 80).chunk(make_paper(), parsed)
    assert [c.text.split()[0] for c in chunks] == ["Cats", "Quantum"]

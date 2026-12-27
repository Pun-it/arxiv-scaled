import pytest

from arxiv_scaled.citations.graph import Node
from arxiv_scaled.citations.intext import (
    map_document,
    markers,
    parse_entry,
    purpose,
    resolve,
    sentences,
    split_entries,
)
from arxiv_scaled.core.models import ParsedDocument, Section

NUMBERED = """[1] A. Vaswani, N. Shazeer. Attention is all you need. In NeurIPS, 2017.
[2] J. Devlin. BERT: pre-training of deep bidirectional transformers. arXiv:1810.04805,
2018.
[3] K. He. Deep residual learning. doi:10.1109/CVPR.2016.90."""

AUTHOR_YEAR = """Jacob Devlin, Ming-Wei Chang, and Kristina
Toutanova. 2019. BERT: Pre-training of transformers.
In Proceedings of NAACL, pages 4171-4186.
Ashish Vaswani, Noam Shazeer, and Niki Parmar. 2017.
Attention is all you need. In NeurIPS."""


def test_numbered_entries():
    entries = [parse_entry(*e) for e in split_entries(NUMBERED)]
    assert [e.number for e in entries] == [1, 2, 3]
    assert (entries[1].arxiv_id, entries[1].year) == ("1810.04805", 2018)
    assert entries[2].doi == "10.1109/cvpr.2016.90"


def test_author_year_entries():
    entries = [parse_entry(*e) for e in split_entries(AUTHOR_YEAR)]
    assert [e.year for e in entries] == [2019, 2017]
    assert entries[0].text.startswith("Jacob Devlin")


def test_initials_long_names_and_split_accents_start_an_entry():
    text = """Wilson L Taylor. 1953. Cloze procedure.
J. Deng, W. Dong, and L. Fei-Fei. 2009. ImageNet.
Erik F Tjong Kim Sang and Fien De Meulder. 2003. CoNLL.
Andreas Ruckl \u00a8 e, Gregor Geigle. 2020. Adapterdrop."""
    assert [e[1].split()[0] for e in split_entries(text)] == ["Wilson", "J.", "Erik", "Andreas"]


def test_resolution_order_and_careful_titles():
    nodes = [
        Node("1706.03762", arxiv_id="1706.03762", title="Attention Is All You Need"),
        Node("W7", title="Deep residual learning", doi="10.1109/cvpr.2016.90"),
        Node("W8", title="Attention"),
    ]
    entries = resolve([parse_entry(*e) for e in split_entries(NUMBERED)], nodes)
    assert [(e.target, e.method) for e in entries] == [
        ("1706.03762", "title"),
        ("1810.04805", "arxiv"),
        ("W7", "doi"),
    ]
    twins = [Node(k, title="Attention is all you need") for k in ("W1", "W2")]
    assert resolve([entries[0]], twins)[0].target is None


def test_markers_link_to_entries():
    entries = [parse_entry(*e) for e in split_entries(NUMBERED)]
    found = markers("As in [1-3] and [2, 9], on [0, 1].", entries)
    assert [(m, e.number if e else None) for m, e in found] == [
        ("[1]", 1),
        ("[2]", 2),
        ("[3]", 3),
        ("[2]", 2),
        ("[9]", None),
    ]
    entries = [parse_entry(*e) for e in split_entries(AUTHOR_YEAR)]
    text = "Devlin et al. (2019) extend it (Vaswani et al., 2017; Smith, 2001)."
    found = markers(text, entries)
    assert [(e.year if e else None) for _, e in found] == [2017, None, 2019]


def test_sentences_do_not_break_after_et_al():
    assert sentences("Vaswani et al. (2017) did it. Then we did.") == [
        "Vaswani et al. (2017) did it.",
        "Then we did.",
    ]


@pytest.mark.parametrize(
    ("sentence", "section", "label"),
    [
        ("However, [1] fails to scale.", "", "contrast"),
        ("We outperform [1].", "", "comparison"),
        ("This is consistent with [1].", "", "support"),
        ("We use the tokenizer of [1].", "", "method"),
        ("Many models exist [1].", "", "background"),
        ("See [1].", "1 Introduction", "background"),
        ("See [1].", "5 Results", "unknown"),
    ],
)
def test_purpose_rules(sentence, section, label):
    assert purpose(sentence, section)[0] == label


def test_document_map_keeps_the_sentence_and_lists_unlinked_markers():
    document = ParsedDocument(
        arxiv_id="2601.00001",
        version=1,
        sections=(
            Section(title="1 Introduction", text="Transformers are used widely [1]. See [7]."),
            Section(title="References", text=NUMBERED),
        ),
        page_count=1,
    )
    result = map_document(document, [])
    (context,) = result.contexts
    assert (context.marker, context.sentence) == ("[1]", "Transformers are used widely [1].")
    assert result.unlinked == ("[7]",)

"""Paper summary and comparison. Each cell is one run of the question graph."""

import re
from collections.abc import Callable

from arxiv_scaled.agent.prompts import PROMPT_VERSION
from arxiv_scaled.core.errors import NotFoundError
from arxiv_scaled.core.models import (
    Answer,
    AnswerStatus,
    AskRequest,
    Citation,
    PaperTable,
    SearchFilter,
    TableCell,
    parse_arxiv_id,
)
from arxiv_scaled.core.ports import VectorStore

MAX_PAPERS = 6
NOT_FOUND = "Not found in the indexed text."
# The words after the question help the search and the extractive answerer.
SUMMARY_ASPECTS = {
    "problem": "What problem or challenge do the authors study and address?",
    "method": "What method, approach, or model do the authors propose?",
    "data": "Which data, dataset, corpus, or benchmark does the evaluation use?",
    "results": "What results show an improvement, accuracy, or gain?",
    "limits": "What limitation, failure, or future work do the authors report?",
}


def build_table(
    references: tuple[str, ...],
    aspects: dict[str, str],
    vectors: VectorStore,
    ask: Callable[[AskRequest], Answer],
) -> PaperTable:
    ids = tuple(dict.fromkeys(parse_arxiv_id(reference)[0] for reference in references))
    if not 1 <= len(ids) <= MAX_PAPERS:
        raise NotFoundError(
            f"A table needs 1 to {MAX_PAPERS} papers, and {len(ids)} were given.",
            "Give fewer or more arXiv IDs.",
        )
    titles = []
    for arxiv_id in ids:
        chunks = vectors.paper_chunks(arxiv_id)
        if not chunks:
            raise NotFoundError(f"Paper {arxiv_id} is not in the index.", "Ingest it first.")
        titles.append(chunks[0].metadata.title)

    citations: dict[tuple[str, str], Citation] = {}
    rows = []
    for question in aspects.values():
        row = []
        for arxiv_id in ids:
            answer = ask(AskRequest(question=question, filter=SearchFilter(arxiv_ids=(arxiv_id,))))
            row.append(_cell(answer, citations))
        rows.append(tuple(row))
    return PaperTable(
        arxiv_ids=ids,
        titles=tuple(titles),
        aspects=tuple(aspects),
        rows=tuple(rows),
        citations=tuple(citations.values()),
        prompt_version=PROMPT_VERSION,
    )


# Renumbers the markers of one answer so that they are unique in the table.
def _cell(answer: Answer, citations: dict[tuple[str, str], Citation]) -> TableCell:
    if answer.status is AnswerStatus.ABSTAINED:
        return TableCell(text=NOT_FOUND)
    numbers = {}
    for item in answer.citations:
        known = citations.setdefault(
            (item.chunk_id, item.quote), item.model_copy(update={"marker": len(citations) + 1})
        )
        numbers[item.marker] = known.marker
    text = re.sub(r"\[(\d+)\]", lambda m: f"[{numbers[int(m[1])]}]", answer.text)
    return TableCell(text=text, markers=tuple(sorted(set(numbers.values()))))

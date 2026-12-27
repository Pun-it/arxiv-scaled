"""Evidence isolation and shaping. A line is one sentence of one numbered passage."""

import html
import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from arxiv_scaled.agent.safety import escape
from arxiv_scaled.agent.text import sentences, terms
from arxiv_scaled.boost.ask import DATA_RULE, fill
from arxiv_scaled.boost.client import SmallModel
from arxiv_scaled.core.models import SearchHit

EXTRACT_SYSTEM = (
    "You read one passage. Copy the shortest part of the passage that answers the question. "
    f"Copy the words exactly. If the passage does not answer, write NONE. {DATA_RULE}"
)


@dataclass(frozen=True)
class Line:
    number: int
    text: str


# Takes the question and lines. Returns one relevance score for each line.
Scorer = Callable[[str, Sequence[Line]], list[float]]


def split(numbered: Sequence[tuple[int, SearchHit]]) -> list[Line]:
    return [Line(number, s) for number, hit in numbered for s in sentences(hit.chunk.text)]


def find_span(span: str, passage: str) -> str | None:
    words = span.strip().strip("\"'`").rstrip(".,;: ").split()
    if not words or " ".join(words).casefold() == "none" or not terms(" ".join(words)):
        return None
    pattern = r"(?<!\w)" + r"\s+".join(re.escape(word) for word in words) + r"(?!\w)"
    match = re.search(pattern, passage, re.IGNORECASE)
    return " ".join(match[0].split()) if match else None


# Returns the text of the model and the verified copy, or None when the copy is not there.
def extract(
    model: SmallModel, question: str, hit: SearchHit, constrained: bool
) -> tuple[str, str | None]:
    passage = escape(f"{hit.chunk.metadata.title}. {hit.chunk.text}")
    reply = fill(
        model,
        EXTRACT_SYSTEM,
        f"<passage>{passage}</passage>\nQuestion: {escape(question)}\nCopy:",
        "span",
        constrained=constrained,
    )
    found = find_span(reply, passage)
    return reply, html.unescape(found) if found else None


def overlap_scores(question: str, lines: Sequence[Line]) -> list[float]:
    wanted = set(terms(question))
    words = [set(terms(line.text)) for line in lines]
    # A word that few lines hold says more about which line answers.
    weight = {t: math.log(1 + len(lines) / (1 + sum(t in w for w in words))) for t in wanted}
    total = sum(weight.values()) or 1.0
    return [sum(weight[t] for t in wanted & w) / total for w in words]


def shape(
    question: str,
    lines: Sequence[Line],
    budget: int,
    *,
    position: str = "first",
    scorer: Scorer = overlap_scores,
    spans: Sequence[Line] = (),
) -> list[Line]:
    """Keeps the best lines within the budget. A line with a verified span always stays first."""
    scores = scorer(question, lines) if lines else []
    protected = {
        line for line in lines for s in spans if s.number == line.number and s.text in line.text
    }
    ranked = sorted(
        zip(lines, scores, strict=True), key=lambda item: (item[0] not in protected, -item[1])
    )
    kept: list[Line] = []
    used = 0
    for line, _ in ranked:
        if kept and used + len(line.text) > budget and line not in protected:
            continue
        kept.append(line)
        used += len(line.text)
    return kept if position == "first" else kept[::-1]


def render(lines: Sequence[Line]) -> str:
    return "\n".join(f"[{line.number}] {escape(line.text)}" for line in lines)


def retains(lines: Sequence[Line], answers: Sequence[str]) -> bool:
    text = " ".join(" ".join(line.text.split()) for line in lines)
    return any(find_span(answer, text) for answer in answers)

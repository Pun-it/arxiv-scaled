"""Citation check.

A claim is one sentence. It is supported when it has a marker for a retrieved passage, at least
half of its content words occur in the cited passages, and each of its numbers occurs there.
The support score is the share of supported claims.

This is a word test. It cannot detect a negation, a swapped subject, a wrong relation between
words that the passage has, or a wrong passage that uses the same words. It can reject a correct
paraphrase that uses other words.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass

from arxiv_scaled.agent.text import numbers, sentences, terms
from arxiv_scaled.core.models import Citation, SearchHit

MIN_WORD_OVERLAP = 0.5
_GROUP = re.compile(r"\[\s*(\d+(?:\s*,\s*\d+)*)\s*\]")
_MARKER = re.compile(r"\[(\d+)\]")
_TRAILING = re.compile(r"([.!?])\s*((?:\[\d+\])+)")


@dataclass(frozen=True)
class Checked:
    text: str
    citations: tuple[Citation, ...]
    support_score: float | None
    unsupported: tuple[str, ...]


def _supported(claim: str, evidence: str) -> bool:
    words = set(terms(claim))
    if not words:
        return False
    overlap = len(words & set(terms(evidence))) / len(words)
    return overlap >= MIN_WORD_OVERLAP and numbers(claim) <= numbers(evidence)


def quote_for(claim: str, passage: str) -> str:
    wanted = set(terms(claim))
    return max(sentences(passage), key=lambda s: len(wanted & set(terms(s))), default=passage)


def citation(marker: int, hit: SearchHit, quote: str) -> Citation:
    chunk = hit.chunk
    return Citation(
        marker=marker,
        arxiv_id=chunk.arxiv_id,
        version=chunk.version,
        chunk_id=chunk.chunk_id,
        title=chunk.metadata.title,
        url=chunk.metadata.url,
        quote=quote,
        impact=hit.impact,
    )


def check(text: str, hits: Sequence[SearchHit], verify: bool = True) -> Checked:
    text = _GROUP.sub(lambda m: "".join(f"[{n.strip()}]" for n in m[1].split(",")), text)
    claims: dict[int, list[str]] = {}
    unsupported: list[str] = []
    total = 0
    lines = []
    for line in text.splitlines():
        kept = []
        for sentence in sentences(_TRAILING.sub(r" \2\1", line)):
            # A lead-in such as "The paper reports:" makes no claim.
            if sentence.endswith(":") and not _MARKER.search(sentence):
                kept.append(sentence)
                continue
            markers = [int(m) for m in _MARKER.findall(sentence) if 0 < int(m) <= len(hits)]
            for found in set(_MARKER.findall(sentence)):
                if int(found) not in markers:
                    sentence = sentence.replace(f"[{found}]", "")
            claim = _MARKER.sub("", sentence).strip()
            if not terms(claim):
                continue
            total += 1
            evidence = " ".join(
                f"{hits[m - 1].chunk.metadata.title} {hits[m - 1].chunk.text}" for m in markers
            )
            if verify and not (markers and _supported(claim, evidence)):
                unsupported.append(claim)
                continue
            for marker in markers:
                claims.setdefault(marker, []).append(claim)
            kept.append(sentence)
        if kept:
            lines.append(" ".join(kept))
    citations = tuple(
        citation(m, hits[m - 1], quote_for(" ".join(claims[m]), hits[m - 1].chunk.text))
        for m in sorted(claims)
    )
    score = (total - len(unsupported)) / total if verify and total else None
    return Checked("\n".join(lines), citations, score, tuple(unsupported))

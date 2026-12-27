import re
import unicodedata
from collections.abc import Sequence
from typing import get_args

from arxiv_scaled.citations.graph import Node
from arxiv_scaled.core.models import (
    CitationContext,
    CitationPurpose,
    ParsedDocument,
    ReferenceEntry,
    ReferenceMap,
)

_REFERENCES = "References"
_NUMBERED = re.compile(r"^\s*(?:\[(\d{1,3})\]|(\d{1,3})\.\s)", re.M)
_YEAR = re.compile(r"(?<!\d[.:/])\b(19[5-9]\d|20[0-4]\d)([a-z])?\b(?![.]\d)")
_ARXIV = re.compile(
    r"(?:arxiv\s*(?:preprint\s*)?:?\s*(?:arxiv:)?|arxiv\.org/(?:abs|pdf)/|abs/)\s*"
    r"(\d{4}\.\s?\d{4,5}|[a-z-]+(?:\.[A-Z]{2})?/\d{7})",
    re.IGNORECASE,
)
_DOI = re.compile(r"\b10\.\d{4,9}/[^\s,;\]]+", re.IGNORECASE)
# An entry starts with names, then a comma, "and", or a full stop before the year.
_PARTICLE = r"(?:van|von|der|den|de|del|da|di|le|la)"
_WORD = r"(?:[A-Z][\w'\u2019-]*\.?|[A-Z]\.(?:-?[A-Z]\.)*)"
_AUTHOR_START = re.compile(
    rf"^(?!In\s){_WORD}(?:\s+(?:{_PARTICLE}\s+)*{_WORD}){{0,4}}"
    r"(?:\*?,\s|\*?,$|\s+and\s|(?<=\w\w\.)\s+(?:19|20)\d\d)"
)
_NUMBERS = re.compile(r"\[(\d{1,3}(?:\s*[-\u2013,;]\s*\d{1,3})*)\]")
_NAME = r"[A-Z][\w'\u2019-]+"
_AUTHORS = rf"{_NAME}(?:\s+et\s+al\.?|\s+(?:and|&)\s+{_NAME})?"
_PARENTHESIS = re.compile(r"\(([^()]*(?:19|20)\d\d[a-z]?[^()]*)\)")
_INSIDE = re.compile(rf"({_AUTHORS}),?\s+((?:19|20)\d\d[a-z]?)")
_TEXTUAL = re.compile(rf"({_AUTHORS})\s+[(\[]((?:19|20)\d\d[a-z]?)[)\]]")
_ABBREVIATION = re.compile(r"\b(?:al|e\.g|i\.e|etc|Fig|Eq|Sec|vs|cf|Tab|resp|approx)\.$")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z\[(])")

# Checked in this order. The first cue that matches gives the label.
_CUES: tuple[tuple[CitationPurpose, str], ...] = (
    (
        "contrast",
        r"\b(however|unlike|in contrast|fails? to|suffers? from|limitations? of|"
        r"contrary to|cannot|does not|do not)\b",
    ),
    (
        "comparison",
        r"\b(compared? (?:to|with|against)|baselines?|outperform\w*|than|versus|"
        r"state[- ]of[- ]the[- ]art)\b",
    ),
    (
        "support",
        r"\b(consistent with|in line with|agrees? with|as (?:shown|observed|noted|reported) "
        r"(?:by|in)|confirm\w*|corroborat\w*|similar (?:to|findings))\b",
    ),
    (
        "method",
        r"\b(we (?:use|used|adopt\w*|follow\w*|apply|employ\w*|build|built|extend\w*|"
        r"implement\w*|train\w*)|is based on|are based on|using the|implementation|"
        r"proposed by|dataset from|following)\b",
    ),
    (
        "background",
        r"\b(has been|have been|recent(?:ly)?|widely|many|several|previous|prior|"
        r"introduced|proposed|such as|e\.g\.)",
    ),
)
_SECTION_PURPOSE: tuple[tuple[str, CitationPurpose], ...] = (
    ("related work", "background"),
    ("introduction", "background"),
    ("background", "background"),
    ("method", "method"),
    ("approach", "method"),
)
assert set(get_args(CitationPurpose)) >= {label for label, _ in _CUES}  # noqa: S101


def normalize(text: str) -> str:
    folded = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return " ".join(re.findall(r"[a-z0-9]+", folded.lower()))


def split_entries(text: str) -> list[tuple[int | None, str]]:
    # PDF text puts an accent beside its letter, which breaks a name in two.
    text = re.sub(r"[ \t]*[\u00a8\u00b4][ \t]*", "", text)
    marks = list(_NUMBERED.finditer(text))
    numbered: list[tuple[int, re.Match[str]]] = []
    for mark in marks:
        number = int(mark[1] or mark[2])
        # Numbers go up one by one. A number at a line start that breaks this is not an entry.
        if number == (numbered[-1][0] + 1 if numbered else 1):
            numbered.append((number, mark))
    if len(numbered) >= 3:
        ends = [mark.start() for _, mark in numbered[1:]] + [len(text)]
        return [
            (number, " ".join(text[mark.end() : end].split()))
            for (number, mark), end in zip(numbered, ends, strict=True)
        ]
    entries: list[str] = []
    current = ""
    for line in (x.strip() for x in text.splitlines()):
        if not line:
            continue
        # The year test keeps a long author list in one entry.
        complete = _YEAR.search(current) and re.search(r"(?:[.\])]|\d|/\S+)$", current)
        if complete and _AUTHOR_START.match(line):
            entries.append(current)
            current = line
        else:
            current = f"{current} {line}".strip()
    if current:
        entries.append(current)
    return [(None, " ".join(entry.split())) for entry in entries]


def parse_entry(number: int | None, text: str) -> ReferenceEntry:
    arxiv = _ARXIV.search(text)
    doi = _DOI.search(text)
    # A year can stand before an arXiv number or a DOI. Remove both first.
    years = _YEAR.findall(_DOI.sub(" ", _ARXIV.sub(" ", text)))
    return ReferenceEntry(
        number=number,
        text=text[:600],
        arxiv_id=arxiv[1].replace(" ", "") if arxiv else None,
        doi=doi[0].rstrip(".)").lower() if doi else None,
        year=int(years[-1][0]) if years else None,
    )


# arXiv ID, then DOI, then title. A title must be long, unique, and near in year.
def resolve(entries: Sequence[ReferenceEntry], nodes: Sequence[Node]) -> list[ReferenceEntry]:
    by_arxiv = {n.arxiv_id: n.key for n in nodes if n.arxiv_id}
    by_doi = {n.doi: n.key for n in nodes if n.doi}
    titles = [(f" {normalize(n.title)} ", n) for n in nodes]
    titles = [(t, n) for t, n in titles if len(t) >= 18 and len(t.split()) >= 3]
    found = []
    for entry in entries:
        target, method = None, None
        if entry.arxiv_id:
            target, method = by_arxiv.get(entry.arxiv_id, entry.arxiv_id), "arxiv"
        elif entry.doi and entry.doi in by_doi:
            target, method = by_doi[entry.doi], "doi"
        else:
            text = f" {normalize(entry.text)} "
            matches = [
                (len(title), node.key)
                for title, node in titles
                if title in text
                and (
                    entry.year is None
                    or node.published is None
                    or abs(node.published.year - entry.year) <= 2
                )
            ]
            if matches:
                longest = max(size for size, _ in matches)
                keys = {key for size, key in matches if size == longest}
                if len(keys) == 1:
                    target, method = keys.pop(), "title"
        found.append(entry.model_copy(update={"target": target, "method": method}))
    return found


def sentences(text: str) -> list[str]:
    found: list[str] = []
    for part in _SENTENCE_END.split(" ".join(text.split())):
        if found and _ABBREVIATION.search(found[-1]):
            found[-1] += f" {part}"
        elif part:
            found.append(part)
    return found


def _numbers(group: str) -> list[int]:
    numbers: list[int] = []
    for piece in re.split(r"[,;]", group):
        ends = [int(x) for x in re.split(r"[-\u2013]", piece) if x.strip()]
        if len(ends) == 2 and 0 < ends[1] - ends[0] <= 30:
            numbers += range(ends[0], ends[1] + 1)
        else:
            numbers += ends
    return numbers


# The first author surname must be in the first part of the entry, before the year or title.
def _by_author(authors: str, year: str, entries: Sequence[ReferenceEntry]) -> ReferenceEntry | None:
    surname = normalize(authors.split()[0])
    value, suffix = int(year[:4]), year[4:]
    matches = []
    for entry in entries:
        first = normalize(re.split(r",|\sand\s|\.\s+(?=(?:19|20)\d\d)", entry.text)[0])
        if entry.year == value and surname in first.split():
            matches.append(entry)
    if suffix:
        index = ord(suffix) - ord("a")
        marked = [e for e in matches if f"{value}{suffix}" in e.text]
        return marked[0] if marked else (matches[index] if index < len(matches) else None)
    return matches[0] if len(matches) == 1 else None


def markers(
    sentence: str, entries: Sequence[ReferenceEntry]
) -> list[tuple[str, ReferenceEntry | None]]:
    found: list[tuple[str, ReferenceEntry | None]] = []
    numbered = {e.number: e for e in entries if e.number is not None}
    if numbered:
        for match in _NUMBERS.finditer(sentence):
            values = _numbers(match[1])
            # "[0, 1]" is an interval, not a citation.
            if values and min(values) >= 1:
                found += [(f"[{n}]", numbered.get(n)) for n in values]
        return found
    for group in _PARENTHESIS.finditer(sentence):
        for match in _INSIDE.finditer(group[1]):
            found.append((f"{match[1]}, {match[2]}", _by_author(match[1], match[2], entries)))
    for match in _TEXTUAL.finditer(sentence):
        found.append((f"{match[1]} ({match[2]})", _by_author(match[1], match[2], entries)))
    return found


def purpose(sentence: str, section: str) -> tuple[CitationPurpose, float]:
    for label, cue in _CUES:
        if re.search(cue, sentence, re.IGNORECASE):
            return label, 0.7
    for name, label in _SECTION_PURPOSE:
        if name in section.lower():
            return label, 0.4
    return "unknown", 0.0


def map_document(document: ParsedDocument, nodes: Sequence[Node]) -> ReferenceMap:
    reference_text = "\n".join(s.text for s in document.sections if s.title == _REFERENCES)
    entries = resolve([parse_entry(*e) for e in split_entries(reference_text)], nodes)
    contexts: list[CitationContext] = []
    unlinked: list[str] = []
    for section in document.sections:
        if section.title == _REFERENCES:
            continue
        for sentence in sentences(section.text):
            for marker, entry in markers(sentence, entries):
                if entry is None:
                    unlinked.append(marker)
                    continue
                label, confidence = purpose(sentence, section.title)
                contexts.append(
                    CitationContext(
                        citing=document.arxiv_id,
                        cited=entry.target,
                        entry=entry.text,
                        marker=marker,
                        section=section.title,
                        sentence=sentence[:600],
                        purpose=label,
                        confidence=confidence,
                    )
                )
    return ReferenceMap(
        arxiv_id=document.arxiv_id,
        entries=tuple(entries),
        contexts=tuple(contexts),
        unlinked=tuple(unlinked),
    )

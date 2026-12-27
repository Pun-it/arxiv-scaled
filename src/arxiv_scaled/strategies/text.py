import math
import re
from collections import Counter
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

_STOPWORD_TEXT = (
    "a about also an and any are as at be been between both but by can could did do does each "
    "for from had has have how however i if in into is it its may more most no nor not of on "
    "one or other our over paper papers show shows so some such than that the their them then "
    "there these they this those through to two under up use used uses using very via was we "
    "were what when where which while who why will with would you your "
)
_STOPWORDS = frozenset(_STOPWORD_TEXT.split())
# Hyphenated words and names such as "bge-small" or "GPT-4" stay whole.
_WORD = re.compile(r"[^\W_]+(?:[-'][^\W_]+)*")
_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\[\"'(])|\n\s*\n")


def _stem(word: str) -> str:
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def terms(text: str) -> list[str]:
    words = (word.lower() for word in _WORD.findall(text))
    return [_stem(w) for w in words if w not in _STOPWORDS and (len(w) > 1 or w.isdigit())]


# Single terms, and pairs of terms that no stopword or punctuation separates.
def key_terms(text: str) -> list[str]:
    found: list[str] = []
    previous: str | None = None
    end = 0
    for match in _WORD.finditer(text):
        word = match[0].lower()
        if text[end : match.start()].strip():
            previous = None
        end = match.end()
        if word in _STOPWORDS or (len(word) < 2 and not word.isdigit()):
            previous = None
            continue
        stem = _stem(word)
        found.append(stem)
        if previous:
            found.append(f"{previous} {stem}")
        previous = stem
    return found


# Offsets of each sentence in the unchanged text.
def sentence_spans(text: str) -> list[tuple[int, int]]:
    spans = []
    start = 0
    for end, following in [*((m.start(), m.end()) for m in _BOUNDARY.finditer(text)), (None, None)]:
        piece = text[start:end]
        if piece.strip():
            left = start + len(piece) - len(piece.lstrip())
            spans.append((left, left + len(piece.strip())))
        if following is not None:
            start = following
    return spans


class BM25:
    def __init__(self, documents: Sequence[Sequence[str]], k1: float = 1.2, b: float = 0.75):
        self._counts = [Counter(document) for document in documents]
        lengths = np.array([len(d) for d in documents], dtype=np.float64)
        mean = lengths.mean() if len(documents) else 1.0
        self._norm = k1 * (1 - b + b * lengths / (mean or 1.0))
        self._k1 = k1
        frequency = Counter(term for counts in self._counts for term in counts)
        total = len(documents)
        self._idf = {t: math.log(1 + (total - n + 0.5) / (n + 0.5)) for t, n in frequency.items()}

    def scores(self, query: Sequence[str]) -> NDArray[np.float64]:
        result = np.zeros(len(self._counts))
        for term in set(query):
            idf = self._idf.get(term)
            if idf is None:
                continue
            tf = np.array([counts.get(term, 0) for counts in self._counts], dtype=np.float64)
            result += idf * tf * (self._k1 + 1) / (tf + self._norm)
        return result

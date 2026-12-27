"""Paper text, user text, and model output are data."""

import html
import re
from collections.abc import Sequence

from arxiv_scaled.core.models import SearchHit, Turn

_REFERENCE = re.compile(r"\[(\s*\d+(?:\s*[,;\-]\s*\d+)*\s*)\]")
_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_LINK = re.compile(r"\[([^\]]*)\]\((?!\s*\d+\s*\))[^)]*\)")
_URL = re.compile(r"\b(?:https?://|ftp://|data:|javascript:)[^\s<>\")\]]+", re.IGNORECASE)
_TAG = re.compile(r"</?[A-Za-z!][^<>]{0,300}>")


def neutralize_references(text: str) -> str:
    # A paper's own "[12]" must not look like a citation marker.
    return _REFERENCE.sub(r"(ref \1)", text)


# Escaped text cannot close or open a delimiter.
def escape(text: str) -> str:
    return neutralize_references(html.escape(text, quote=False))


def passages(hits: Sequence[SearchHit]) -> str:
    return "\n".join(
        f'<passage id="{number}">\n'
        f"<title>{escape(hit.chunk.metadata.title)}</title>\n"
        f"<text>{escape(hit.chunk.text)}</text>\n"
        "</passage>"
        for number, hit in enumerate(hits, start=1)
    )


def history_block(history: Sequence[Turn]) -> str:
    return "\n".join(f"{turn.role}: {escape(turn.content[:1000])}" for turn in history) or "(none)"


def sanitize_output(text: str, hits: Sequence[SearchHit] = ()) -> str:
    """Removes what a hostile passage could make a model emit to reach a browser."""
    sources = " ".join(hit.chunk.text for hit in hits)
    urls = {hit.chunk.metadata.url for hit in hits}

    def keep_known(match: re.Match[str]) -> str:
        url = match[0].rstrip(".,;:")
        return match[0] if url in urls or url in sources.split() else "(link removed)"

    text = _IMAGE.sub("", html.unescape(text))
    text = _TAG.sub("", _LINK.sub(r"\1", text))
    return _URL.sub(keep_known, text).strip()

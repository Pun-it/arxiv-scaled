"""BibTeX, RIS, and CSL-JSON. Titles and names are untrusted text."""

import json
import re
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

from arxiv_scaled.core.errors import ConfigError, NotFoundError
from arxiv_scaled.core.models import Paper, RetrievalRequest, parse_arxiv_id

if TYPE_CHECKING:
    from arxiv_scaled.core.container import Container

_LATEX = {
    "\\": r"\textbackslash{}",
    "{": r"\{",
    "}": r"\}",
    "&": r"\&",
    "%": r"\%",
    "#": r"\#",
    "_": r"\_",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}
_SUFFIXES = {"jr", "jr.", "sr", "sr.", "ii", "iii", "iv"}


def _line(text: str) -> str:
    return " ".join(text.split())


def latex(text: str) -> str:
    # arXiv titles hold TeX math, which must stay as it is.
    parts = re.split(r"(\$[^$]+\$)", _line(text))
    return "".join(
        part if index % 2 else "".join(_LATEX.get(c, r"\$" if c == "$" else c) for c in part)
        for index, part in enumerate(parts)
    )


def split_name(name: str) -> tuple[str, str]:
    """Returns (family, given)."""
    words = _line(name).split()
    if not words:
        return "", ""
    end = len(words) - 1
    if end and words[end].lower() in _SUFFIXES:
        end -= 1
    start = end
    # "van der Berg": lower-case particles belong to the family name.
    while start > 1 and words[start - 1].islower():
        start -= 1
    return " ".join(words[start:]), " ".join(words[:start])


def _key(paper: Paper) -> str:
    return "arxiv" + re.sub(r"[^A-Za-z0-9]+", "_", paper.arxiv_id)


def bibtex(papers: Sequence[Paper]) -> str:
    entries = []
    for paper in papers:
        names = []
        for author in paper.authors:
            family, given = split_name(author)
            names.append(f"{latex(family)}, {latex(given)}" if given else f"{{{latex(family)}}}")
        fields = {
            "title": f"{{{latex(paper.title)}}}",
            "author": " and ".join(names),
            "year": str(paper.published.year),
            "month": str(paper.published.month),
            "eprint": paper.arxiv_id,
            "archivePrefix": "arXiv",
            "primaryClass": latex(paper.primary_category),
            "url": paper.abs_url.replace("{", "%7B").replace("}", "%7D"),
        }
        if paper.doi:
            fields["doi"] = paper.doi.replace("{", "").replace("}", "")
        if paper.journal_ref:
            fields["note"] = latex(paper.journal_ref)
        body = ",\n".join(f"  {name} = {{{value}}}" for name, value in fields.items() if value)
        entries.append(f"@misc{{{_key(paper)},\n{body}\n}}\n")
    return "\n".join(entries)


def ris(papers: Sequence[Paper]) -> str:
    records = []
    for paper in papers:
        fields = [("TY", "UNPB"), ("TI", paper.title)]
        for author in paper.authors:
            family, given = split_name(author)
            fields.append(("AU", f"{family}, {given}" if given else family))
        fields += [
            ("PY", str(paper.published.year)),
            ("DA", paper.published.strftime("%Y/%m/%d")),
            ("AB", paper.abstract),
            ("UR", paper.abs_url),
            ("DO", paper.doi or ""),
            ("ID", paper.arxiv_id),
            ("PB", "arXiv"),
        ]
        lines = [f"{tag}  - {_line(value)}" for tag, value in fields if _line(value)]
        records.append("\r\n".join([*lines, "ER  - ", ""]))
    return "\r\n".join(records)


def csl_json(papers: Sequence[Paper]) -> str:
    items = []
    for paper in papers:
        authors = []
        for author in paper.authors:
            family, given = split_name(author)
            authors.append({"family": family, "given": given} if given else {"literal": family})
        day = paper.published
        item: dict[str, object] = {
            "id": paper.arxiv_id,
            "type": "article",
            "title": _line(paper.title),
            "author": authors,
            "abstract": _line(paper.abstract),
            "issued": {"date-parts": [[day.year, day.month, day.day]]},
            "URL": paper.abs_url,
            "publisher": "arXiv",
            "number": f"arXiv:{paper.arxiv_id}",
        }
        if paper.doi:
            item["DOI"] = paper.doi
        items.append(item)
    return json.dumps(items, ensure_ascii=False, indent=2) + "\n"


FORMATS: dict[str, Callable[[Sequence[Paper]], str]] = {
    "bibtex": bibtex,
    "ris": ris,
    "csl": csl_json,
}


def export(papers: Sequence[Paper], format: str) -> str:
    if format not in FORMATS:
        raise ConfigError(
            f"Unknown export format '{format}'.", f"Use one of: {', '.join(FORMATS)}."
        )
    return FORMATS[format](papers)


def stored_paper(container: "Container", reference: str) -> Paper:
    try:
        arxiv_id = parse_arxiv_id(reference)[0]
    except ValueError as error:
        raise ConfigError(str(error), "Correct the ID.") from None
    record = container.state().get(arxiv_id)
    if record is None:
        raise NotFoundError(f"The paper {arxiv_id} is not in the library.", "Ingest it first.")
    return record.paper


# By IDs, else by search, else the newest papers.
def select_papers(
    container: "Container", ids: Sequence[str] = (), query: str = "", limit: int = 50
) -> list[Paper]:
    if ids:
        return [stored_paper(container, i) for i in ids]
    if query:
        hits = container.retriever().retrieve(RetrievalRequest(query=query, top_k=min(limit, 100)))
        found = dict.fromkeys(hit.chunk.arxiv_id for hit in hits)
        return [r.paper for i in found if (r := container.state().get(i))]
    return [r.paper for r in container.state().list_papers(limit=limit)]

"""A sample of real arXiv abstracts with balanced groups and a split by date."""

from datetime import UTC, datetime
from pathlib import Path

from arxiv_scaled.core.container import Container
from arxiv_scaled.core.errors import SourceError
from arxiv_scaled.core.models import Paper, SourceQuery
from arxiv_scaled.core.taxonomy import load_taxonomy
from arxiv_scaled.evaluation.runner import Progress

# Train papers are older than each test paper.
TRAIN_WINDOW = (datetime(2025, 1, 6, tzinfo=UTC), datetime(2025, 6, 30, tzinfo=UTC))
TEST_WINDOW = (datetime(2026, 6, 1, tzinfo=UTC), datetime(2026, 11, 30, tzinfo=UTC))


def group_of(category: str) -> str:
    found = load_taxonomy().get(category)
    return found.group if found else ""


def fetch(
    container: Container,
    path: Path,
    window: tuple[datetime, datetime],
    per_group: int,
    progress: Progress,
) -> list[Paper]:
    """Takes the first papers of each group in the window. A file on disk is used again."""
    if path.exists():
        lines = path.read_text(encoding="utf-8").split("\n")
        return [Paper.model_validate_json(line) for line in lines if line]
    groups: dict[str, list[str]] = {}
    for category in load_taxonomy().values():
        groups.setdefault(category.group, []).append(category.code)
    chosen: dict[str, Paper] = {}
    for group, codes in sorted(groups.items()):
        found = 0
        # Cross-lists of other groups are dropped, so ask for more than needed.
        query = SourceQuery(
            categories=tuple(codes), since=window[0], until=window[1], max_results=per_group * 3
        )
        for paper in container.source().search(query):
            if group_of(paper.primary_category) == group and paper.arxiv_id not in chosen:
                chosen[paper.arxiv_id] = paper
                found += 1
            if found == per_group:
                break
        progress(f"{path.stem}: {found} papers for {group}")
        if found < per_group // 2:
            raise SourceError(
                f"arXiv gave only {found} papers for {group}.", "Run again, or lower --per-group."
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(p.model_dump_json() + "\n" for p in chosen.values()), encoding="utf-8")
    return list(chosen.values())

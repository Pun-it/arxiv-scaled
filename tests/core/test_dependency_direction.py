import ast
from pathlib import Path

import arxiv_scaled

ALLOWED: dict[str, set[str]] = {
    "core": set(),
    "ingest": {"core"},
    "index": {"core"},
    "llm": {"core"},
    "agent": {"core", "llm"},
    "boost": {"core", "llm", "agent"},
    "research": {"core"},
    "strategies": {"core"},
    "citations": {"core", "index"},
    "evaluation": {"core", "boost"},
    "observability": {"core"},
    "interfaces": {"core", "research", "evaluation", "observability"},
}


def violations(source: str, module: str) -> list[str]:
    parts = module.split(".")
    if len(parts) < 3:
        return []
    package = parts[1]
    if package not in ALLOWED:
        return [f"{module}: package '{package}' has no dependency rule"]
    targets: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            targets += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = parts[: len(parts) - node.level] if node.level else []
            name = ".".join(base + ([node.module] if node.module else []))
            targets += [f"{name}.{alias.name}" for alias in node.names]
    found = []
    for target in targets:
        pieces = target.split(".")
        if pieces[0] != "arxiv_scaled" or len(pieces) < 2 or pieces[1] not in ALLOWED:
            continue
        if pieces[1] != package and pieces[1] not in ALLOWED[package]:
            found.append(f"{module} imports {target}")
    return found


def test_packages_respect_the_dependency_direction():
    root = Path(arxiv_scaled.__file__).parent
    found = []
    for path in root.rglob("*.py"):
        module = ".".join(("arxiv_scaled", *path.relative_to(root).with_suffix("").parts))
        found += violations(path.read_text(encoding="utf-8"), module)
    assert found == []


def test_the_check_catches_violations():
    for source in (
        "import arxiv_scaled.index.lexical",
        "from arxiv_scaled.index import lexical",
        "from arxiv_scaled import index",
        "from ..index import lexical",
        "def f():\n    from arxiv_scaled.index import lexical",
    ):
        assert violations(source, "arxiv_scaled.ingest.pipeline"), source
    assert not violations("from arxiv_scaled.core import models", "arxiv_scaled.ingest.pipeline")
    assert not violations("from .state import X", "arxiv_scaled.ingest.pipeline")

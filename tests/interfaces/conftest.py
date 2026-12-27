import json
from pathlib import Path

import pytest

from arxiv_scaled.core.container import Container
from arxiv_scaled.core.registry import Registry
from arxiv_scaled.core.settings import IngestSettings, ObservabilitySettings, Settings

PAPERS = {
    "2601.00001": (
        "Sparse attention for long documents",
        "Sparse attention reduces memory use in transformer models. "
        "The method keeps accuracy on long documents.",
        ["cs.LG", "cs.CL"],
    ),
    "2601.00002": (
        "Graph retrieval for question answering",
        "Graph retrieval links entities across passages. It improves multi-hop answers.",
        ["cs.CL"],
    ),
    "2601.00003": (
        "Black hole entropy & <script>alert(1)</script> [x](http://evil.test)",
        "We count states of a black hole. The entropy grows with the area.",
        ["hep-th"],
    ),
}


@pytest.fixture
def paper_folder(tmp_path: Path) -> Path:
    folder = tmp_path / "papers"
    folder.mkdir()
    for number, (name, (title, abstract, categories)) in enumerate(PAPERS.items()):
        (folder / f"{name}.md").write_text(f"# Results\n\n{abstract}\n", encoding="utf-8")
        metadata = {
            "title": title,
            "abstract": abstract,
            "authors": ["Ada Example", "Alan van der Sample"],
            "categories": categories,
            "published": f"2026-01-1{number + 2}",
        }
        (folder / f"{name}.json").write_text(json.dumps(metadata), encoding="utf-8")
    return folder


@pytest.fixture
def library(tmp_path: Path, paper_folder: Path, fake_embedder, fake_clock):
    settings = Settings(
        data_dir=tmp_path / "data",
        ingest=IngestSettings(source="local", local_dir=paper_folder),
        observability=ObservabilitySettings(telemetry="prometheus"),
    )
    container = Container(
        settings, Registry(), overrides={"embedder": fake_embedder, "clock": fake_clock}
    )
    report = container.pipeline().run()
    assert (report.indexed, report.failed) == (3, 0), report.errors
    yield container
    container.close()

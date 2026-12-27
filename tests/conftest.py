import hashlib
import os
import re
from collections.abc import Callable, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from arxiv_scaled.core.container import Container
from arxiv_scaled.core.models import Paper
from arxiv_scaled.core.ports import Vectors
from arxiv_scaled.core.registry import Registry
from arxiv_scaled.core.settings import Settings


class FakeEmbedder:
    """Deterministic bag of words. Texts that share words get a higher similarity."""

    model_name = "fake"
    dimension = 64

    def embed_documents(self, texts: Sequence[str]) -> Vectors:
        rows = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for row, text in zip(rows, texts, strict=True):
            for word in re.findall(r"\w+", text.lower()):
                row[hashlib.sha256(word.encode()).digest()[0] % self.dimension] += 1
            row /= np.linalg.norm(row) or 1
        return rows

    def embed_query(self, text: str) -> Vectors:
        return self.embed_documents([text])[0]


class FakeClock:
    def __init__(self) -> None:
        self.current = datetime(2026, 1, 15, 12, 0, tzinfo=UTC)
        self.slept: list[float] = []

    def now(self) -> datetime:
        return self.current

    def monotonic(self) -> float:
        return self.current.timestamp()

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.current += timedelta(seconds=seconds)


@pytest.fixture(autouse=True)
def _isolated_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for name in list(os.environ):
        if name.startswith("ARXIV_SCALED_"):
            monkeypatch.delenv(name)
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def fake_embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture
def fake_clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def make_paper() -> Callable[..., Paper]:
    def make(arxiv_id: str = "2601.00001", **changes: Any) -> Paper:
        fields: dict[str, Any] = {
            "arxiv_id": arxiv_id,
            "title": "Sparse attention for long documents",
            "abstract": "We study sparse attention in transformer models.",
            "authors": ("Ada Example", "Alan Sample"),
            "categories": ("cs.LG", "cs.CL"),
            "primary_category": "cs.LG",
            "published": datetime(2026, 1, 10, tzinfo=UTC),
            "updated": datetime(2026, 1, 11, tzinfo=UTC),
            "abs_url": f"https://arxiv.org/abs/{arxiv_id}",
            "pdf_url": f"https://arxiv.org/pdf/{arxiv_id}",
        }
        return Paper(**(fields | changes))

    return make


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(data_dir=tmp_path / "data")


@pytest.fixture
def container(settings: Settings, fake_embedder: FakeEmbedder, fake_clock: FakeClock):
    built = Container(
        settings, Registry(), overrides={"embedder": fake_embedder, "clock": fake_clock}
    )
    yield built
    built.close()

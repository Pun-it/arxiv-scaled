from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from arxiv_scaled.core.container import Container


class NoopTelemetry:
    @contextmanager
    def span(self, name: str, **attributes: str | int | float) -> Iterator[None]:
        yield

    def count(self, name: str, value: float = 1, **labels: str) -> None:
        pass

    def observe(self, name: str, value: float, **labels: str) -> None:
        pass


def build(container: "Container") -> NoopTelemetry:
    return NoopTelemetry()

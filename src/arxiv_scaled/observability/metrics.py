"""Prometheus metrics. Metrics are created on the first use of a name."""

import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from typing import TYPE_CHECKING

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest

if TYPE_CHECKING:
    from arxiv_scaled.core.container import Container

_PREFIX = "arxiv_scaled_"


class PrometheusTelemetry:
    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self._metrics: dict[str, Counter | Histogram | Gauge] = {}
        self._lock = threading.Lock()

    def _metric(
        self, kind: type[Counter] | type[Histogram] | type[Gauge], name: str, labels: list[str]
    ) -> Counter | Histogram | Gauge:
        with self._lock:
            if name not in self._metrics:
                self._metrics[name] = kind(
                    _PREFIX + name, name.replace("_", " "), labels, registry=self.registry
                )
            return self._metrics[name]

    @contextmanager
    def span(self, name: str, **attributes: str | int | float) -> Iterator[None]:
        started = time.perf_counter()
        try:
            yield
        finally:
            self.observe(
                "span_seconds",
                time.perf_counter() - started,
                span=name,
                stage=str(attributes.get("stage", "")),
            )

    def count(self, name: str, value: float = 1, **labels: str) -> None:
        metric = self._metric(Counter, name, sorted(labels))
        (metric.labels(**labels) if labels else metric).inc(value)  # type: ignore[union-attr]

    def observe(self, name: str, value: float, **labels: str) -> None:
        metric = self._metric(Histogram, name, sorted(labels))
        (metric.labels(**labels) if labels else metric).observe(value)  # type: ignore[union-attr]

    def gauge(self, name: str, value: float) -> None:
        self._metric(Gauge, name, []).set(value)  # type: ignore[union-attr]

    def render(self) -> bytes:
        return generate_latest(self.registry)


# The ledger also holds the calls of other processes and of the boost layer.
def render(container: "Container") -> bytes:
    telemetry = container.telemetry()
    if not isinstance(telemetry, PrometheusTelemetry):
        telemetry = PrometheusTelemetry()
    midnight: datetime = container.clock().now().replace(hour=0, minute=0, second=0, microsecond=0)
    today = container.usage().summary(midnight)
    telemetry.gauge("llm_today_calls", today.calls)
    telemetry.gauge("llm_today_tokens", today.input_tokens + today.output_tokens)
    telemetry.gauge("llm_today_cost_usd", today.cost_usd)
    telemetry.gauge("llm_today_unpriced_calls", today.unpriced_calls)
    telemetry.gauge("index_chunks", container.vector_store().count())
    return telemetry.render()


def build(container: "Container") -> PrometheusTelemetry:
    return PrometheusTelemetry()

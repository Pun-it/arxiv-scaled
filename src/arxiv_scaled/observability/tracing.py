"""OpenTelemetry traces. Metrics still go to Prometheus."""

import sys
from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

from arxiv_scaled.core.optional import require
from arxiv_scaled.observability.metrics import PrometheusTelemetry

if TYPE_CHECKING:
    from arxiv_scaled.core.container import Container


class OtelTelemetry(PrometheusTelemetry):
    def __init__(self, provider: Any) -> None:
        super().__init__()
        self._provider = provider
        self._tracer = provider.get_tracer("arxiv_scaled")

    @contextmanager
    def span(self, name: str, **attributes: str | int | float) -> Iterator[None]:
        with (
            self._tracer.start_as_current_span(name, attributes=attributes),
            super().span(name, **attributes),
        ):
            yield

    def close(self) -> None:
        self._provider.shutdown()


def build(container: "Container") -> OtelTelemetry:
    sdk = require("opentelemetry.sdk.trace", "otel")
    export = require("opentelemetry.sdk.trace.export", "otel")
    resources = require("opentelemetry.sdk.resources", "otel")
    provider = sdk.TracerProvider(
        resource=resources.Resource.create({"service.name": "arxiv-scaled"})
    )
    endpoint = container.settings.observability.otel_endpoint
    if endpoint:
        otlp = require("opentelemetry.exporter.otlp.proto.http.trace_exporter", "otel")
        exporter = otlp.OTLPSpanExporter(endpoint=endpoint)
    else:
        # No endpoint: print spans to stderr. stdout belongs to command output.
        exporter = export.ConsoleSpanExporter(out=sys.stderr)
    provider.add_span_processor(export.BatchSpanProcessor(exporter))
    return OtelTelemetry(provider)

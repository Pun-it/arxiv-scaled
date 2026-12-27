from collections.abc import Sequence

from arxiv_scaled.core.container import Container
from arxiv_scaled.core.errors import ConfigError
from arxiv_scaled.core.models import RetrievalRequest, SearchFilter, SearchHit
from arxiv_scaled.core.ports import RetrievalStrategy, Retriever
from arxiv_scaled.strategies.base import merge, pool_size

# These stages change earlier hits, so they cannot start a pipeline.
TRANSFORMS = frozenset({"late", "compress", "corrective"})


class HybridStrategy:
    def __init__(self, container: Container, retriever: Retriever) -> None:
        self._container = container
        self._retriever = retriever

    def retrieve(
        self, request: RetrievalRequest, hits: Sequence[SearchHit] = ()
    ) -> list[SearchHit]:
        wider = request.model_copy(update={"top_k": pool_size(self._container, request)})
        return merge(hits, self._retriever.retrieve(wider), "hybrid")


class Pipeline:
    """Runs named stages in order. It is also a Retriever, so each interface can use it."""

    def __init__(
        self,
        container: Container,
        stages: Sequence[str],
        built: dict[str, RetrievalStrategy] | None = None,
    ) -> None:
        names = tuple(stages)
        known = container.registry.names("strategy")
        unknown = [name for name in names if name not in known]
        if unknown or not names or names[0] in TRANSFORMS:
            fault = (
                f"Unknown pipeline stage '{unknown[0]}'."
                if unknown
                else "A pipeline must start with a stage that searches."
            )
            raise ConfigError(
                fault,
                "Set ARXIV_SCALED_STRATEGIES__PIPELINE to names from this list: "
                f"{', '.join(known)}.",
            )
        self._container = container
        self.stages = names
        built = {} if built is None else built
        for name in names:
            if name not in built:
                built[name] = container.registry.create("strategy", name, container)
        self._built = [built[name] for name in names]

    def retrieve(self, request: RetrievalRequest) -> list[SearchHit]:
        parse = self._container.registry.create("query_parser", "default", self._container)
        query, filter = parse(request.query, request.filter)
        if not query:
            raise ConfigError("The query has filters only.", "Add one or more search words.")
        request = request.model_copy(update={"query": query, "filter": filter})
        telemetry = self._container.telemetry()
        hits: list[SearchHit] = []
        for name, stage in zip(self.stages, self._built, strict=True):
            with telemetry.span("retrieval.stage", stage=name):
                hits = stage.retrieve(request, hits)
        return hits[: request.top_k]

    def similar(
        self, arxiv_id: str, top_k: int = 8, filter: SearchFilter = SearchFilter()
    ) -> list[SearchHit]:
        hybrid: Retriever = self._container.registry.create("retriever", "hybrid", self._container)
        return hybrid.similar(arxiv_id, top_k, filter)


def build_hybrid(container: Container) -> HybridStrategy:
    return HybridStrategy(container, container.registry.create("retriever", "hybrid", container))


def build(container: Container) -> Pipeline:
    return Pipeline(container, container.settings.strategies.pipeline)

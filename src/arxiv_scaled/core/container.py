import threading
from collections.abc import Sequence
from typing import Any, Literal, cast

from arxiv_scaled.core import ports
from arxiv_scaled.core.clock import SystemClock
from arxiv_scaled.core.database import Database
from arxiv_scaled.core.registry import Registry, default_registry
from arxiv_scaled.core.settings import Settings, load_settings

BoostMode = Literal["default", "on", "off", "auto"]
# A variant builds these again. It takes everything else from its parent.
_VARIANT_SLOTS = frozenset(
    {"retriever", "generator", "agent", "reasoner", "researcher", "composer"}
)
_MAX_VARIANTS = 4


class Container:
    """Builds each component on first use and then returns the same object."""

    def __init__(
        self,
        settings: Settings | None = None,
        registry: Registry | None = None,
        overrides: dict[str, Any] | None = None,
    ) -> None:
        self.settings = settings or load_settings()
        self.registry = registry or default_registry()
        # Keys are the method names below, for example "embedder".
        self._instances: dict[str, Any] = dict(overrides or {})
        self._lock = threading.RLock()
        self._parent: Container | None = None
        self._variants: dict[tuple[tuple[str, ...], str], Container] = {}

    # "auto" uses the boost layer when a small model is named.
    def agent_backend(self, boost: BoostMode) -> str:
        if boost == "default":
            return self.settings.agent.backend
        llm = self.settings.llm
        named = self.settings.boost.model or (llm.provider == "ollama" and llm.model)
        return "boost" if boost == "on" or (boost == "auto" and named) else "langgraph"

    def variant(self, pipeline: Sequence[str] = (), boost: BoostMode = "default") -> "Container":
        """A container with another retrieval pipeline or agent for one request."""
        stages = tuple(pipeline)
        backend = self.agent_backend(boost)
        if not stages and backend == self.settings.agent.backend:
            return self
        settings = self.settings.model_copy(
            update={"agent": self.settings.agent.model_copy(update={"backend": backend})}
        )
        if stages:
            settings.retrieval = settings.retrieval.model_copy(update={"retriever": "pipeline"})
            settings.strategies = settings.strategies.model_copy(update={"pipeline": stages})
        with self._lock:
            key = (stages, backend)
            if key not in self._variants:
                if len(self._variants) >= _MAX_VARIANTS:
                    # Not closed: a request that is in progress can still use it.
                    del self._variants[next(iter(self._variants))]
                child = Container(settings, self.registry)
                child._parent, child._lock = self, self._lock
                self._variants[key] = child
            return self._variants[key]

    def _get(self, slot: str, kind: str, name: str) -> Any:
        if self._parent is not None and slot not in _VARIANT_SLOTS:
            return self._parent._get(slot, kind, name)
        with self._lock:
            if slot not in self._instances:
                self._instances[slot] = self.registry.create(kind, name, self)
            return self._instances[slot]

    def database(self) -> Database:
        if self._parent is not None:
            return self._parent.database()
        with self._lock:
            if "database" not in self._instances:
                self._instances["database"] = Database(self.settings.database_path)
            return cast(Database, self._instances["database"])

    def clock(self) -> ports.Clock:
        if self._parent is not None:
            return self._parent.clock()
        with self._lock:
            return cast(ports.Clock, self._instances.setdefault("clock", SystemClock()))

    def telemetry(self) -> ports.Telemetry:
        name = self.settings.observability.telemetry
        return cast(ports.Telemetry, self._get("telemetry", "telemetry", name))

    def source(self) -> ports.PaperSource:
        return cast(ports.PaperSource, self._get("source", "source", self.settings.ingest.source))

    def parser(self) -> ports.DocumentParser:
        name = self.settings.ingest.parser
        return cast(ports.DocumentParser, self._get("parser", "parser", name))

    def chunker(self) -> ports.Chunker:
        return cast(ports.Chunker, self._get("chunker", "chunker", self.settings.ingest.chunker))

    def classifier(self) -> ports.Classifier:
        name = self.settings.classify.classifier
        return cast(ports.Classifier, self._get("classifier", "classifier", name))

    def state(self) -> ports.StateStore:
        return cast(ports.StateStore, self._get("state", "state", self.settings.ingest.state))

    def pipeline(self) -> ports.IngestPipeline:
        name = self.settings.ingest.pipeline
        return cast(ports.IngestPipeline, self._get("pipeline", "pipeline", name))

    def scheduler(self) -> ports.Scheduler:
        name = self.settings.schedule.scheduler
        return cast(ports.Scheduler, self._get("scheduler", "scheduler", name))

    def embedder(self) -> ports.Embedder:
        return cast(ports.Embedder, self._get("embedder", "embedder", self.settings.embed.backend))

    def vector_store(self) -> ports.VectorStore:
        name = self.settings.vector.backend
        return cast(ports.VectorStore, self._get("vector_store", "vector", name))

    def lexical_index(self) -> ports.LexicalIndex:
        name = self.settings.retrieval.lexical_backend
        return cast(ports.LexicalIndex, self._get("lexical_index", "lexical", name))

    def indexer(self) -> ports.ChunkIndexer:
        name = self.settings.retrieval.indexer
        return cast(ports.ChunkIndexer, self._get("indexer", "indexer", name))

    def maintenance(self) -> ports.IndexMaintenance:
        return cast(ports.IndexMaintenance, self._get("maintenance", "maintenance", "default"))

    def reranker(self) -> ports.Reranker:
        name = self.settings.retrieval.reranker
        return cast(ports.Reranker, self._get("reranker", "reranker", name))

    def retriever(self) -> ports.Retriever:
        return cast(ports.Retriever, self._get("retriever", "retrieval_wrapper", "citations"))

    def citation_source(self) -> ports.CitationSource:
        source = self._get("citation_source", "citation_source", "openalex")
        return cast(ports.CitationSource, source)

    def citations(self) -> ports.CitationLibrary:
        return cast(ports.CitationLibrary, self._get("citations", "citations", "default"))

    def researcher(self) -> ports.DeepResearcher:
        return cast(ports.DeepResearcher, self._get("researcher", "researcher", "default"))

    def composer(self) -> ports.PipelineComposer:
        return cast(ports.PipelineComposer, self._get("composer", "composer", "default"))

    # None means that no provider is configured. Callers then stay extractive.
    def llm(self) -> ports.LLMClient | None:
        if self._parent is not None:
            return self._parent.llm()
        if "llm" not in self._instances and not self.settings.llm.configured_providers():
            return None
        return cast(ports.LLMClient, self._get("llm", "llm", "router"))

    def cache(self) -> ports.Cache:
        return cast(ports.Cache, self._get("cache", "cache", self.settings.llm.cache_backend))

    def usage(self) -> ports.UsageLedger:
        return cast(ports.UsageLedger, self._get("usage", "usage", self.settings.llm.usage_backend))

    def generator(self) -> ports.AnswerGenerator:
        name = self.settings.agent.generator
        if name == "auto":
            name = "llm" if self.settings.llm.configured_providers() else "extractive"
        return cast(ports.AnswerGenerator, self._get("generator", "generator", name))

    def memory(self) -> ports.ConversationMemory:
        name = self.settings.agent.memory
        return cast(ports.ConversationMemory, self._get("memory", "memory", name))

    def agent(self) -> ports.ResearchAgent:
        return cast(ports.ResearchAgent, self._get("agent", "agent", self.settings.agent.backend))

    def analyst(self) -> ports.PaperAnalyst:
        return cast(ports.PaperAnalyst, self.agent())

    def reasoner(self) -> ports.ReasoningStrategy:
        name = self.settings.boost.reasoner
        return cast(ports.ReasoningStrategy, self._get("reasoner", "reasoner", name))

    # Closes every built component that has a close method. The database closes last.
    def close(self) -> None:
        with self._lock:
            for child in self._variants.values():
                child.close()
            self._variants.clear()
            database = self._instances.pop("database", None)
            for instance in reversed(self._instances.values()):
                close = getattr(instance, "close", None)
                if callable(close):
                    close()
            if database is not None:
                database.close()
            self._instances.clear()

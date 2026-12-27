from collections.abc import Callable
from importlib import import_module
from importlib.metadata import entry_points
from typing import TYPE_CHECKING, Any

from arxiv_scaled.core.errors import ComponentUnavailableError, UnknownComponentError

if TYPE_CHECKING:
    from arxiv_scaled.core.container import Container

Builder = Callable[["Container"], Any]
ENTRY_POINT_GROUP = "arxiv_scaled.components"

# kind -> name -> "module:function", relative to arxiv_scaled. Imported only when created.
BUILTINS: dict[str, dict[str, str]] = {
    "source": {"arxiv": "ingest.arxiv:build_source", "local": "ingest.local:build_source"},
    "parser": {"pdfium": "ingest.pdf:build_parser"},
    "chunker": {
        "section": "ingest.chunking:build_section_chunker",
        "window": "ingest.chunking:build_window_chunker",
        "semantic": "ingest.chunking:build_semantic_chunker",
    },
    "classifier": {
        "embedding": "ingest.classify:build_embedding",
        "linear": "ingest.classify:build_linear",
        "llm": "ingest.classify:build_llm",
        "ensemble": "ingest.classify:build_ensemble",
        "tfidf": "ingest.classify:build_tfidf",
    },
    "state": {"sqlite": "ingest.state:build_state_store"},
    "pipeline": {"default": "ingest.pipeline:build_pipeline"},
    "scheduler": {"daily": "ingest.scheduler:build_scheduler"},
    "embedder": {
        "fastembed": "index.embedders:build_fastembed",
        "hashing": "index.embedders:build_hashing",
        "openai": "index.embedders:build_openai",
    },
    "vector": {
        "sqlite": "index.vector_sqlite:build",
        "qdrant": "index.vector_qdrant:build",
        "pinecone": "index.vector_pinecone:build",
    },
    "lexical": {"fts5": "index.lexical:build"},
    "indexer": {"default": "index.indexer:build"},
    "reranker": {
        "none": "index.rerank:build_identity",
        "cross_encoder": "index.rerank:build_cross_encoder",
    },
    "maintenance": {"default": "index.maintenance:build"},
    "retriever": {
        "hybrid": "index.retriever:build",
        "pipeline": "strategies.pipeline:build",
    },
    "strategy": {
        "hybrid": "strategies.pipeline:build_hybrid",
        "graph": "strategies.graph:build",
        "citation": "strategies.citation:build",
        "tree": "strategies.tree:build",
        "sections": "strategies.sections:build",
        "contextual": "strategies.contextual:build",
        "splade": "strategies.late:build_splade",
        "late": "strategies.late:build",
        "compress": "strategies.compress:build",
        "corrective": "strategies.corrective:build",
        "tools": "strategies.tools:build",
    },
    "citation_source": {"openalex": "ingest.openalex:build"},
    "citations": {"default": "citations.library:build"},
    # Wraps the configured retriever with citation filters, sort, and data.
    "retrieval_wrapper": {"citations": "citations.search:build"},
    "query_parser": {"default": "index.filters:build_parser"},
    "researcher": {"default": "strategies.research:build"},
    "composer": {"default": "strategies.composer:build"},
    "llm": {
        "router": "llm.router:build",
        "openai": "llm.openai_compatible:build",
        "anthropic": "llm.anthropic:build",
        "groq": "llm.openai_compatible:build_groq",
        "gemini": "llm.openai_compatible:build_gemini",
        "openrouter": "llm.openai_compatible:build_openrouter",
        "ollama": "llm.openai_compatible:build_ollama",
    },
    "cache": {"sqlite": "llm.cache:build"},
    "usage": {"sqlite": "llm.usage:build"},
    "generator": {
        "llm": "agent.generate:build_llm",
        "extractive": "agent.generate:build_extractive",
    },
    "memory": {"sqlite": "agent.memory:build"},
    "agent": {"langgraph": "agent.graph:build", "boost": "boost.agent:build"},
    "reasoner": {"boost": "boost.strategy:build"},
    "telemetry": {
        "noop": "core.telemetry:build",
        "prometheus": "observability.metrics:build",
        "otel": "observability.tracing:build",
    },
}


class Registry:
    def __init__(self, builtins: dict[str, dict[str, str]] | None = None) -> None:
        source = BUILTINS if builtins is None else builtins
        self._targets: dict[str, dict[str, str | Builder]] = {
            kind: {name: f"arxiv_scaled.{target}" for name, target in names.items()}
            for kind, names in source.items()
        }

    def register(self, kind: str, name: str, builder: str | Builder) -> None:
        self._targets.setdefault(kind, {})[name] = builder

    # Plugins declare an entry point named "kind.name" with a "module:function" value.
    def load_entry_points(self) -> None:
        for point in entry_points(group=ENTRY_POINT_GROUP):
            kind, _, name = point.name.partition(".")
            self.register(kind, name, point.value)

    def names(self, kind: str) -> list[str]:
        return sorted(self._targets.get(kind, {}))

    def kinds(self) -> list[str]:
        return sorted(self._targets)

    def create(self, kind: str, name: str, container: "Container") -> Any:
        target = self._targets.get(kind, {}).get(name)
        if target is None:
            known = ", ".join(self.names(kind)) or "none"
            raise UnknownComponentError(
                f"Unknown {kind} '{name}'.", f"Use one of these names: {known}."
            )
        builder = self._resolve(kind, name, target) if isinstance(target, str) else target
        return builder(container)

    def _resolve(self, kind: str, name: str, target: str) -> Builder:
        module_name, _, attribute = target.partition(":")
        unavailable = ComponentUnavailableError(
            f"The {kind} '{name}' is registered but {target} does not exist.",
            "Install the complete package, or choose another name in the settings.",
        )
        try:
            module = import_module(module_name)
        except ModuleNotFoundError as error:
            # A missing third-party import inside an existing module must not be hidden.
            if error.name and (
                module_name == error.name or module_name.startswith(f"{error.name}.")
            ):
                raise unavailable from error
            raise
        builder: Builder | None = getattr(module, attribute, None)
        if builder is None:
            raise unavailable
        return builder


def default_registry() -> Registry:
    registry = Registry()
    registry.load_entry_points()
    return registry

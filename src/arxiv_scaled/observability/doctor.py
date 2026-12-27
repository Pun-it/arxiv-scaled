"""Checks of the local setup. No check calls a paid or a remote service."""

from collections.abc import Callable
from dataclasses import dataclass
from importlib.util import find_spec
from typing import TYPE_CHECKING

import httpx

from arxiv_scaled.core.errors import ArxivScaledError

if TYPE_CHECKING:
    from arxiv_scaled.core.container import Container

_EXTRAS = {
    "qdrant": "qdrant_client",
    "pinecone": "pinecone",
    "ui": "streamlit",
    "mcp": "mcp",
    "otel": "opentelemetry.sdk",
}


@dataclass(frozen=True)
class Check:
    name: str
    ok: bool
    detail: str


def _check(name: str, run: Callable[[], str]) -> Check:
    try:
        return Check(name, True, run())
    except ArxivScaledError as error:
        return Check(name, False, str(error))
    except (OSError, httpx.HTTPError) as error:
        return Check(name, False, f"{type(error).__name__}: {error}")


def _installed(module: str) -> bool:
    try:
        return find_spec(module) is not None
    except ModuleNotFoundError:
        return False


def run_checks(container: "Container") -> list[Check]:
    settings = container.settings

    def database() -> str:
        with container.database().read() as connection:
            connection.execute("SELECT 1")
        return str(settings.database_path)

    def index() -> str:
        stats = container.maintenance().stats()
        report = container.maintenance().check()
        if not report.consistent:
            raise ArxivScaledError(
                "The vector index and the text index do not agree.",
                "Run: arxiv-scaled index rebuild",
            )
        return f"{stats.papers} papers, {stats.vector_chunks} chunks ({stats.vector_backend})"

    def llm() -> str:
        providers = settings.llm.configured_providers()
        return ", ".join(providers) if providers else "none: answers are extractive quotes"

    def boost() -> str:
        options = settings.boost
        model = options.model or settings.llm.model
        if container.agent_backend("auto") != "boost" and settings.agent.backend != "boost":
            return "off"
        if options.api != "ollama":
            return f"{model} on an OpenAI-compatible server (not contacted)"
        base = (options.base_url or "http://127.0.0.1:11434").rstrip("/")
        names = [m["name"] for m in httpx.get(f"{base}/api/tags", timeout=5).json()["models"]]
        if model not in names and f"{model}:latest" not in names:
            raise ArxivScaledError(
                f"Ollama does not have the model '{model}'.", f"Run: ollama pull {model}"
            )
        return f"{model} at {base}"

    def exposure() -> str:
        settings.check_api_exposure()
        return f"{settings.api.host}:{settings.api.port}"

    def embedder() -> str:
        cache = settings.model_cache_dir
        if settings.embed.backend != "fastembed":
            return settings.embed.backend
        if cache.is_dir() and any(cache.iterdir()):
            return f"{settings.embed.model} (cache: {cache})"
        return f"{settings.embed.model} downloads at first use"

    checks = [
        _check("database", database),
        _check("index", index),
        _check("embedder", embedder),
        _check("llm", llm),
        _check("boost", boost),
        _check("api", exposure),
    ]
    checks += [
        Check(f"extra {extra}", True, "installed" if _installed(module) else "not installed")
        for extra, module in _EXTRAS.items()
    ]
    return checks

import hashlib
import re
import threading
from collections.abc import Sequence
from typing import Any

import httpx
import numpy as np

from arxiv_scaled.core.container import Container
from arxiv_scaled.core.database import Database
from arxiv_scaled.core.errors import ArxivScaledError, ConfigError
from arxiv_scaled.core.ports import Clock, Embedder, Vectors

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
_ATTEMPTS = 3


class EmbeddingError(ArxivScaledError):
    pass


def query_prefix(model: str) -> str:
    name = model.casefold()
    return BGE_QUERY_PREFIX if "bge-" in name and "-en" in name else ""


def _normalize(rows: Any) -> Vectors:
    matrix = np.asarray(rows, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return (matrix / np.where(norms == 0, 1, norms)).astype(np.float32)


class HashingEmbedder:
    """Feature hashing of words. Needs no model and no download."""

    def __init__(self, dimension: int = 384) -> None:
        self.dimension = dimension
        self.model_name = f"hashing-{dimension}"

    def embed_documents(self, texts: Sequence[str]) -> Vectors:
        rows = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for row, text in zip(rows, texts, strict=True):
            for word in re.findall(r"\w+", text.casefold()):
                digest = hashlib.sha256(word.encode("utf-8")).digest()
                index = int.from_bytes(digest[:4], "big") % self.dimension
                row[index] += 1 if digest[4] & 1 else -1
        return _normalize(rows)

    def embed_query(self, text: str) -> Vectors:
        return np.asarray(self.embed_documents([text])[0], dtype=np.float32)


class FastembedEmbedder:
    def __init__(
        self,
        model: str,
        cache_dir: str,
        batch_size: int = 16,
        threads: int = 1,
        providers: Sequence[str] = (),
    ) -> None:
        self._providers = list(providers) or None
        self.model_name = model
        self._cache_dir = cache_dir
        self._batch_size = batch_size
        self._threads = threads
        self._model: Any = None
        self._lock = threading.Lock()

    @property
    def dimension(self) -> int:
        from fastembed import TextEmbedding

        for entry in TextEmbedding.list_supported_models():
            if entry["model"].casefold() == self.model_name.casefold():
                return int(entry["dim"])
        raise ConfigError(
            f"fastembed does not support the model '{self.model_name}'.",
            "Set ARXIV_SCALED_EMBED__MODEL to a supported model such as BAAI/bge-small-en-v1.5.",
        )

    def _load(self) -> Any:
        if self._model is None:
            from fastembed import TextEmbedding

            try:
                self._model = TextEmbedding(
                    self.model_name,
                    cache_dir=self._cache_dir,
                    threads=self._threads,
                    providers=self._providers,
                )
            except (OSError, RuntimeError, ValueError) as error:
                raise EmbeddingError(
                    f"The embedding model '{self.model_name}' did not load: {error}",
                    "Check the network connection for the first download, then try again.",
                ) from error
        return self._model

    def embed_documents(self, texts: Sequence[str]) -> Vectors:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        with self._lock:
            model = self._load()
            return _normalize(list(model.embed(list(texts), batch_size=self._batch_size)))

    def embed_query(self, text: str) -> Vectors:
        vectors = self.embed_documents([query_prefix(self.model_name) + text])
        return np.asarray(vectors[0], dtype=np.float32)


class OpenAIEmbedder:
    """Any server with an OpenAI-compatible /embeddings endpoint."""

    def __init__(
        self,
        client: httpx.Client,
        base_url: str,
        model: str,
        clock: Clock,
        api_key: str | None = None,
        batch_size: int = 16,
    ) -> None:
        self.model_name = model
        self._client = client
        self._url = f"{base_url.rstrip('/')}/embeddings"
        self._clock = clock
        self._headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._batch_size = batch_size
        self._dimension: int | None = None

    @property
    def dimension(self) -> int:
        if self._dimension is None:
            self.embed_documents(["dimension probe"])
        assert self._dimension is not None  # noqa: S101
        return self._dimension

    def _post(self, batch: list[str]) -> httpx.Response:
        payload = {"model": self.model_name, "input": batch}
        for attempt in range(1, _ATTEMPTS + 1):
            try:
                response = self._client.post(self._url, json=payload, headers=self._headers)
            except httpx.HTTPError as error:
                fault = f"The embedding server did not answer ({type(error).__name__})."
            else:
                if response.is_success:
                    return response
                fault = f"The embedding server returned HTTP {response.status_code}."
                if response.status_code != 429 and response.status_code < 500:
                    break
            if attempt < _ATTEMPTS:
                self._clock.sleep(2.0**attempt)
        raise EmbeddingError(
            fault, "Check ARXIV_SCALED_EMBED__BASE_URL, the model name, and the API key."
        )

    def _embed_batch(self, batch: list[str]) -> Vectors:
        response = self._post(batch)
        try:
            items = sorted(response.json()["data"], key=lambda item: item["index"])
            rows = np.asarray([item["embedding"] for item in items], dtype=np.float32)
        except (KeyError, TypeError, ValueError):
            rows = np.zeros(0, dtype=np.float32)
        expected = self._dimension or (rows.shape[1] if rows.ndim == 2 else 0)
        if rows.shape != (len(batch), expected) or not expected or not np.isfinite(rows).all():
            raise EmbeddingError(
                "The embedding server returned a response with a wrong form.",
                "Use a server that is compatible with the OpenAI embeddings API.",
            )
        self._dimension = expected
        return _normalize(rows)

    def embed_documents(self, texts: Sequence[str]) -> Vectors:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        size = self._batch_size
        return np.vstack(
            [self._embed_batch(list(texts[i : i + size])) for i in range(0, len(texts), size)]
        )

    def embed_query(self, text: str) -> Vectors:
        vectors = self.embed_documents([query_prefix(self.model_name) + text])
        return np.asarray(vectors[0], dtype=np.float32)

    def close(self) -> None:
        self._client.close()


class CachedEmbedder:
    """Keeps each vector in SQLite, keyed by model name and text hash."""

    def __init__(self, inner: Embedder, database: Database) -> None:
        self.inner = inner
        self._database = database
        with database.transaction() as connection:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS embedding_cache ("
                "model TEXT NOT NULL, digest TEXT NOT NULL, vector BLOB NOT NULL, "
                "PRIMARY KEY (model, digest))"
            )

    @property
    def model_name(self) -> str:
        return self.inner.model_name

    @property
    def dimension(self) -> int:
        return self.inner.dimension

    def _read(self, model: str, digest: str) -> Vectors | None:
        with self._database.read() as connection:
            row = connection.execute(
                "SELECT vector FROM embedding_cache WHERE model = ? AND digest = ?", (model, digest)
            ).fetchone()
        return None if row is None else np.frombuffer(row[0], dtype=np.float32).copy()

    def _write(self, model: str, rows: list[tuple[str, Vectors]]) -> None:
        with self._database.transaction() as connection:
            connection.executemany(
                "INSERT OR REPLACE INTO embedding_cache VALUES (?, ?, ?)",
                [(model, digest, vector.astype(np.float32).tobytes()) for digest, vector in rows],
            )

    def embed_documents(self, texts: Sequence[str]) -> Vectors:
        if not texts:
            return self.inner.embed_documents(texts)
        digests = [hashlib.sha256(text.encode("utf-8")).hexdigest() for text in texts]
        unique = dict(zip(digests, texts, strict=True))
        found = {d: v for d in unique if (v := self._read(self.model_name, d)) is not None}
        missing = [d for d in unique if d not in found]
        if missing:
            computed = self.inner.embed_documents([unique[d] for d in missing])
            found.update(zip(missing, computed, strict=True))
            self._write(self.model_name, [(d, found[d]) for d in missing])
        return np.vstack([found[d] for d in digests])

    def embed_query(self, text: str) -> Vectors:
        # A query has a model prefix, so it must not share a key with a document.
        key = f"{self.model_name}#query"
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        cached = self._read(key, digest)
        if cached is not None:
            return cached
        vector = self.inner.embed_query(text)
        self._write(key, [(digest, vector)])
        return vector

    def close(self) -> None:
        close = getattr(self.inner, "close", None)
        if close:
            close()


def _cached(container: Container, inner: Embedder) -> Embedder:
    if not container.settings.embed.cache:
        return inner
    return CachedEmbedder(inner, container.database())


def build_fastembed(container: Container) -> Embedder:
    settings = container.settings
    return _cached(
        container,
        FastembedEmbedder(
            settings.embed.model,
            str(settings.model_cache_dir),
            settings.embed.batch_size,
            settings.embed.threads,
            settings.embed.providers,
        ),
    )


def build_hashing(container: Container) -> HashingEmbedder:
    return HashingEmbedder(container.settings.embed.hashing_dimension)


def build_openai(container: Container) -> Embedder:
    embed = container.settings.embed
    return _cached(
        container,
        OpenAIEmbedder(
            httpx.Client(timeout=container.settings.llm.timeout_seconds),
            embed.base_url,
            embed.model,
            container.clock(),
            embed.api_key.get_secret_value() if embed.api_key else None,
            embed.batch_size,
        ),
    )

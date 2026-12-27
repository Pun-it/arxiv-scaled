import json

import httpx
import numpy as np
import pytest

from arxiv_scaled.core.container import Container
from arxiv_scaled.core.errors import ConfigError
from arxiv_scaled.core.registry import Registry
from arxiv_scaled.index.embedders import (
    BGE_QUERY_PREFIX,
    CachedEmbedder,
    EmbeddingError,
    FastembedEmbedder,
    HashingEmbedder,
    OpenAIEmbedder,
)


def _server(seen: list[dict], statuses: list[int] | None = None) -> httpx.Client:
    def handle(request: httpx.Request) -> httpx.Response:
        status = statuses.pop(0) if statuses else 200
        if status != 200:
            return httpx.Response(status)
        body = json.loads(request.content)
        seen.append(body | {"auth": request.headers.get("authorization")})
        # Reverse order, so the client must sort by index.
        data = [{"index": i, "embedding": [len(t), 1.0]} for i, t in enumerate(body["input"])]
        return httpx.Response(200, json={"data": data[::-1]})

    return httpx.Client(transport=httpx.MockTransport(handle))


def test_openai_embedder_batches_and_orders(fake_clock) -> None:
    seen: list[dict] = []
    embedder = OpenAIEmbedder(_server(seen), "http://fake/v1", "m", fake_clock, "k", batch_size=2)
    rows = embedder.embed_documents(["a", "bbb", "ccccc"])
    assert [len(body["input"]) for body in seen] == [2, 1]
    assert seen[0]["auth"] == "Bearer k"
    assert np.linalg.norm(rows, axis=1) == pytest.approx(1.0)
    assert rows[1][0] == pytest.approx(3 / np.sqrt(10))
    assert embedder.dimension == 2


def test_openai_embedder_retries_then_fails(fake_clock) -> None:
    seen: list[dict] = []
    ok = OpenAIEmbedder(_server(seen, [429]), "http://fake", "m", fake_clock)
    assert ok.embed_documents(["a"]).shape == (1, 2)
    bad = OpenAIEmbedder(_server(seen, [503, 503, 503]), "http://fake", "m", fake_clock)
    with pytest.raises(EmbeddingError, match="503"):
        bad.embed_documents(["a"])
    denied = OpenAIEmbedder(_server(seen, [401]), "http://fake", "m", fake_clock)
    fake_clock.slept.clear()
    with pytest.raises(EmbeddingError, match="401"):
        denied.embed_documents(["a"])
    assert fake_clock.slept == []


def test_bge_query_prefix(fake_clock) -> None:
    seen: list[dict] = []
    OpenAIEmbedder(_server(seen), "http://fake", "BAAI/bge-small-en-v1.5", fake_clock).embed_query(
        "q"
    )
    assert seen[0]["input"] == [BGE_QUERY_PREFIX + "q"]


def test_cache_embeds_each_text_once_per_model(container) -> None:
    calls: list[list[str]] = []

    class Counting(HashingEmbedder):
        def embed_documents(self, texts):
            calls.append(list(texts))
            return super().embed_documents(texts)

    cached = CachedEmbedder(Counting(16), container.database())
    first = cached.embed_documents(["a", "b", "a"])
    second = cached.embed_documents(["b", "c"])
    assert calls == [["a", "b"], ["c"]]
    assert np.array_equal(first[1], second[0])
    other = CachedEmbedder(Counting(32), container.database())
    assert other.embed_documents(["a"]).shape == (1, 32)
    cached.embed_query("a")
    cached.embed_query("a")
    assert calls[3:] == [["a"]]


def test_registry_builds_the_default_components(settings) -> None:
    built = Container(settings, Registry())
    try:
        assert isinstance(built.embedder(), CachedEmbedder)
        assert built.embedder().dimension == 384
        built.indexer()
        built.retriever()
        built.maintenance()
        built.reranker()
    finally:
        built.close()


def test_fastembed_rejects_an_unknown_model(tmp_path) -> None:
    with pytest.raises(ConfigError, match="does not support"):
        _ = FastembedEmbedder("nope/model", str(tmp_path)).dimension


@pytest.mark.network
def test_real_bge_small(tmp_path) -> None:
    embedder = FastembedEmbedder("BAAI/bge-small-en-v1.5", str(tmp_path))
    rows = embedder.embed_documents(["Attention is a mechanism.", "Bananas are yellow."])
    query = embedder.embed_query("what is attention")
    assert rows.shape == (2, 384)
    assert rows[0] @ query > rows[1] @ query

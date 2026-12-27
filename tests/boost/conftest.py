import json
import re
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from arxiv_scaled.boost.client import SmallModel
from arxiv_scaled.boost.store import BoostStore
from arxiv_scaled.boost.strategy import BoostReasoner
from arxiv_scaled.core.models import Chunk, ModelProfile, RetrievalRequest, SearchHit, UsageRecord

WEAK = ModelProfile(
    model="weak",
    json_reliability=0.5,
    passage_use=0.25,
    distraction=0.75,
    order_bias=1.0,
    context_chars=4000,
)


class ScriptedModel:
    """A fake server. `rules` map a part of the prompt to the reply of the model."""

    def __init__(self, default: str = "UNKNOWN") -> None:
        self.rules: list[tuple[str, str | Callable[[str], str]]] = []
        self.default = default
        self.requests: list[dict[str, Any]] = []
        self.logprobs: Callable[[str], dict[str, float]] | None = None

    def on(self, pattern: str, reply: str | Callable[[str], str]) -> None:
        self.rules.append((pattern, reply))

    def prompts(self) -> list[str]:
        return ["\n".join(m["content"] for m in r["messages"]) for r in self.requests]

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "weak", "digest": "abc"}]})
        body = json.loads(request.content)
        self.requests.append(body)
        prompt = "\n".join(m["content"] for m in body["messages"])
        text = self.default
        for pattern, reply in self.rules:
            if re.search(pattern, prompt, re.DOTALL):
                text = reply(prompt) if callable(reply) else reply
                break
        top = self.logprobs(prompt) if self.logprobs and body.get("logprobs") else {}
        tokens = [{"top_logprobs": [{"token": t, "logprob": p} for t, p in top.items()]}]
        if request.url.path.endswith("/chat/completions"):
            choice = {"message": {"content": text}, "logprobs": {"content": tokens if top else []}}
            return httpx.Response(200, json={"choices": [choice]})
        return httpx.Response(
            200,
            json={
                "message": {"content": text},
                "logprobs": tokens if top else [],
                "prompt_eval_count": 10,
                "eval_count": 2,
            },
        )


class Ledger:
    def __init__(self) -> None:
        self.records: list[UsageRecord] = []

    def record(self, record: UsageRecord) -> None:
        self.records.append(record)

    def summary(self, since: object = None) -> Any:
        raise AssertionError("No budget is set in these tests.")


class Retriever:
    def __init__(self) -> None:
        self.hits: dict[str, list[SearchHit]] = {}
        self.fallback: list[SearchHit] = []
        self.queries: list[str] = []

    def retrieve(self, request: RetrievalRequest) -> list[SearchHit]:
        self.queries.append(request.query)
        for part, hits in self.hits.items():
            if part in request.query:
                return hits
        return self.fallback


@pytest.fixture
def scripted() -> ScriptedModel:
    return ScriptedModel()


@pytest.fixture
def ledger() -> Ledger:
    return Ledger()


@pytest.fixture
def retriever() -> Retriever:
    return Retriever()


@pytest.fixture
def small(scripted, ledger, settings, fake_clock):
    def build(api="ollama", name="weak", server=None) -> SmallModel:
        return SmallModel(
            api,
            name,
            "http://model.test",
            None,
            settings.llm,
            ledger,
            fake_clock,
            client=httpx.Client(transport=httpx.MockTransport(server or scripted)),
        )

    return build


@pytest.fixture
def store(container) -> BoostStore:
    return BoostStore(container.database())


@pytest.fixture
def make_hit(make_paper) -> Callable[..., SearchHit]:
    def make(text: str, number: int = 1) -> SearchHit:
        paper = make_paper(f"2601.{number:05d}", title=f"Paper {number}")
        return SearchHit(chunk=Chunk.build(paper, 0, text), score=1.0)

    return make


@pytest.fixture
def reasoner(settings, small, store, retriever, fake_clock, ledger):
    def build(profile=WEAK, larger=None, **options) -> BoostReasoner:
        boost = settings.boost.model_copy(update=options)
        own = settings.model_copy(update={"boost": boost})
        if profile:
            store.save_profile(profile.model_copy(update={"digest": "abc"}))
        return BoostReasoner(own, small(), store, retriever, fake_clock, ledger, larger=larger)

    return build

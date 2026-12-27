from collections.abc import Iterator
from typing import Any

import pytest

from arxiv_scaled.core.container import Container
from arxiv_scaled.core.errors import BudgetExceededError, LLMError
from arxiv_scaled.core.models import LLMRequest, LLMResponse, Message, StreamChunk, Usage
from arxiv_scaled.core.settings import LLMSettings
from arxiv_scaled.core.telemetry import NoopTelemetry
from arxiv_scaled.llm import cache, usage
from arxiv_scaled.llm.base import ProviderError
from arxiv_scaled.llm.router import LLMRouter

REQUEST = LLMRequest(messages=(Message(role="user", content="hi"),))


class Fake:
    def __init__(self, name: str, *results: Any, cost_known: bool = True) -> None:
        self.name, self.results, self.calls = name, list(results), 0
        self.cost_known = cost_known

    def _next(self) -> Any:
        result = self.results[min(self.calls, len(self.results) - 1)]
        self.calls += 1
        return result

    def _response(self, text: str) -> LLMResponse:
        usage = Usage(input_tokens=10, cost_usd=1.0, cost_known=self.cost_known)
        return LLMResponse(text=text, provider=self.name, model="m", usage=usage)

    def complete(self, request: LLMRequest) -> LLMResponse:
        result = self._next()
        if isinstance(result, Exception):
            raise result
        return self._response(result)

    def stream(self, request: LLMRequest) -> Iterator[StreamChunk]:
        for piece in self._next():
            if isinstance(piece, Exception):
                raise piece
            yield StreamChunk(text=piece)
        yield StreamChunk(response=self._response("done"))


def busy() -> ProviderError:
    return ProviderError("busy", retryable=True)


@pytest.fixture
def make(container: Container, fake_clock):
    ledger, store = usage.build(container), cache.build(container)

    def build(*providers: Fake, **settings: Any) -> LLMRouter:
        return LLMRouter(
            [(p.name, p) for p in providers],
            LLMSettings(**settings),
            fake_clock,
            ledger,
            NoopTelemetry(),
            store,
        )

    build.ledger = ledger
    return build


def test_retryable_errors_retry_with_backoff(make, fake_clock) -> None:
    first = Fake("a", busy(), busy(), "ok")
    assert make(first).complete(REQUEST).text == "ok"
    assert fake_clock.slept == [0.5, 1.0]


def test_retry_after_wins_over_backoff(make, fake_clock) -> None:
    limited = ProviderError("429", retryable=True, retry_after=7)
    make(Fake("a", limited, "ok")).complete(REQUEST)
    assert fake_clock.slept == [7]


def test_permanent_error_goes_to_the_next_provider_at_once(make, fake_clock) -> None:
    first, second = Fake("a", ProviderError("bad key")), Fake("b", "from b")
    assert make(first, second).complete(REQUEST).provider == "b"
    assert (first.calls, fake_clock.slept) == (1, [])


def test_all_providers_down_names_each_fault(make) -> None:
    router = make(Fake("a", busy()), Fake("b", ProviderError("bad key")))
    with pytest.raises(LLMError, match=r"a: busy.*b: bad key"):
        router.complete(REQUEST)


def test_open_breaker_skips_the_provider_until_the_cooldown(make, fake_clock) -> None:
    first, second = Fake("a", busy(), busy(), busy(), "back"), Fake("b", "from b")
    router = make(first, second, cache_enabled=False)
    other = REQUEST.model_copy(update={"temperature": 0.5})
    assert router.complete(other).provider == "b"
    assert router.complete(other).provider == "b"
    assert first.calls == 3
    fake_clock.sleep(31)
    assert router.complete(other).text == "back"


def test_cache_answers_the_same_request_without_a_call(make) -> None:
    first = Fake("a", "one", "two")
    router = make(first)
    router.complete(REQUEST)
    again = router.complete(REQUEST)
    assert (again.text, again.usage.cached, again.usage.cost_usd, first.calls) == (
        "one",
        True,
        0,
        1,
    )
    assert make.ledger.summary().cached_calls == 1


def test_sampled_requests_are_not_cached(make) -> None:
    first = Fake("a", "one", "two")
    router = make(first)
    sampled = REQUEST.model_copy(update={"temperature": 1.0})
    router.complete(sampled)
    assert router.complete(sampled).text == "two"


def test_budget_stops_calls(make) -> None:
    router = make(Fake("a", "ok"), daily_budget_usd=1.0)
    router.complete(REQUEST.model_copy(update={"temperature": 1.0}))
    with pytest.raises(BudgetExceededError, match="used up"):
        router.complete(REQUEST)


def test_budget_refuses_unknown_cost(make) -> None:
    router = make(Fake("a", "ok", cost_known=False), daily_budget_usd=100)
    router.complete(REQUEST.model_copy(update={"temperature": 1.0}))
    assert make.ledger.summary().unpriced_calls == 1
    with pytest.raises(BudgetExceededError, match="no known price"):
        router.complete(REQUEST)


def test_stream_falls_back_before_the_first_text(make) -> None:
    router = make(Fake("a", [ProviderError("down")]), Fake("b", ["x", "y"]))
    assert [c.text for c in router.stream(REQUEST)] == ["x", "y", ""]


def test_stream_does_not_repeat_text_after_a_break(make) -> None:
    second = Fake("b", ["never"])
    router = make(Fake("a", ["x", busy()]), second)
    seen = []
    with pytest.raises(ProviderError):
        for chunk in router.stream(REQUEST):
            seen.append(chunk.text)
    assert (seen, second.calls) == (["x"], 0)


def test_the_container_builds_a_router_with_presets_in_order(settings) -> None:
    llm = LLMSettings(
        provider="ollama",
        fallbacks=("groq",),
        model="local",
        provider_models={"groq": "remote"},
        api_keys={"groq": "k"},
    )
    built = Container(settings.model_copy(update={"llm": llm}))
    router = built.llm()
    assert isinstance(router, LLMRouter)
    assert [name for name, _ in router._providers] == ["ollama", "groq"]
    built.close()

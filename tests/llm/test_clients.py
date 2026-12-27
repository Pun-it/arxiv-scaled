import json
import threading
import time
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import httpx
import pytest
from pydantic import BaseModel

from arxiv_scaled.core.container import Container
from arxiv_scaled.core.errors import ConfigError, LLMOutputError
from arxiv_scaled.core.models import LLMRequest, Message
from arxiv_scaled.core.settings import LLMSettings, Settings
from arxiv_scaled.llm import anthropic, openai_compatible
from arxiv_scaled.llm.base import ProviderError
from arxiv_scaled.llm.openai_compatible import OpenAICompatibleClient

REQUEST = LLMRequest(
    messages=(Message(role="system", content="rules"), Message(role="user", content="hi"))
)


def client(handler: Callable[[httpx.Request], httpx.Response], **settings: Any):
    return OpenAICompatibleClient(
        "openai",
        LLMSettings(provider="openai", model="m1", **settings),
        "https://llm.test/v1",
        "sk-secret",
        httpx.Client(transport=httpx.MockTransport(handler)),
    )


def reply(text: str) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "choices": [{"message": {"content": text}}],
            "usage": {"prompt_tokens": 1000, "completion_tokens": 500},
        },
    )


def sse(*events: Any) -> httpx.Response:
    lines = [e if isinstance(e, str) else json.dumps(e) for e in events]
    return httpx.Response(200, text="".join(f"data: {line}\n\n" for line in lines))


def test_cost_is_unknown_without_a_price() -> None:
    usage = client(lambda r: reply("ok")).complete(REQUEST).usage
    assert (usage.input_tokens, usage.cost_known) == (1000, False)


def test_cost_uses_the_price_of_the_model() -> None:
    usage = client(lambda r: reply("ok"), prices={"m1": (2.0, 4.0)}).complete(REQUEST).usage
    assert usage.cost_known
    assert usage.cost_usd == pytest.approx(0.004)


@pytest.mark.parametrize(
    ("status", "retryable"), [(429, True), (500, True), (400, False), (401, False)]
)
def test_status_decides_retry_and_hides_the_key(status: int, retryable: bool) -> None:
    llm = client(lambda r: httpx.Response(status, text="bad key sk-secret"))
    with pytest.raises(ProviderError) as caught:
        llm.complete(REQUEST)
    assert caught.value.retryable is retryable
    assert "sk-secret" not in str(caught.value)


def test_timeout_and_malformed_reply_are_retryable() -> None:
    def slow(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    for handler in (slow, lambda r: httpx.Response(200, text="<html>")):
        with pytest.raises(ProviderError) as caught:
            client(handler).complete(REQUEST)
        assert caught.value.retryable


def test_stream_joins_text_and_reports_usage() -> None:
    llm = client(
        lambda r: sse(
            {"choices": [{"delta": {"content": "Hel"}}]},
            {"choices": [{"delta": {"content": "lo"}, "finish_reason": "stop"}]},
            {"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 2}},
            "[DONE]",
        )
    )
    chunks = list(llm.stream(REQUEST))
    assert chunks[-1].response is not None
    assert (chunks[-1].response.text, chunks[-1].response.usage.output_tokens) == ("Hello", 2)


@pytest.mark.parametrize(
    "events",
    [[{"choices": [{"delta": {"content": "Hel"}}]}], ["{not json"], [{"error": "overloaded"}]],
)
def test_broken_stream_raises(events: list[Any]) -> None:
    with pytest.raises(ProviderError):
        list(client(lambda r: sse(*events)).stream(REQUEST))


class Point(BaseModel):
    x: int


def test_structured_output_gets_one_repair() -> None:
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return reply("x is 3" if len(seen) == 1 else 'Sure:\n```json\n{"x": 3}\n```')

    assert client(handler).complete_structured(REQUEST, Point).x == 3
    assert len(seen) == 2
    assert "not valid" in seen[1]["messages"][-1]["content"]


def test_structured_output_stops_after_one_repair() -> None:
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return reply('{"x": "three"}')

    with pytest.raises(LLMOutputError):
        client(handler).complete_structured(REQUEST, Point)
    assert len(calls) == 2


def test_anthropic_sends_system_apart_and_reads_the_stream(settings: Settings) -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return sse(
            {"type": "message_start", "message": {"usage": {"input_tokens": 7}}},
            {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "Yes"}},
            {"type": "message_delta", "usage": {"output_tokens": 1}},
            {"type": "message_stop"},
        )

    llm_settings = LLMSettings(provider="anthropic", model="m2", anthropic_api_key="k")
    container = Container(settings.model_copy(update={"llm": llm_settings}))
    llm = anthropic.build(container, httpx.Client(transport=httpx.MockTransport(handler)))
    response = list(llm.stream(REQUEST))[-1].response
    assert response is not None
    assert (response.text, response.usage.input_tokens, response.usage.output_tokens) == (
        "Yes",
        7,
        1,
    )
    body = json.loads(seen[0].content)
    assert body["system"] == "rules"
    assert [m["role"] for m in body["messages"]] == ["user"]
    assert seen[0].headers["x-api-key"] == "k"


def test_a_preset_never_gets_the_openai_key(settings: Settings) -> None:
    llm_settings = LLMSettings(provider="groq", model="m", openai_api_key="sk-openai")
    container = Container(settings.model_copy(update={"llm": llm_settings}))
    with pytest.raises(ConfigError, match="API_KEYS__GROQ"):
        openai_compatible.build_groq(container)


def test_a_fallback_needs_its_own_model() -> None:
    with pytest.raises(ConfigError, match="PROVIDER_MODELS__OLLAMA"):
        OpenAICompatibleClient(
            "ollama",
            LLMSettings(provider="openai", fallbacks=("ollama",), model="m"),
            "http://127.0.0.1:1/v1",
            None,
        )


class _Slow(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        time.sleep(0.6)

    def log_message(self, format: str, *args: Any) -> None:
        pass


@pytest.fixture
def slow_server() -> Iterator[str]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Slow)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}/v1"
    server.shutdown()
    server.server_close()


def test_a_real_server_that_stalls_times_out(slow_server: str) -> None:
    settings = LLMSettings(provider="ollama", model="m", timeout_seconds=0.2)
    llm = OpenAICompatibleClient("ollama", settings, slow_server, None)
    with pytest.raises(ProviderError, match="did not answer in time"):
        llm.complete(REQUEST)
    llm.close()

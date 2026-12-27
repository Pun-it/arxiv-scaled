from collections.abc import Iterator
from typing import TYPE_CHECKING, Any

import httpx

from arxiv_scaled.core.models import LLMRequest, LLMResponse, StreamChunk
from arxiv_scaled.llm.base import HttpLLMClient, missing_key, provider_key

if TYPE_CHECKING:
    from arxiv_scaled.core.container import Container

API_VERSION = "2023-06-01"


class AnthropicClient(HttpLLMClient):
    def _call(
        self, request: LLMRequest, stream: bool
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        system = "\n\n".join(m.content for m in request.messages if m.role == "system")
        body: dict[str, Any] = {
            "model": self.model_for(request),
            "max_tokens": request.max_tokens,
            "messages": [m.model_dump() for m in request.messages if m.role != "system"],
        }
        if system:
            body["system"] = system
        # Some models reject sampling parameters, so only an explicit value goes out.
        if request.temperature:
            body["temperature"] = min(request.temperature, 1.0)
        if stream:
            body["stream"] = True
        headers = {"x-api-key": self.api_key or "", "anthropic-version": API_VERSION}
        return f"{self.base_url}/v1/messages", headers, body

    def _response(self, model: str, text: str, usage: dict[str, Any]) -> LLMResponse:
        return LLMResponse(
            text=text,
            provider=self.name,
            model=model,
            usage=self.usage(model, usage.get("input_tokens"), usage.get("output_tokens")),
        )

    def complete(self, request: LLMRequest) -> LLMResponse:
        url, headers, body = self._call(request, stream=False)
        data = self.post(url, headers, body)
        try:
            text = "".join(b["text"] for b in data["content"] if b["type"] == "text")
            usage = dict(data.get("usage") or {})
        except (KeyError, TypeError, ValueError) as error:
            raise self.malformed() from error
        return self._response(body["model"], text, usage)

    def stream(self, request: LLMRequest) -> Iterator[StreamChunk]:
        url, headers, body = self._call(request, stream=True)
        parts: list[str] = []
        usage: dict[str, Any] = {}
        finished = False
        for event in self.events(url, headers, body):
            if event is None:
                continue
            try:
                kind = event["type"]
                if kind == "error":
                    raise self.broken_stream()
                if kind == "message_start":
                    usage |= event["message"].get("usage") or {}
                elif kind == "message_delta":
                    usage |= event.get("usage") or {}
                elif kind == "message_stop":
                    finished = True
                    break
                elif kind == "content_block_delta" and event["delta"]["type"] == "text_delta":
                    piece = str(event["delta"]["text"])
                    parts.append(piece)
                    yield StreamChunk(text=piece)
            except (KeyError, TypeError, AttributeError, ValueError) as error:
                raise self.malformed() from error
        if not finished:
            raise self.broken_stream()
        yield StreamChunk(response=self._response(body["model"], "".join(parts), usage))


def build(container: "Container", client: httpx.Client | None = None) -> AnthropicClient:
    settings = container.settings.llm
    key = provider_key(container, "anthropic")
    custom = settings.base_urls.get("anthropic")
    if key is None and custom is None and "anthropic_base_url" not in settings.model_fields_set:
        raise missing_key("anthropic")
    return AnthropicClient(
        "anthropic", settings, custom or settings.anthropic_base_url, key, client
    )

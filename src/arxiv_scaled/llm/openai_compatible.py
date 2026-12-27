from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, Any

import httpx

from arxiv_scaled.core.models import LLMRequest, LLMResponse, StreamChunk
from arxiv_scaled.llm.base import HttpLLMClient, missing_key, provider_key

if TYPE_CHECKING:
    from arxiv_scaled.core.container import Container

PRESETS = {
    "openai": "https://api.openai.com/v1",
    "groq": "https://api.groq.com/openai/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai",
    "openrouter": "https://openrouter.ai/api/v1",
    "ollama": "http://127.0.0.1:11434/v1",
}


class OpenAICompatibleClient(HttpLLMClient):
    def _call(
        self, request: LLMRequest, stream: bool
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        # api.openai.com replaced max_tokens. The other servers still expect it.
        limit = "max_completion_tokens" if self.name == "openai" else "max_tokens"
        body: dict[str, Any] = {
            "model": self.model_for(request),
            "messages": [m.model_dump() for m in request.messages],
            "temperature": request.temperature,
            limit: request.max_tokens,
        }
        if stream:
            body |= {"stream": True, "stream_options": {"include_usage": True}}
        headers = {"authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        return f"{self.base_url}/chat/completions", headers, body

    def _response(self, model: str, text: str, usage: Any) -> LLMResponse:
        counts = usage if isinstance(usage, dict) else {}
        return LLMResponse(
            text=text,
            provider=self.name,
            model=model,
            usage=self.usage(model, counts.get("prompt_tokens"), counts.get("completion_tokens")),
        )

    def complete(self, request: LLMRequest) -> LLMResponse:
        url, headers, body = self._call(request, stream=False)
        data = self.post(url, headers, body)
        try:
            text = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as error:
            raise self.malformed() from error
        if not isinstance(text, str):
            raise self.malformed()
        return self._response(body["model"], text, data.get("usage"))

    def stream(self, request: LLMRequest) -> Iterator[StreamChunk]:
        url, headers, body = self._call(request, stream=True)
        parts: list[str] = []
        usage: Any = None
        finished = False
        for event in self.events(url, headers, body):
            if event is None:
                finished = True
                break
            if "error" in event:
                raise self.broken_stream()
            usage = event.get("usage") or usage
            try:
                choices = event.get("choices") or []
                piece = (choices[0].get("delta") or {}).get("content") if choices else None
                finished = finished or bool(choices and choices[0].get("finish_reason"))
            except (AttributeError, IndexError, KeyError, TypeError) as error:
                raise self.malformed() from error
            if isinstance(piece, str) and piece:
                parts.append(piece)
                yield StreamChunk(text=piece)
        if not finished:
            raise self.broken_stream()
        yield StreamChunk(response=self._response(body["model"], "".join(parts), usage))


def _builder(name: str) -> Callable[["Container"], OpenAICompatibleClient]:
    def build(container: "Container", client: httpx.Client | None = None) -> OpenAICompatibleClient:
        settings = container.settings.llm
        custom = settings.base_urls.get(name)
        if custom is None and name == "openai" and "openai_base_url" in settings.model_fields_set:
            custom = settings.openai_base_url
        key = provider_key(container, name)
        # A local server or a custom endpoint can work without a key.
        if key is None and name != "ollama" and custom is None:
            raise missing_key(name)
        return OpenAICompatibleClient(name, settings, custom or PRESETS[name], key, client)

    return build


build = _builder("openai")
build_groq = _builder("groq")
build_gemini = _builder("gemini")
build_openrouter = _builder("openrouter")
build_ollama = _builder("ollama")

"""One small model over the Ollama or OpenAI wire format, with constrained output."""

from dataclasses import dataclass, field
from typing import Any

import httpx

from arxiv_scaled.core.models import LLMTask, UsageRecord
from arxiv_scaled.core.ports import Clock, UsageLedger
from arxiv_scaled.core.settings import LLMSettings
from arxiv_scaled.llm.base import HttpLLMClient, ProviderError


@dataclass(frozen=True)
class Reply:
    text: str
    # Log probability of each likely first token. Empty when the server gives none.
    logprobs: dict[str, float] = field(default_factory=dict)
    cost_usd: float = 0.0
    cost_known: bool = True


class SmallModel(HttpLLMClient):
    def __init__(
        self,
        api: str,
        model: str,
        base_url: str,
        api_key: str | None,
        settings: LLMSettings,
        ledger: UsageLedger,
        clock: Clock,
        context_tokens: int = 4096,
        timeout_seconds: float = 120.0,
        client: httpx.Client | None = None,
    ) -> None:
        name = "ollama" if api == "ollama" else "openai-compatible"
        own = settings.model_copy(
            update={"provider": "none", "task_models": {}, "provider_models": {name: model}}
        )
        client = client or httpx.Client(timeout=timeout_seconds)
        super().__init__(name, own, base_url, api_key, client)
        self.api = api
        self.model = model
        self.context_tokens = context_tokens
        self._ledger = ledger
        self._clock = clock

    def digest(self) -> str:
        if self.api != "ollama":
            return ""
        with self._transport_errors():
            response = self._http.get(f"{self.base_url}/api/tags")
        if response.status_code != 200:
            raise self._status_error(response)
        wanted = {self.model, f"{self.model}:latest"}
        try:
            models = response.json()["models"]
            return next((str(m["digest"]) for m in models if m["name"] in wanted), "")
        except (ValueError, KeyError, TypeError) as error:
            raise self.malformed() from error

    def _body(
        self,
        messages: list[dict[str, str]],
        max_tokens: int,
        temperature: float,
        schema: dict[str, Any] | None,
        top_logprobs: int,
    ) -> tuple[str, dict[str, Any]]:
        body: dict[str, Any] = {"model": self.model, "messages": messages}
        if top_logprobs:
            body |= {"logprobs": True, "top_logprobs": top_logprobs}
        if self.api == "ollama":
            body |= {
                "stream": False,
                "think": False,
                "options": {
                    "temperature": temperature,
                    "num_predict": max_tokens,
                    "num_ctx": self.context_tokens,
                },
            }
            if schema:
                body["format"] = schema
            return f"{self.base_url}/api/chat", body
        body |= {"temperature": temperature, "max_tokens": max_tokens}
        if schema:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "reply", "schema": schema, "strict": True},
            }
        return f"{self.base_url}/chat/completions", body

    def generate(
        self,
        system: str,
        user: str,
        *,
        max_tokens: int = 200,
        temperature: float = 0.0,
        schema: dict[str, Any] | None = None,
        top_logprobs: int = 0,
    ) -> Reply:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        url, body = self._body(messages, max_tokens, temperature, schema, top_logprobs)
        headers = {"authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        try:
            data = self.post(url, headers, body)
        except ProviderError as error:
            if not error.retryable:
                raise
            self._clock.sleep(min(error.retry_after or 1.0, 30.0))
            data = self.post(url, headers, body)
        try:
            if self.api == "ollama":
                text = data["message"]["content"]
                tokens = data.get("logprobs") or []
                counts = data.get("prompt_eval_count"), data.get("eval_count")
            else:
                choice = data["choices"][0]
                text = choice["message"]["content"]
                tokens = (choice.get("logprobs") or {}).get("content") or []
                usage = data.get("usage") or {}
                counts = usage.get("prompt_tokens"), usage.get("completion_tokens")
            top = tokens[0]["top_logprobs"] if tokens else []
            logprobs = {str(t["token"]): float(t["logprob"]) for t in top}
        except (KeyError, IndexError, TypeError, ValueError, AttributeError) as error:
            raise self.malformed() from error
        if not isinstance(text, str):
            raise self.malformed()
        usage_record = self.usage(self.model, *counts)
        self._ledger.record(
            UsageRecord(
                at=self._clock.now(),
                provider=self.name,
                model=self.model,
                task=LLMTask.ANSWER,
                usage=usage_record,
            )
        )
        return Reply(text.strip(), logprobs, usage_record.cost_usd, usage_record.cost_known)

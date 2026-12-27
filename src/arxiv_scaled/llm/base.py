import json
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

import httpx

from arxiv_scaled.core.errors import ConfigError, LLMError
from arxiv_scaled.core.models import LLMRequest, LLMResponse, StreamChunk, Usage
from arxiv_scaled.core.ports import SchemaT
from arxiv_scaled.core.settings import LLMSettings
from arxiv_scaled.llm.structured import complete_structured

if TYPE_CHECKING:
    from arxiv_scaled.core.container import Container

_RETRYABLE_STATUS = {408, 409, 425, 429}


class ProviderError(LLMError):
    def __init__(
        self,
        fault: str,
        action: str = "Try again later, or configure another provider.",
        retryable: bool = False,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(fault, action)
        self.retryable = retryable
        self.retry_after = retry_after


def primary_provider(settings: LLMSettings) -> str | None:
    configured = settings.configured_providers()
    return configured[0] if configured else None


class HttpLLMClient:
    """One provider over HTTP. The router adds retry, fallback, cache, and usage records."""

    def __init__(
        self,
        name: str,
        settings: LLMSettings,
        base_url: str,
        api_key: str | None,
        client: httpx.Client | None = None,
    ) -> None:
        self.name = name
        self.settings = settings
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self._http = client or httpx.Client(timeout=settings.timeout_seconds)
        self.is_primary = primary_provider(settings) in (name, None)
        if self.model_for(None) is None:
            raise ConfigError(
                f"No model is set for the LLM provider '{name}'.",
                "Set ARXIV_SCALED_LLM__MODEL, or "
                f"ARXIV_SCALED_LLM__PROVIDER_MODELS__{name.upper()}.",
            )

    def model_for(self, request: LLMRequest | None) -> str | None:
        settings = self.settings
        if request and self.is_primary and request.task.value in settings.task_models:
            return settings.task_models[request.task.value]
        return settings.provider_models.get(self.name) or (
            settings.model if self.is_primary else None
        )

    def usage(self, model: str, input_tokens: int | None, output_tokens: int | None) -> Usage:
        settings = self.settings
        price = settings.prices.get(model)
        global_set = {"input_usd_per_mtok", "output_usd_per_mtok"} <= settings.model_fields_set
        if price is None and self.is_primary and global_set:
            price = (settings.input_usd_per_mtok, settings.output_usd_per_mtok)
        if price is None and self.name == "ollama":
            price = (0.0, 0.0)
        counted = input_tokens is not None and output_tokens is not None
        cost = 0.0
        if price is not None and counted:
            cost = ((input_tokens or 0) * price[0] + (output_tokens or 0) * price[1]) / 1_000_000
        return Usage(
            input_tokens=input_tokens or 0,
            output_tokens=output_tokens or 0,
            cost_usd=cost,
            cost_known=price is not None and counted,
        )

    def _status_error(self, response: httpx.Response) -> ProviderError:
        status = response.status_code
        fault = f"The LLM provider '{self.name}' answered with HTTP {status}."
        if status in (401, 403):
            return ProviderError(fault, f"Check the API key for '{self.name}'.")
        body = response.text.replace(self.api_key, "***") if self.api_key else response.text
        detail = body[:200]
        try:
            retry_after = float(response.headers.get("retry-after", ""))
        except ValueError:
            retry_after = None
        retryable = status in _RETRYABLE_STATUS or status >= 500
        action = (
            "Try again later, or configure another provider."
            if retryable
            else "Check the model name and the base URL."
        )
        return ProviderError(f"{fault} {detail}".strip(), action, retryable, retry_after)

    @contextmanager
    def _transport_errors(self) -> Iterator[None]:
        try:
            yield
        except httpx.TimeoutException as error:
            raise ProviderError(
                f"The LLM provider '{self.name}' did not answer in time.", retryable=True
            ) from error
        except httpx.TransportError as error:
            raise ProviderError(
                f"The connection to the LLM provider '{self.name}' failed.",
                "Check the network and the base URL.",
                retryable=True,
            ) from error

    def malformed(self) -> ProviderError:
        return ProviderError(
            f"The LLM provider '{self.name}' sent a reply that cannot be read.", retryable=True
        )

    def post(self, url: str, headers: dict[str, str], body: dict[str, Any]) -> dict[str, Any]:
        with self._transport_errors():
            response = self._http.post(url, headers=headers, json=body)
        if response.status_code != 200:
            raise self._status_error(response)
        try:
            data = response.json()
        except ValueError as error:
            raise self.malformed() from error
        if not isinstance(data, dict):
            raise self.malformed()
        return data

    # Yields the JSON object of each server-sent "data:" line, and None for "[DONE]".
    def events(
        self, url: str, headers: dict[str, str], body: dict[str, Any]
    ) -> Iterator[dict[str, Any] | None]:
        with (
            self._transport_errors(),
            self._http.stream("POST", url, headers=headers, json=body) as response,
        ):
            if response.status_code != 200:
                response.read()
                raise self._status_error(response)
            for line in response.iter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    yield None
                    continue
                try:
                    event = json.loads(data)
                except ValueError as error:
                    raise self.malformed() from error
                if not isinstance(event, dict):
                    raise self.malformed()
                yield event

    def broken_stream(self) -> ProviderError:
        return ProviderError(
            f"The stream from the LLM provider '{self.name}' stopped before the end.",
            retryable=True,
        )

    def complete(self, request: LLMRequest) -> LLMResponse:
        raise NotImplementedError

    def stream(self, request: LLMRequest) -> Iterator[StreamChunk]:
        raise NotImplementedError

    def complete_structured(self, request: LLMRequest, schema: type[SchemaT]) -> SchemaT:
        def complete(inner: LLMRequest, accept: Callable[[str], bool]) -> str:
            return self.complete(inner).text

        return complete_structured(complete, request, schema)

    def close(self) -> None:
        self._http.close()


def provider_key(container: "Container", name: str) -> str | None:
    settings = container.settings.llm
    secret = settings.api_keys.get(name)
    # The two dedicated settings never go to another provider.
    if secret is None and name == "openai":
        secret = settings.openai_api_key
    if secret is None and name == "anthropic":
        secret = settings.anthropic_api_key
    return secret.get_secret_value() if secret and secret.get_secret_value() else None


def missing_key(name: str) -> ConfigError:
    return ConfigError(
        f"No API key is set for the LLM provider '{name}'.",
        f"Set ARXIV_SCALED_LLM__API_KEYS__{name.upper()}.",
    )

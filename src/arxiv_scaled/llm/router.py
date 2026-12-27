import hashlib
import json
import logging
import threading
from collections.abc import Callable, Iterator, Sequence
from typing import TYPE_CHECKING

from arxiv_scaled.core.errors import BudgetExceededError, ConfigError, LLMError
from arxiv_scaled.core.models import (
    LLMRequest,
    LLMResponse,
    StreamChunk,
    Usage,
    UsageRecord,
)
from arxiv_scaled.core.ports import Cache, Clock, LLMClient, SchemaT, Telemetry, UsageLedger
from arxiv_scaled.core.settings import LLMSettings
from arxiv_scaled.llm.base import ProviderError
from arxiv_scaled.llm.structured import complete_structured

if TYPE_CHECKING:
    from arxiv_scaled.core.container import Container

_LOG = logging.getLogger(__name__)

BREAKER_FAILURES = 3
BREAKER_COOLDOWN_SECONDS = 30.0
MAX_BACKOFF_SECONDS = 30.0


class CircuitBreaker:
    def __init__(self, clock: Clock) -> None:
        self._clock = clock
        self._failures = 0
        self._open_until = 0.0
        self._lock = threading.Lock()

    def allows(self) -> bool:
        with self._lock:
            return self._clock.monotonic() >= self._open_until

    def record(self, ok: bool) -> None:
        with self._lock:
            self._failures = 0 if ok else self._failures + 1
            if self._failures >= BREAKER_FAILURES:
                # One more failure after the cooldown opens it again.
                self._open_until = self._clock.monotonic() + BREAKER_COOLDOWN_SECONDS


class LLMRouter:
    def __init__(
        self,
        providers: Sequence[tuple[str, LLMClient]],
        settings: LLMSettings,
        clock: Clock,
        ledger: UsageLedger,
        telemetry: Telemetry,
        cache: Cache | None = None,
    ) -> None:
        self._providers = tuple(providers)
        self._settings = settings
        self._clock = clock
        self._ledger = ledger
        self._telemetry = telemetry
        self._cache = cache
        self._breakers = {name: CircuitBreaker(clock) for name, _ in self._providers}

    def _key(self, request: LLMRequest) -> str | None:
        if self._cache is None or request.temperature > 0:
            return None
        settings = self._settings
        identity = [
            [name for name, _ in self._providers],
            settings.model,
            settings.provider_models,
            settings.task_models,
            settings.base_urls,
            settings.openai_base_url,
            request.model_dump(mode="json"),
        ]
        return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()

    def _cached(self, key: str | None, request: LLMRequest) -> LLMResponse | None:
        value = self._cache.get(key) if self._cache and key else None
        if value is None:
            return None
        stored = LLMResponse.model_validate_json(value)
        response = stored.model_copy(update={"usage": Usage(cached=True)})
        self._record(request, response)
        return response

    def _store(self, key: str | None, response: LLMResponse) -> None:
        if self._cache and key:
            self._cache.set(key, response.model_dump_json(), self._settings.cache_ttl_seconds)

    def _record(self, request: LLMRequest, response: LLMResponse) -> None:
        self._ledger.record(
            UsageRecord(
                at=self._clock.now(),
                provider=response.provider,
                model=response.model,
                task=request.task,
                usage=response.usage,
            )
        )
        usage, provider = response.usage, response.provider
        self._telemetry.count("llm_calls_total", provider=provider)
        self._telemetry.count("llm_tokens_total", usage.input_tokens, provider=provider)
        self._telemetry.count("llm_tokens_total", usage.output_tokens, provider=provider)
        self._telemetry.count("llm_cost_usd_total", usage.cost_usd, provider=provider)

    def _check_budget(self) -> None:
        budget = self._settings.daily_budget_usd
        if budget is None:
            return
        midnight = self._clock.now().replace(hour=0, minute=0, second=0, microsecond=0)
        spent = self._ledger.summary(midnight)
        if spent.unpriced_calls:
            raise BudgetExceededError(
                "A daily budget is set, but some calls of today have no known price.",
                "Set ARXIV_SCALED_LLM__PRICES for each model, or remove the daily budget.",
            )
        if spent.cost_usd >= budget:
            raise BudgetExceededError(
                f"The daily LLM budget of {budget} USD is used up.",
                "Wait until tomorrow (UTC), or raise ARXIV_SCALED_LLM__DAILY_BUDGET_USD.",
            )

    def _backoff(self, attempt: int, error: ProviderError) -> None:
        delay = error.retry_after if error.retry_after is not None else 0.5 * 2**attempt
        self._clock.sleep(min(max(delay, 0.0), MAX_BACKOFF_SECONDS))

    def _paused(self, name: str, failures: list[str]) -> bool:
        if self._breakers[name].allows():
            return False
        failures.append(f"{name}: paused after repeated failures.")
        return True

    # Returns True when the same provider gets one more try.
    def _retry(self, name: str, attempt: int, error: LLMError, failures: list[str]) -> bool:
        self._breakers[name].record(ok=False)
        self._telemetry.count("llm_errors_total", provider=name)
        _LOG.warning("LLM call failed: %s", error.fault)
        failures.append(f"{name}: {error.fault}")
        if not (isinstance(error, ProviderError) and error.retryable):
            return False
        if attempt >= self._settings.max_retries or not self._breakers[name].allows():
            return False
        delay = error.retry_after if error.retry_after is not None else 0.5 * 2**attempt
        self._clock.sleep(min(max(delay, 0.0), MAX_BACKOFF_SECONDS))
        return True

    def _all_failed(self, failures: list[str]) -> ProviderError:
        reasons = " ".join(dict.fromkeys(failures))
        return ProviderError(
            f"No LLM provider could answer. {reasons}",
            "Check the keys and the network, or set ARXIV_SCALED_LLM__PROVIDER=none.",
        )

    def _complete(self, request: LLMRequest, accept: Callable[[str], bool]) -> LLMResponse:
        key = self._key(request)
        if (hit := self._cached(key, request)) is not None:
            return hit
        self._check_budget()
        failures: list[str] = []
        for name, provider in self._providers:
            for attempt in range(self._settings.max_retries + 1):
                if self._paused(name, failures):
                    break
                try:
                    response = provider.complete(request)
                except LLMError as error:
                    if self._retry(name, attempt, error, failures):
                        continue
                    break
                self._breakers[name].record(ok=True)
                self._record(request, response)
                if accept(response.text):
                    self._store(key, response)
                return response
        raise self._all_failed(failures)

    def complete(self, request: LLMRequest) -> LLMResponse:
        return self._complete(request, lambda text: True)

    def complete_structured(self, request: LLMRequest, schema: type[SchemaT]) -> SchemaT:
        def complete(inner: LLMRequest, accept: Callable[[str], bool]) -> str:
            return self._complete(inner, accept).text

        return complete_structured(complete, request, schema)

    def stream(self, request: LLMRequest) -> Iterator[StreamChunk]:
        key = self._key(request)
        if (hit := self._cached(key, request)) is not None:
            yield StreamChunk(text=hit.text)
            yield StreamChunk(response=hit)
            return
        self._check_budget()
        failures: list[str] = []
        for name, provider in self._providers:
            for attempt in range(self._settings.max_retries + 1):
                if self._paused(name, failures):
                    break
                sent = False
                try:
                    for chunk in provider.stream(request):
                        if chunk.response is not None:
                            self._breakers[name].record(ok=True)
                            self._record(request, chunk.response)
                            self._store(key, chunk.response)
                        sent = True
                        yield chunk
                    return
                except LLMError as error:
                    # The reader has a part of the text, so a second try would repeat it.
                    if sent:
                        self._breakers[name].record(ok=False)
                        raise
                    if not self._retry(name, attempt, error, failures):
                        break
        raise self._all_failed(failures)

    def close(self) -> None:
        for _, provider in self._providers:
            close = getattr(provider, "close", None)
            if callable(close):
                close()


def build(container: "Container") -> LLMRouter:
    settings = container.settings.llm
    names = settings.configured_providers()
    if not names:
        raise ConfigError(
            "No LLM provider is configured.",
            "Set ARXIV_SCALED_LLM__PROVIDER and the key for that provider.",
        )
    return LLMRouter(
        [(name, container.registry.create("llm", name, container)) for name in names],
        settings,
        container.clock(),
        container.usage(),
        container.telemetry(),
        container.cache() if settings.cache_enabled else None,
    )

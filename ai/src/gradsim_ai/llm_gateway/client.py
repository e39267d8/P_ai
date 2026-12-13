"""Core LLMClient protocol and gateway-managed retry execution."""

import time
from collections.abc import Callable, Mapping
from typing import Final, Protocol

from gradsim_ai.contracts.errors import ErrorCode, UpstreamError
from gradsim_ai.llm_gateway.types import ChatMessage, LLMRequest, LLMResult

MIN_RETRY_BUDGET_S: Final[float] = 0.5
DEFAULT_RATE_LIMIT_BACKOFF_S: Final[float] = 1.0


class LLMClient(Protocol):
    """Unified provider-agnostic completion interface consumed by gateway adapters."""

    def complete(self, request: LLMRequest) -> LLMResult:
        """Execute one completion request and return a normalized LLMResult."""
        ...


class RouteCompleter(Protocol):
    """Route-level completion protocol injected into pipeline modules."""

    def model_for_route(self, route_name: str) -> str:
        """Return configured model name for ``route_name`` (or 'unknown' if absent)."""
        ...

    def prefill_probability_for_route(self, route_name: str) -> float:
        """Return configured prefill trigger probability in [0.0, 1.0] for ``route_name``."""
        ...

    def bubble_count_weights_for_route(self, route_name: str) -> dict[str, float] | None:
        """Return optional target bubble count probability weights for ``route_name``."""
        ...

    def complete_for_route(
        self,
        route_name: str,
        messages: list[ChatMessage],
        *,
        prefill: str | None = None,
        extra_body: Mapping[str, object] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        deadline_monotonic: float | None = None,
    ) -> LLMResult:
        """Execute a routed completion with retry and cost estimation."""
        ...


def complete_with_retry(
    client: LLMClient,
    request: LLMRequest,
    *,
    max_retries: int,
    deadline_monotonic: float | None = None,
    rate_limit_backoff_s: float = DEFAULT_RATE_LIMIT_BACKOFF_S,
    sleep_fn: Callable[[float], None] = time.sleep,
    clock_fn: Callable[[], float] = time.monotonic,
) -> LLMResult:
    """Invoke ``client.complete`` with unified retry, 429 backoff, and turn-deadline budget.

    Non-retryable errors (``ProviderConfigError``, ``ProviderContentBlocked``,
    ``InvariantError``, etc.) propagate immediately without retrying.
    """
    if max_retries < 0:
        raise ValueError(f"max_retries must be >= 0, got {max_retries}")

    started = clock_fn()
    attempt = 0
    while True:
        effective_request = request
        if deadline_monotonic is not None:
            remaining_s = deadline_monotonic - clock_fn()
            if remaining_s <= 0.1:
                raise UpstreamError(
                    ErrorCode.AI_TIMEOUT,
                    "Turn total timeout budget exhausted before LLM attempt",
                )
            effective_request = request.model_copy(
                update={"timeout_s": min(request.timeout_s, remaining_s)}
            )

        try:
            result = client.complete(effective_request)
            elapsed_ms = int((clock_fn() - started) * 1000)
            return result.model_copy(
                update={
                    "retries": attempt,
                    "latency_ms": max(result.latency_ms, elapsed_ms),
                }
            )
        except UpstreamError as exc:
            if attempt >= max_retries:
                raise
            is_rate_limit = bool(exc.details and exc.details.get("status_code") == 429)
            backoff_needed = rate_limit_backoff_s if is_rate_limit else 0.0
            if deadline_monotonic is not None:
                remaining_s = deadline_monotonic - clock_fn()
                if remaining_s < backoff_needed + MIN_RETRY_BUDGET_S:
                    raise
            if backoff_needed > 0.0:
                sleep_fn(backoff_needed)
            attempt += 1

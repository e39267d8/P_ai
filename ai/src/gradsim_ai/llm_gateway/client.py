"""Core LLMClient protocol and gateway-managed retry execution."""

import time
from collections.abc import Mapping
from typing import Protocol

from gradsim_ai.contracts.errors import UpstreamError
from gradsim_ai.llm_gateway.types import ChatMessage, LLMRequest, LLMResult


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

    def complete_for_route(
        self,
        route_name: str,
        messages: list[ChatMessage],
        *,
        prefill: str | None = None,
        extra_body: Mapping[str, object] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResult:
        """Execute a routed completion with retry and cost estimation."""
        ...


def complete_with_retry(
    client: LLMClient,
    request: LLMRequest,
    *,
    max_retries: int,
) -> LLMResult:
    """Invoke ``client.complete`` with unified retry control for retryable UpstreamErrors.

    Non-retryable errors (``ProviderConfigError``, ``ProviderContentBlocked``,
    ``InvariantError``, etc.) propagate immediately without retrying.
    """
    if max_retries < 0:
        raise ValueError(f"max_retries must be >= 0, got {max_retries}")

    started = time.perf_counter()
    attempt = 0
    while True:
        try:
            result = client.complete(request)
            elapsed_ms = int((time.perf_counter() - started) * 1000)
            return result.model_copy(
                update={
                    "retries": attempt,
                    "latency_ms": max(result.latency_ms, elapsed_ms),
                }
            )
        except UpstreamError:
            if attempt >= max_retries:
                raise
            attempt += 1

"""Core LLMClient protocol and gateway-managed retry execution."""

import time
from typing import Protocol

from gradsim_ai.contracts.errors import UpstreamError
from gradsim_ai.llm_gateway.types import LLMRequest, LLMResult


class LLMClient(Protocol):
    """Unified provider-agnostic completion interface consumed by pipeline modules."""

    def complete(self, request: LLMRequest) -> LLMResult:
        """Execute one completion request and return a normalized LLMResult."""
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

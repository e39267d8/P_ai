"""Deterministic offline MockLLMClient for unit, integration, and CI tests."""

import logging
from collections import deque
from collections.abc import Sequence

from gradsim_ai.contracts.errors import InvariantError
from gradsim_ai.llm_gateway.types import LLMRequest, LLMResult, PrefillMode, TokenUsage

logger = logging.getLogger(__name__)

MockStep = LLMResult | Exception | str


class MockLLMClient:
    """Offline ``LLMClient`` implementation for deterministic testing.

    Supports scripted responses or exceptions (to simulate timeouts, 5xx,
    ``ProviderConfigError``, ``ProviderContentBlocked``, etc.) and preserves the
    full-text prefill contract: when ``prefill_mode != "none"`` and ``request.prefill``
    is set, ``LLMResult.text`` equals ``request.prefill + continuation``.
    """

    def __init__(
        self,
        steps: Sequence[MockStep] = (),
        *,
        default_text: str | None = None,
        prefill_mode: PrefillMode = "deepseek_prefix",
        default_usage: TokenUsage | None = None,
    ) -> None:
        self._steps: deque[MockStep] = deque(steps)
        self._default_text = default_text
        self._prefill_mode: PrefillMode = prefill_mode
        self._default_usage = default_usage or TokenUsage(tokens_in=120, tokens_out=40)
        self.calls: list[LLMRequest] = []

    def complete(self, request: LLMRequest) -> LLMResult:
        """Consume the next scripted step or return ``default_text``."""
        self.calls.append(request)

        step: MockStep
        if self._steps:
            step = self._steps.popleft()
        elif self._default_text is not None:
            step = self._default_text
        else:
            raise InvariantError("MockLLMClient ran out of scripted steps")

        if isinstance(step, Exception):
            raise step

        prefill_applied = False
        prefix = ""
        if request.prefill is not None:
            if self._prefill_mode == "none":
                logger.warning(
                    "Prefill requested for model=%s but provider prefill_mode is 'none'; "
                    "ignoring prefill.",
                    request.model,
                )
            else:
                prefill_applied = True
                prefix = request.prefill

        if isinstance(step, LLMResult):
            full_text = step.text
            if prefill_applied and not full_text.startswith(prefix):
                full_text = prefix + full_text
            return step.model_copy(
                update={
                    "text": full_text,
                    "prefill_applied": prefill_applied or step.prefill_applied,
                }
            )

        return LLMResult(
            text=f"{prefix}{step}" if prefill_applied else step,
            model=request.model,
            usage=self._default_usage.model_copy(),
            cost_estimate=0.0,
            latency_ms=1,
            retries=0,
            prefill_applied=prefill_applied,
        )

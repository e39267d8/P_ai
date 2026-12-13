"""OpenAI-compatible provider adapter with configurable prefill and error mapping."""

import logging
import time
from collections.abc import Mapping
from typing import Protocol, cast

import openai
from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam

from gradsim_ai.contracts.errors import (
    ErrorCode,
    InvariantError,
    ProviderConfigError,
    ProviderContentBlocked,
    UpstreamError,
)
from gradsim_ai.llm_gateway.types import LLMRequest, LLMResult, ProviderConfig, TokenUsage

logger = logging.getLogger(__name__)


class _CompletionsAPI(Protocol):
    def create(self, **kwargs: object) -> object: ...


class _ChatAPI(Protocol):
    @property
    def completions(self) -> _CompletionsAPI: ...


class _OpenAISDKLike(Protocol):
    @property
    def chat(self) -> _ChatAPI: ...


def _extract_provider_error_code(exc: openai.APIStatusError) -> str | None:
    """Safely extract provider-specific error code from an OpenAI APIStatusError."""
    direct_code = getattr(exc, "code", None)
    if isinstance(direct_code, str) and direct_code:
        return direct_code

    body: object = getattr(exc, "body", None)
    if isinstance(body, Mapping):
        body_code = body.get("code")
        if isinstance(body_code, str) and body_code:
            return body_code
        nested = body.get("error")
        if isinstance(nested, Mapping):
            nested_code = nested.get("code")
            if isinstance(nested_code, str) and nested_code:
                return nested_code
    return None


def _extract_usage(raw_response: object) -> TokenUsage:
    """Normalize token usage across OpenAI, DeepSeek, and DashScope responses."""
    raw_usage = getattr(raw_response, "usage", None)
    if raw_usage is None:
        return TokenUsage()

    tokens_in = int(getattr(raw_usage, "prompt_tokens", 0) or 0)
    tokens_out = int(getattr(raw_usage, "completion_tokens", 0) or 0)

    cached_tokens = 0
    prompt_details = getattr(raw_usage, "prompt_tokens_details", None)
    if prompt_details is not None:
        cached_val = getattr(prompt_details, "cached_tokens", None)
        if isinstance(cached_val, int) and cached_val >= 0:
            cached_tokens = cached_val
    if cached_tokens == 0:
        deepseek_cached = getattr(raw_usage, "prompt_cache_hit_tokens", None)
        if isinstance(deepseek_cached, int) and deepseek_cached >= 0:
            cached_tokens = deepseek_cached

    return TokenUsage(
        tokens_in=max(tokens_in, 0),
        tokens_out=max(tokens_out, 0),
        tokens_cached=max(cached_tokens, 0),
    )


def _extract_content(raw_response: object) -> str:
    choices = getattr(raw_response, "choices", None)
    if not choices or not isinstance(choices, list):
        raise InvariantError("Upstream LLM returned empty choices")
    first_choice = choices[0]
    finish_reason = getattr(first_choice, "finish_reason", None)
    if isinstance(finish_reason, str) and finish_reason.casefold() == "content_filter":
        raise ProviderContentBlocked(
            "Upstream provider filtered model output (finish_reason=content_filter)",
            provider_code="content_filter",
        )
    message = getattr(first_choice, "message", None)
    content = getattr(message, "content", None)
    if not isinstance(content, str):
        raise InvariantError("Upstream LLM returned non-text or empty message content")
    return content


def _matches_provider_code(provider_code: str | None, configured_codes: list[str]) -> bool:
    if provider_code is None:
        return False
    normalized = provider_code.casefold()
    return any(code.casefold() == normalized for code in configured_codes)


def _map_status_error(exc: openai.APIStatusError, config: ProviderConfig) -> Exception:
    status_code = exc.status_code
    provider_code = _extract_provider_error_code(exc)

    if status_code >= 500:
        return UpstreamError(
            ErrorCode.AI_UPSTREAM_ERROR,
            f"Upstream LLM returned HTTP {status_code}",
            details={"status_code": status_code, "provider_code": provider_code},
        )

    if status_code in (401, 402, 403) or _matches_provider_code(
        provider_code,
        config.insufficient_balance_codes,
    ):
        return ProviderConfigError(
            f"Upstream provider authentication or balance error (HTTP {status_code})",
            details={"status_code": status_code, "provider_code": provider_code},
        )

    if _matches_provider_code(provider_code, config.content_block_codes):
        return ProviderContentBlocked(
            f"Upstream provider blocked request due to content moderation ({provider_code})",
            provider_code=provider_code,
        )

    logger.warning(
        "Unrecognized upstream 4xx error: status_code=%s provider_code=%s",
        status_code,
        provider_code,
    )
    return InvariantError(
        f"Upstream provider rejected request with HTTP {status_code}",
        details={"status_code": status_code, "provider_code": provider_code},
    )


class OpenAICompatibleClient:
    """OpenAI-compatible ``LLMClient`` implementation.

    SDK retries are forced to ``0`` so ``llm_gateway`` controls retry count, latency,
    and cost accounting uniformly across real and mock clients.
    """

    def __init__(
        self,
        provider_config: ProviderConfig,
        *,
        api_key: str,
        sdk_client: _OpenAISDKLike | None = None,
    ) -> None:
        if provider_config.kind != "openai_compatible":
            raise ProviderConfigError(
                f"OpenAICompatibleClient requires kind='openai_compatible', "
                f"got {provider_config.kind!r}"
            )
        if not api_key:
            raise ProviderConfigError("Missing API key for openai_compatible provider")

        self._config = provider_config
        self._sdk: _OpenAISDKLike = sdk_client or cast(
            _OpenAISDKLike,
            OpenAI(
                api_key=api_key,
                base_url=provider_config.base_url,
                max_retries=0,
            ),
        )

    def _build_messages(self, request: LLMRequest) -> tuple[list[dict[str, object]], bool]:
        payload_messages: list[dict[str, object]] = [
            {"role": msg.role, "content": msg.content} for msg in request.messages
        ]
        if request.prefill is None:
            return payload_messages, False

        mode = self._config.prefill_mode
        if mode == "deepseek_prefix":
            payload_messages.append(
                {"role": "assistant", "content": request.prefill, "prefix": True}
            )
            return payload_messages, True

        if mode == "dashscope_partial":
            payload_messages.append(
                {"role": "assistant", "content": request.prefill, "partial": True}
            )
            return payload_messages, True

        logger.warning(
            "Prefill requested for model=%s but provider prefill_mode is 'none'; ignoring prefill.",
            request.model,
        )
        return payload_messages, False

    def complete(self, request: LLMRequest) -> LLMResult:
        """Send one completion request and normalize output and provider exceptions."""
        payload_messages, prefill_applied = self._build_messages(request)
        create_kwargs: dict[str, object] = {
            "model": request.model,
            "messages": cast(list[ChatCompletionMessageParam], payload_messages),
            "temperature": request.temperature,
            "timeout": request.timeout_s,
        }
        if request.max_tokens is not None:
            create_kwargs["max_tokens"] = request.max_tokens
        if request.frequency_penalty is not None:
            create_kwargs["frequency_penalty"] = request.frequency_penalty
        if request.presence_penalty is not None:
            create_kwargs["presence_penalty"] = request.presence_penalty
        if request.extra_body:
            create_kwargs["extra_body"] = dict(request.extra_body)

        started = time.perf_counter()
        try:
            raw_response = self._sdk.chat.completions.create(**create_kwargs)
        except openai.APITimeoutError as exc:
            raise UpstreamError(
                ErrorCode.AI_TIMEOUT,
                "Upstream LLM request timed out",
            ) from exc
        except openai.RateLimitError as exc:
            raise UpstreamError(
                ErrorCode.AI_UPSTREAM_ERROR,
                "Upstream LLM rate limited request (HTTP 429)",
                details={"status_code": 429},
            ) from exc
        except openai.APIConnectionError as exc:
            raise UpstreamError(
                ErrorCode.AI_UPSTREAM_ERROR,
                "Upstream LLM connection failed",
            ) from exc
        except openai.APIStatusError as exc:
            raise _map_status_error(exc, self._config) from exc

        elapsed_ms = int((time.perf_counter() - started) * 1000)
        continuation = _extract_content(raw_response)
        full_text = (
            f"{request.prefill}{continuation}"
            if prefill_applied and request.prefill is not None
            else continuation
        )
        usage = _extract_usage(raw_response)

        return LLMResult(
            text=full_text,
            model=request.model,
            usage=usage,
            cost_estimate=0.0,
            latency_ms=elapsed_ms,
            retries=0,
            prefill_applied=prefill_applied,
        )

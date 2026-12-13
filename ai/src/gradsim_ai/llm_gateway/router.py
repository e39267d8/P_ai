"""Configuration-driven LLM router with cost estimation and retry management."""

import json
import time
from collections.abc import Callable, Mapping
from pathlib import Path

from pydantic import ValidationError

from gradsim_ai.contracts.errors import InvariantError, ProviderConfigError
from gradsim_ai.llm_gateway.client import (
    DEFAULT_RATE_LIMIT_BACKOFF_S,
    LLMClient,
    complete_with_retry,
)
from gradsim_ai.llm_gateway.mock import MockLLMClient
from gradsim_ai.llm_gateway.openai_adapter import OpenAICompatibleClient
from gradsim_ai.llm_gateway.types import (
    ChatMessage,
    GatewayConfig,
    LLMRequest,
    LLMResult,
    ProviderConfig,
)


def load_gateway_config(path: Path) -> GatewayConfig:
    """Load and strictly validate a ``GatewayConfig`` JSON file at startup.

    Raises:
        ProviderConfigError: If the file cannot be read or fails schema validation.
    """
    try:
        raw_text = path.read_text(encoding="utf-8")
        raw_data = json.loads(raw_text)
        return GatewayConfig.model_validate(raw_data)
    except (OSError, json.JSONDecodeError, ValidationError) as exc:
        raise ProviderConfigError(
            f"Failed to load gateway config from {path}: {type(exc).__name__}"
        ) from exc


def collect_required_env_vars(config: GatewayConfig) -> list[str]:
    """Return sorted unique env var names required by providers active in ``config.routes``."""
    active_providers = {route.provider for route in config.routes.values()}
    env_vars: set[str] = set()
    for provider_name in active_providers:
        provider = config.providers[provider_name]
        if provider.kind == "openai_compatible" and provider.api_key_env:
            env_vars.add(provider.api_key_env)
    return sorted(env_vars)


def _resolve_api_key(
    provider_name: str,
    provider_cfg: ProviderConfig,
    api_keys: Mapping[str, str],
) -> str:
    if provider_cfg.api_key_env and provider_cfg.api_key_env in api_keys:
        key = api_keys[provider_cfg.api_key_env]
        if key:
            return key
    if provider_name in api_keys and api_keys[provider_name]:
        return api_keys[provider_name]
    raise ProviderConfigError(
        f"Missing API key for provider {provider_name!r} "
        f"(expected env {provider_cfg.api_key_env!r})"
    )


class LLMRouter:
    """Routes logical model calls (e.g. ``brain``, ``mouth``) to configured clients.

    Secrets are injected explicitly via ``api_keys`` by the ``apps/*`` entrypoint;
    this class never reads environment variables directly.
    """

    def __init__(
        self,
        config: GatewayConfig,
        *,
        api_keys: Mapping[str, str] | None = None,
        clients: Mapping[str, LLMClient] | None = None,
        rate_limit_backoff_s: float = DEFAULT_RATE_LIMIT_BACKOFF_S,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self._config = config
        self._rate_limit_backoff_s = rate_limit_backoff_s
        self._sleep_fn = sleep_fn
        self._clock_fn = clock_fn
        provided_keys = api_keys or {}
        provided_clients = clients or {}
        self._clients: dict[str, LLMClient] = {}

        active_providers = {route.provider for route in config.routes.values()}
        for provider_name in active_providers:
            provider_cfg = config.providers[provider_name]
            if provider_name in provided_clients:
                self._clients[provider_name] = provided_clients[provider_name]
            elif provider_cfg.kind == "mock":
                self._clients[provider_name] = MockLLMClient(
                    default_text="mock response",
                    prefill_mode=provider_cfg.prefill_mode,
                )
            else:
                api_key = _resolve_api_key(provider_name, provider_cfg, provided_keys)
                self._clients[provider_name] = OpenAICompatibleClient(
                    provider_cfg,
                    api_key=api_key,
                )

    @property
    def config(self) -> GatewayConfig:
        """Return the active validated gateway configuration."""
        return self._config

    def model_for_route(self, route_name: str) -> str:
        """Return the configured model name for ``route_name``."""
        route = self._config.routes.get(route_name)
        return route.model if route is not None else "unknown"

    def prefill_probability_for_route(self, route_name: str) -> float:
        """Return configured prefill probability for ``route_name``."""
        route = self._config.routes.get(route_name)
        return route.prefill_probability if route is not None else 0.6

    def bubble_count_weights_for_route(self, route_name: str) -> dict[str, float] | None:
        """Return configured target bubble count weights for ``route_name`` if present."""
        route = self._config.routes.get(route_name)
        if route is None or route.bubble_count_weights is None:
            return None
        return dict(route.bubble_count_weights)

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
        """Execute a completion on ``route_name`` with configured retry and pricing."""
        route = self._config.routes.get(route_name)
        if route is None:
            raise InvariantError(f"Unknown LLM route: {route_name!r}")

        merged_extra: dict[str, object] | None = None
        if route.default_extra_body or extra_body:
            merged_extra = {}
            if route.default_extra_body:
                merged_extra.update(route.default_extra_body)
            if extra_body:
                merged_extra.update(extra_body)

        request = LLMRequest(
            messages=messages,
            model=route.model,
            timeout_s=route.timeout_s,
            temperature=route.temperature if temperature is None else temperature,
            max_tokens=route.max_tokens if max_tokens is None else max_tokens,
            frequency_penalty=route.frequency_penalty,
            presence_penalty=route.presence_penalty,
            prefill=prefill,
            extra_body=merged_extra,
        )

        client = self._clients[route.provider]
        result = complete_with_retry(
            client,
            request,
            max_retries=route.max_retries,
            deadline_monotonic=deadline_monotonic,
            rate_limit_backoff_s=self._rate_limit_backoff_s,
            sleep_fn=self._sleep_fn,
            clock_fn=self._clock_fn,
        )
        cost = route.pricing.estimate_cost(result.usage)
        return result.model_copy(update={"cost_estimate": cost})

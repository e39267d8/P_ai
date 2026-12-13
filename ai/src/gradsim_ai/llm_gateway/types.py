"""Data models and configuration schemas for llm_gateway."""

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

PrefillMode = Literal["none", "deepseek_prefix", "dashscope_partial"]


class ChatMessage(BaseModel):
    """Single chat message passed to an LLM provider."""

    model_config = ConfigDict(extra="forbid")

    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1)


class TokenUsage(BaseModel):
    """Token accounting returned by an LLM call."""

    model_config = ConfigDict(extra="forbid")

    tokens_in: int = Field(default=0, ge=0)
    tokens_out: int = Field(default=0, ge=0)
    tokens_cached: int = Field(default=0, ge=0)


class ModelPricing(BaseModel):
    """Per-million-token pricing table in CNY (or unified currency)."""

    model_config = ConfigDict(extra="forbid")

    input_per_1m: float = Field(ge=0.0)
    output_per_1m: float = Field(ge=0.0)
    cached_input_per_1m: float | None = Field(default=None, ge=0.0)
    source: str | None = Field(default=None, min_length=1)

    def estimate_cost(self, usage: TokenUsage) -> float:
        """Estimate monetary cost for ``usage``, accounting for cached input tokens."""
        cached_tokens = min(usage.tokens_cached, usage.tokens_in)
        uncached_input_tokens = usage.tokens_in - cached_tokens
        cached_rate = (
            self.cached_input_per_1m if self.cached_input_per_1m is not None else self.input_per_1m
        )
        cost = (
            uncached_input_tokens * self.input_per_1m
            + cached_tokens * cached_rate
            + usage.tokens_out * self.output_per_1m
        ) / 1_000_000.0
        return round(cost, 8)


class LLMRequest(BaseModel):
    """Provider-agnostic completion request."""

    model_config = ConfigDict(extra="forbid")

    messages: list[ChatMessage] = Field(min_length=1)
    model: str = Field(min_length=1)
    timeout_s: float = Field(gt=0.0)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=1)
    frequency_penalty: float | None = Field(default=None, ge=-2.0, le=2.0)
    presence_penalty: float | None = Field(default=None, ge=-2.0, le=2.0)
    prefill: str | None = Field(default=None, min_length=1)
    extra_body: dict[str, object] | None = None


class LLMResult(BaseModel):
    """Provider-agnostic completion result.

    Contract invariant:
        ``text`` is ALWAYS the full assistant message. When ``prefill_applied`` is True,
        ``text`` MUST equal ``request.prefill + generated_continuation``.
    """

    model_config = ConfigDict(extra="forbid")

    text: str
    model: str = Field(min_length=1)
    usage: TokenUsage = Field(default_factory=TokenUsage)
    cost_estimate: float = Field(default=0.0, ge=0.0)
    latency_ms: int = Field(default=0, ge=0)
    retries: int = Field(default=0, ge=0)
    prefill_applied: bool = False


class ProviderConfig(BaseModel):
    """Configuration for a single LLM provider endpoint.

    Secrets are NEVER stored here; ``api_key_env`` names the environment variable
    that the ``apps/*`` layer should read and inject at startup.
    """

    model_config = ConfigDict(extra="forbid")

    kind: Literal["openai_compatible", "mock"]
    base_url: str | None = Field(default=None, min_length=1)
    api_key_env: str | None = Field(default=None, min_length=1)
    prefill_mode: PrefillMode = "none"
    content_block_codes: list[str] = Field(default_factory=list)
    insufficient_balance_codes: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_provider_requirements(self) -> Self:
        if self.kind == "openai_compatible":
            if self.base_url is None:
                raise ValueError("openai_compatible provider requires base_url")
            if self.api_key_env is None:
                raise ValueError("openai_compatible provider requires api_key_env")
        return self


class RouteConfig(BaseModel):
    """Logical route configuration (e.g. ``brain``, ``mouth``)."""

    model_config = ConfigDict(extra="forbid")

    provider: str = Field(min_length=1)
    model: str = Field(min_length=1)
    timeout_s: float = Field(gt=0.0)
    max_retries: int = Field(default=1, ge=0, le=3)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=1)
    frequency_penalty: float | None = Field(default=None, ge=-2.0, le=2.0)
    presence_penalty: float | None = Field(default=None, ge=-2.0, le=2.0)
    prefill_probability: float = Field(default=0.6, ge=0.0, le=1.0)
    bubble_count_weights: dict[str, float] | None = None
    pricing: ModelPricing
    default_extra_body: dict[str, object] | None = None

    @model_validator(mode="after")
    def _validate_bubble_count_weights(self) -> Self:
        if self.bubble_count_weights is None:
            return self
        if not self.bubble_count_weights:
            raise ValueError("bubble_count_weights cannot be an empty dict")
        total = 0.0
        for key, weight in self.bubble_count_weights.items():
            if key not in ("1", "2", "3", "4", "5"):
                raise ValueError(f"bubble_count_weights key must be '1'..'5', got {key!r}")
            if weight < 0.0:
                raise ValueError(f"bubble_count_weights[{key!r}] must be >= 0.0, got {weight}")
            total += weight
        if total <= 0.0:
            raise ValueError("bubble_count_weights must have positive total weight")
        return self


class GatewayConfig(BaseModel):
    """Top-level model routing configuration loaded from ``config/models.<env>.json``."""

    model_config = ConfigDict(extra="forbid")

    env: Literal["test", "dev", "prod"]
    dialogue_logging_enabled: bool = False
    data_source: str = Field(default="internal_test", min_length=1, max_length=64)
    providers: dict[str, ProviderConfig] = Field(min_length=1)
    routes: dict[str, RouteConfig] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_route_providers_exist(self) -> Self:
        for route_name, route in self.routes.items():
            if route.provider not in self.providers:
                raise ValueError(
                    f"Route {route_name!r} references unknown provider {route.provider!r}"
                )
        return self

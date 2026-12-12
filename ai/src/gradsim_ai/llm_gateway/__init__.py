"""LLM gateway: provider-agnostic client protocol, OpenAI adapter, router, and MockLLM."""

from gradsim_ai.llm_gateway.client import LLMClient, RouteCompleter, complete_with_retry
from gradsim_ai.llm_gateway.mock import MockLLMClient, MockStep
from gradsim_ai.llm_gateway.openai_adapter import OpenAICompatibleClient
from gradsim_ai.llm_gateway.router import (
    LLMRouter,
    collect_required_env_vars,
    load_gateway_config,
)
from gradsim_ai.llm_gateway.types import (
    ChatMessage,
    GatewayConfig,
    LLMRequest,
    LLMResult,
    ModelPricing,
    PrefillMode,
    ProviderConfig,
    RouteConfig,
    TokenUsage,
)

__all__ = [
    "ChatMessage",
    "GatewayConfig",
    "LLMClient",
    "LLMRequest",
    "LLMResult",
    "LLMRouter",
    "MockLLMClient",
    "MockStep",
    "ModelPricing",
    "OpenAICompatibleClient",
    "PrefillMode",
    "ProviderConfig",
    "RouteCompleter",
    "RouteConfig",
    "TokenUsage",
    "collect_required_env_vars",
    "complete_with_retry",
    "load_gateway_config",
]

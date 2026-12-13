"""Unit tests for llm_gateway: MockLLM, retries, error mapping, prefill, routing, and pricing."""

import logging
from pathlib import Path
from types import SimpleNamespace

import httpx2
import openai
import pytest
from pydantic import ValidationError

from gradsim_ai.contracts.errors import (
    ErrorCode,
    InvariantError,
    ProviderConfigError,
    ProviderContentBlocked,
    UpstreamError,
)
from gradsim_ai.llm_gateway import (
    ChatMessage,
    GatewayConfig,
    LLMRequest,
    LLMResult,
    LLMRouter,
    MockLLMClient,
    ModelPricing,
    OpenAICompatibleClient,
    PrefillMode,
    ProviderConfig,
    TokenUsage,
    collect_required_env_vars,
    complete_with_retry,
    load_gateway_config,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _sample_messages() -> list[ChatMessage]:
    return [
        ChatMessage(role="system", content="你是计算机系青椒导师。"),
        ChatMessage(role="user", content="老师，B类行不行？"),
    ]


def _sample_request(*, prefill: str | None = None) -> LLMRequest:
    return LLMRequest(
        messages=_sample_messages(),
        model="mock-mouth-v1",
        timeout_s=6.0,
        temperature=0.8,
        max_tokens=128,
        prefill=prefill,
        extra_body={"enable_thinking": False},
    )


def _fake_status_error(
    status_code: int,
    *,
    body: dict[str, object] | None = None,
    message: str = "upstream error",
) -> openai.APIStatusError:
    req = httpx2.Request("POST", "https://example.invalid/v1/chat/completions")
    resp = httpx2.Response(status_code=status_code, request=req)
    return openai.APIStatusError(message=message, response=resp, body=body)


class _StubCompletions:
    def __init__(self, outcome: object) -> None:
        self._outcome = outcome
        self.captured_kwargs: list[dict[str, object]] = []

    def create(self, **kwargs: object) -> object:
        self.captured_kwargs.append(dict(kwargs))
        if isinstance(self._outcome, Exception):
            raise self._outcome
        return self._outcome


class _StubChat:
    def __init__(self, completions: _StubCompletions) -> None:
        self.completions = completions


class _StubSDK:
    def __init__(self, outcome: object) -> None:
        self.completions_api = _StubCompletions(outcome)
        self.chat = _StubChat(self.completions_api)


def _fake_completion_response(
    content: str | None,
    *,
    finish_reason: str = "stop",
    prompt_tokens: int = 1000,
    completion_tokens: int = 200,
    cached_tokens: int = 0,
    use_deepseek_cache_field: bool = False,
) -> object:
    if use_deepseek_cache_field:
        usage = SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            prompt_cache_hit_tokens=cached_tokens,
        )
    else:
        usage = SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            prompt_tokens_details=SimpleNamespace(cached_tokens=cached_tokens),
        )
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                finish_reason=finish_reason,
                message=SimpleNamespace(content=content),
            )
        ],
        usage=usage,
    )


def test_mock_llm_prefill_returns_full_text_and_tracks_calls() -> None:
    """Contract supplement: LLMResult.text must equal prefix + continuation."""
    mock = MockLLMClient(["别拿研一当借口。"], prefill_mode="deepseek_prefix")
    result = complete_with_retry(mock, _sample_request(prefill="少来这套，"), max_retries=1)

    assert result.prefill_applied is True
    assert result.text == "少来这套，别拿研一当借口。"
    assert result.retries == 0
    assert len(mock.calls) == 1


def test_retry_succeeds_after_single_timeout() -> None:
    mock = MockLLMClient(
        [
            UpstreamError(ErrorCode.AI_TIMEOUT, "first attempt timed out"),
            "行吧，年底前投出去。",
        ]
    )
    result = complete_with_retry(mock, _sample_request(), max_retries=1)

    assert result.text == "行吧，年底前投出去。"
    assert result.retries == 1
    assert len(mock.calls) == 2


def test_retry_stops_at_max_retries_for_timeout_and_5xx() -> None:
    # Timeout exhausts retries (1 initial + 1 retry = 2 calls)
    timeout_mock = MockLLMClient(
        [
            UpstreamError(ErrorCode.AI_TIMEOUT, "timeout 1"),
            UpstreamError(ErrorCode.AI_TIMEOUT, "timeout 2"),
            "should not be reached",
        ]
    )
    with pytest.raises(UpstreamError) as exc_timeout:
        complete_with_retry(timeout_mock, _sample_request(), max_retries=1)
    assert exc_timeout.value.code is ErrorCode.AI_TIMEOUT
    assert len(timeout_mock.calls) == 2

    # 5xx / 429 exhausts retries (1 initial + 1 retry = 2 calls)
    upstream_mock = MockLLMClient(
        [
            UpstreamError(ErrorCode.AI_UPSTREAM_ERROR, "http 503 #1"),
            UpstreamError(ErrorCode.AI_UPSTREAM_ERROR, "http 503 #2"),
        ]
    )
    with pytest.raises(UpstreamError) as exc_5xx:
        complete_with_retry(upstream_mock, _sample_request(), max_retries=1)
    assert exc_5xx.value.code is ErrorCode.AI_UPSTREAM_ERROR
    assert len(upstream_mock.calls) == 2


def test_mock_llm_non_retryable_p1_error_cases() -> None:
    """P1-1 acceptance: 401/403/balance, content moderation, and other 400 do not retry."""
    # Case 1: 401/403/insufficient balance -> ProviderConfigError (INTERNAL, no retry)
    auth_mock = MockLLMClient([ProviderConfigError("HTTP 401 unauthorized")])
    with pytest.raises(ProviderConfigError) as exc_auth:
        complete_with_retry(auth_mock, _sample_request(), max_retries=1)
    assert exc_auth.value.code is ErrorCode.INTERNAL
    assert exc_auth.value.retryable is False
    assert len(auth_mock.calls) == 1

    # Case 2: Provider content moderation -> ProviderContentBlocked (no retry)
    block_mock = MockLLMClient(
        [ProviderContentBlocked("blocked by provider", provider_code="DataInspectionFailed")]
    )
    with pytest.raises(ProviderContentBlocked) as exc_block:
        complete_with_retry(block_mock, _sample_request(), max_retries=1)
    assert exc_block.value.provider_code == "DataInspectionFailed"
    assert len(block_mock.calls) == 1

    # Case 3: Other 400 -> InvariantError (INTERNAL, no retry)
    bad_400_mock = MockLLMClient([InvariantError("HTTP 400 context length exceeded")])
    with pytest.raises(InvariantError) as exc_400:
        complete_with_retry(bad_400_mock, _sample_request(), max_retries=1)
    assert exc_400.value.code is ErrorCode.INTERNAL
    assert exc_400.value.retryable is False
    assert len(bad_400_mock.calls) == 1


@pytest.mark.parametrize(
    ("mode", "expected_flag_key"),
    [
        ("deepseek_prefix", "prefix"),
        ("dashscope_partial", "partial"),
    ],
)
def test_openai_adapter_prefill_modes_and_extra_body(
    mode: PrefillMode,
    expected_flag_key: str,
) -> None:
    provider_cfg = ProviderConfig(
        kind="openai_compatible",
        base_url="https://example.invalid/v1",
        api_key_env="DUMMY_KEY_ENV",
        prefill_mode=mode,
    )
    stub_sdk = _StubSDK(_fake_completion_response("你真以为发B类很容易？"))
    client = OpenAICompatibleClient(
        provider_cfg,
        api_key="dummy-test-token",
        sdk_client=stub_sdk,
    )

    result = client.complete(_sample_request(prefill="？"))

    assert result.prefill_applied is True
    assert result.text == "？你真以为发B类很容易？"
    sent_kwargs = stub_sdk.completions_api.captured_kwargs[0]
    assert sent_kwargs["extra_body"] == {"enable_thinking": False}
    sent_messages = sent_kwargs["messages"]
    assert isinstance(sent_messages, list)
    assert sent_messages[-1] == {
        "role": "assistant",
        "content": "？",
        expected_flag_key: True,
    }


def test_openai_adapter_prefill_none_logs_warning(caplog: pytest.LogCaptureFixture) -> None:
    provider_cfg = ProviderConfig(
        kind="openai_compatible",
        base_url="https://example.invalid/v1",
        api_key_env="DUMMY_KEY_ENV",
        prefill_mode="none",
    )
    stub_sdk = _StubSDK(_fake_completion_response("B类也行。"))
    client = OpenAICompatibleClient(
        provider_cfg,
        api_key="dummy-test-token",
        sdk_client=stub_sdk,
    )

    with caplog.at_level(logging.WARNING):
        result = client.complete(_sample_request(prefill="少来这套，"))

    assert result.prefill_applied is False
    assert result.text == "B类也行。"
    assert "prefill_mode is 'none'" in caplog.text


def test_openai_adapter_maps_all_sdk_exceptions_without_leaking_key() -> None:
    secret_token = "unit-test-secret-marker-999"
    provider_cfg = ProviderConfig(
        kind="openai_compatible",
        base_url="https://example.invalid/v1",
        api_key_env="DUMMY_KEY_ENV",
        content_block_codes=["DataInspectionFailed", "content_exists_risk"],
        insufficient_balance_codes=["Arrearage"],
    )
    req_obj = httpx2.Request("POST", "https://example.invalid/v1/chat/completions")

    # 1. Timeout -> UpstreamError(AI_TIMEOUT)
    c_timeout = OpenAICompatibleClient(
        provider_cfg,
        api_key=secret_token,
        sdk_client=_StubSDK(openai.APITimeoutError(req_obj)),
    )
    with pytest.raises(UpstreamError) as exc_t:
        c_timeout.complete(_sample_request())
    assert exc_t.value.code is ErrorCode.AI_TIMEOUT
    assert secret_token not in str(exc_t.value)

    # 2. RateLimit 429 -> UpstreamError(AI_UPSTREAM_ERROR)
    resp_429 = httpx2.Response(status_code=429, request=req_obj)
    c_429 = OpenAICompatibleClient(
        provider_cfg,
        api_key=secret_token,
        sdk_client=_StubSDK(openai.RateLimitError("rate limited", response=resp_429, body=None)),
    )
    with pytest.raises(UpstreamError) as exc_429:
        c_429.complete(_sample_request())
    assert exc_429.value.code is ErrorCode.AI_UPSTREAM_ERROR

    # 3. 503 -> UpstreamError(AI_UPSTREAM_ERROR)
    c_503 = OpenAICompatibleClient(
        provider_cfg,
        api_key=secret_token,
        sdk_client=_StubSDK(_fake_status_error(503)),
    )
    with pytest.raises(UpstreamError) as exc_503:
        c_503.complete(_sample_request())
    assert exc_503.value.code is ErrorCode.AI_UPSTREAM_ERROR

    # 4. 401 & insufficient balance code -> ProviderConfigError (INTERNAL)
    for err in (
        _fake_status_error(401, body={"error": {"code": "invalid_api_key"}}),
        _fake_status_error(400, body={"error": {"code": "Arrearage"}}),
    ):
        c_cfg = OpenAICompatibleClient(
            provider_cfg,
            api_key=secret_token,
            sdk_client=_StubSDK(err),
        )
        with pytest.raises(ProviderConfigError) as exc_cfg:
            c_cfg.complete(_sample_request())
        assert exc_cfg.value.code is ErrorCode.INTERNAL
        assert secret_token not in str(exc_cfg.value)

    # 5. 400 matching configured content_block_codes -> ProviderContentBlocked
    mod_err = _fake_status_error(400, body={"error": {"code": "DataInspectionFailed"}})
    c_mod = OpenAICompatibleClient(
        provider_cfg,
        api_key=secret_token,
        sdk_client=_StubSDK(mod_err),
    )
    with pytest.raises(ProviderContentBlocked) as exc_mod:
        c_mod.complete(_sample_request())
    assert exc_mod.value.provider_code == "DataInspectionFailed"

    # 6. Other 400 -> InvariantError (INTERNAL)
    c_400 = OpenAICompatibleClient(
        provider_cfg,
        api_key=secret_token,
        sdk_client=_StubSDK(_fake_status_error(400, body={"error": {"code": "context_length"}})),
    )
    with pytest.raises(InvariantError) as exc_400:
        c_400.complete(_sample_request())
    assert exc_400.value.code is ErrorCode.INTERNAL


def test_cached_token_extraction_and_pricing_calculation() -> None:
    """P2-2: cached input tokens are extracted and priced at cached_input_per_1m."""
    provider_cfg = ProviderConfig(
        kind="openai_compatible",
        base_url="https://example.invalid/v1",
        api_key_env="DUMMY_KEY_ENV",
    )
    stub_sdk = _StubSDK(
        _fake_completion_response(
            "ok",
            prompt_tokens=1_000_000,
            completion_tokens=500_000,
            cached_tokens=600_000,
            use_deepseek_cache_field=True,
        )
    )
    client = OpenAICompatibleClient(provider_cfg, api_key="dummy-token", sdk_client=stub_sdk)
    result = client.complete(_sample_request())
    assert result.usage == TokenUsage(
        tokens_in=1_000_000,
        tokens_out=500_000,
        tokens_cached=600_000,
    )

    pricing = ModelPricing(input_per_1m=2.0, output_per_1m=8.0, cached_input_per_1m=0.5)
    # 400k uncached * 2.0 + 600k cached * 0.5 + 500k output * 8.0 = 0.8 + 0.3 + 4.0 = 5.1
    assert pricing.estimate_cost(result.usage) == pytest.approx(5.1)


def test_router_loads_repo_configs_routes_and_estimates_cost() -> None:
    test_cfg = load_gateway_config(REPO_ROOT / "config" / "models.test.json")
    dev_cfg = load_gateway_config(REPO_ROOT / "config" / "models.dev.json")

    assert collect_required_env_vars(test_cfg) == []
    assert collect_required_env_vars(dev_cfg) == ["DEEPSEEK_API_KEY"]
    assert dev_cfg.routes["brain"].pricing.source is not None

    # Standby providers not referenced by any route do not require API keys
    dev_router = LLMRouter(dev_cfg, api_keys={"DEEPSEEK_API_KEY": "dummy-deepseek-key"})
    assert dev_router.config.env == "dev"

    mock_client = MockLLMClient(
        [
            LLMResult(
                text="B也行。",
                model="mock-mouth-v1",
                usage=TokenUsage(tokens_in=500_000, tokens_out=250_000, tokens_cached=200_000),
            )
        ]
    )
    router = LLMRouter(test_cfg, clients={"mock_default": mock_client})
    res = router.complete_for_route("mouth", _sample_messages(), prefill="行吧，")

    assert res.text == "行吧，B也行。"
    assert res.prefill_applied is True
    # mouth pricing in models.test.json: in=1.0, cached=0.25, out=4.0
    # 300k*1.0 + 200k*0.25 + 250k*4.0 = 0.3 + 0.05 + 1.0 = 1.35
    assert res.cost_estimate == pytest.approx(1.35)


def test_router_fails_fast_when_required_api_key_or_route_missing() -> None:
    dev_cfg = load_gateway_config(REPO_ROOT / "config" / "models.dev.json")

    # Missing injected api_keys -> fail fast on startup without reading os.environ
    with pytest.raises(ProviderConfigError, match="Missing API key"):
        LLMRouter(dev_cfg, api_keys={})

    # Unknown route name -> InvariantError
    test_cfg = load_gateway_config(REPO_ROOT / "config" / "models.test.json")
    router = LLMRouter(test_cfg)
    with pytest.raises(InvariantError, match="Unknown LLM route"):
        router.complete_for_route("nonexistent_route", _sample_messages())

    # Invalid config referencing unknown provider -> ValidationError
    with pytest.raises(ValidationError):
        GatewayConfig.model_validate(
            {
                "env": "test",
                "providers": {"p1": {"kind": "mock"}},
                "routes": {
                    "brain": {
                        "provider": "missing_provider",
                        "model": "m",
                        "timeout_s": 5.0,
                        "pricing": {"input_per_1m": 1.0, "output_per_1m": 2.0},
                    }
                },
            }
        )


def test_http_200_content_filter_raises_provider_content_blocked_without_retry() -> None:
    """P1 fix: HTTP 200 + finish_reason='content_filter' maps to ProviderContentBlocked."""
    provider_cfg = ProviderConfig(
        kind="openai_compatible",
        base_url="https://example.invalid/v1",
        api_key_env="DUMMY_KEY_ENV",
    )

    # Case A: HTTP 200 with finish_reason="content_filter" and None/truncated content
    for raw_content in (None, "被截断的一半"):
        stub_sdk = _StubSDK(_fake_completion_response(raw_content, finish_reason="content_filter"))
        adapter = OpenAICompatibleClient(
            provider_cfg,
            api_key="dummy-test-token",
            sdk_client=stub_sdk,
        )
        with pytest.raises(ProviderContentBlocked) as exc_info:
            complete_with_retry(adapter, _sample_request(), max_retries=1)
        assert exc_info.value.provider_code == "content_filter"
        assert len(stub_sdk.completions_api.captured_kwargs) == 1

    # Case B: MockLLM simulating 200 + content_filter does not retry
    mock = MockLLMClient(
        [ProviderContentBlocked("filtered output", provider_code="content_filter")]
    )
    with pytest.raises(ProviderContentBlocked) as exc_mock:
        complete_with_retry(mock, _sample_request(), max_retries=1)
    assert exc_mock.value.provider_code == "content_filter"
    assert len(mock.calls) == 1


def test_case_insensitive_code_matching_and_unrecognized_4xx_logging(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """P2-1: provider error codes match case-insensitively and unknown 4xx logs code only."""
    secret_token = "unit-test-secret-marker-888"
    provider_cfg = ProviderConfig(
        kind="openai_compatible",
        base_url="https://example.invalid/v1",
        api_key_env="DUMMY_KEY_ENV",
        content_block_codes=["DataInspectionFailed"],
        insufficient_balance_codes=["Arrearage"],
    )

    c_mod = OpenAICompatibleClient(
        provider_cfg,
        api_key=secret_token,
        sdk_client=_StubSDK(
            _fake_status_error(400, body={"error": {"code": "datainspectionfailed"}})
        ),
    )
    with pytest.raises(ProviderContentBlocked):
        c_mod.complete(_sample_request())

    c_bal = OpenAICompatibleClient(
        provider_cfg,
        api_key=secret_token,
        sdk_client=_StubSDK(_fake_status_error(400, body={"error": {"code": "ARREARAGE"}})),
    )
    with pytest.raises(ProviderConfigError):
        c_bal.complete(_sample_request())

    c_unknown = OpenAICompatibleClient(
        provider_cfg,
        api_key=secret_token,
        sdk_client=_StubSDK(
            _fake_status_error(
                400,
                body={"error": {"code": "some_new_vendor_code", "message": "raw sensitive body"}},
            )
        ),
    )
    with caplog.at_level(logging.WARNING), pytest.raises(InvariantError):
        c_unknown.complete(_sample_request())

    assert "status_code=400" in caplog.text
    assert "provider_code=some_new_vendor_code" in caplog.text
    assert "raw sensitive body" not in caplog.text
    assert secret_token not in caplog.text


def test_t10e_sampling_penalties_and_bubble_weights_forwarded() -> None:
    """T-10e: frequency_penalty & presence_penalty pass through to SDK; weights load from config."""
    dev_cfg = load_gateway_config(REPO_ROOT / "config" / "models.dev.json")
    mouth_route = dev_cfg.routes["mouth"]
    assert mouth_route.frequency_penalty == pytest.approx(0.45)
    assert mouth_route.presence_penalty == pytest.approx(0.35)
    assert mouth_route.bubble_count_weights == {"1": 0.4, "2": 0.4, "3": 0.2}

    provider_cfg = ProviderConfig(
        kind="openai_compatible",
        base_url="https://example.invalid/v1",
        api_key_env="DUMMY_KEY_ENV",
    )
    stub_sdk = _StubSDK(_fake_completion_response("先发图"))
    adapter = OpenAICompatibleClient(provider_cfg, api_key="dummy-key", sdk_client=stub_sdk)
    req = _sample_request().model_copy(update={"frequency_penalty": 0.45, "presence_penalty": 0.35})
    adapter.complete(req)
    sent_kwargs = stub_sdk.completions_api.captured_kwargs[0]
    assert sent_kwargs["frequency_penalty"] == pytest.approx(0.45)
    assert sent_kwargs["presence_penalty"] == pytest.approx(0.35)

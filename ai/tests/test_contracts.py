"""Contract tests for dialogue turn v0.1 schemas, boundaries, and error hierarchy."""

from typing import cast

import pytest
from pydantic import ValidationError

from gradsim_ai import contracts
from gradsim_ai.contracts import (
    ERROR_RETRYABLE,
    MAX_ALLOWED_FACTS,
    MAX_ALLOWED_INTENTS,
    MAX_HISTORY_MESSAGES,
    MAX_PLAYER_TEXT_LEN,
    BadRequestError,
    ErrorCode,
    ErrorResponse,
    ForwardInput,
    GradSimError,
    InvariantError,
    ModelOutputError,
    QuotaExceededError,
    StateSummary,
    TextInput,
    TurnFlags,
    TurnRequest,
    TurnResponse,
    UpstreamError,
    UpstreamErrorCode,
    is_retryable_error,
    parse_turn_request,
    validate_turn_response,
)


def _valid_request_payload() -> dict[str, object]:
    return {
        "contract_version": "0.2",
        "request_id": "req-001",
        "session_id": "save-001",
        "scene": "semester_goal_meeting",
        "npc": {"npc_id": "advisor_qingjiao", "persona_ref": "advisor_qingjiao@1"},
        "state_summary": {
            "day": 45,
            "semester": 1,
            "mood": "impatient",
            "player_attrs": {"social": 6, "academic": 4},
            "relation": {"trust": 55, "satisfaction": 62},
        },
        "allowed_intents": ["refuse", "conditional_accept", "deflect", "pressure"],
        "allowed_facts": [
            {"fact_id": "f_ccf_b_ok", "text": "导师其实能接受 B 类"},
        ],
        "history": [
            {"speaker": "npc", "text": "这学期先定个目标，中一篇 A 类。"},
            {"speaker": "player", "text": "老师，我研一才刚进组。"},
        ],
        "player_input": {"kind": "text", "text": "A 类真的太难了，B 类行不行？"},
    }


def _valid_response_payload() -> dict[str, object]:
    return {
        "contract_version": "0.2",
        "request_id": "req-001",
        "status": "ok",
        "player_move": "bargain",
        "intent": "conditional_accept",
        "offer_id": None,
        "revealed_fact_ids": ["f_ccf_b_ok"],
        "messages": [
            {"type": "text", "text": "B也行。", "delay_ms": 1500},
            {"type": "text", "text": "但年底前必须投出去", "delay_ms": 900},
        ],
        "flags": {"crisis_detected": False, "content_blocked": False},
        "meta": {
            "prompt_versions": {"brain": "brain_base@2", "mouth": "mouth_base@1"},
            "models": {"brain": "mock-brain", "mouth": "mock-mouth"},
            "latency_ms": 2310,
        },
    }


def test_only_pydantic_exception_is_named_validation_error() -> None:
    """P1-1: contracts must not define any class named ValidationError."""
    assert not hasattr(contracts, "ValidationError")
    assert BadRequestError.__name__ == "BadRequestError"
    assert ValidationError.__module__.startswith("pydantic")


def test_all_error_codes_and_retryable_table() -> None:
    """P1-2 & minimum test #2: every ErrorCode has canonical retryability and can be raised."""
    expected_table: dict[ErrorCode, bool] = {
        ErrorCode.BAD_REQUEST: False,
        ErrorCode.AI_TIMEOUT: True,
        ErrorCode.AI_UPSTREAM_ERROR: True,
        ErrorCode.AI_OUTPUT_INVALID: False,
        ErrorCode.QUOTA_EXCEEDED: False,
        ErrorCode.INTERNAL: False,
    }
    assert set(ErrorCode) == set(expected_table)
    for code, expected_retryable in expected_table.items():
        assert ERROR_RETRYABLE[code] is expected_retryable
        assert is_retryable_error(code) is expected_retryable

    triggered: list[GradSimError] = [
        BadRequestError("invalid payload"),
        UpstreamError(ErrorCode.AI_TIMEOUT, "timed out"),
        UpstreamError(ErrorCode.AI_UPSTREAM_ERROR, "upstream 503"),
        ModelOutputError("intent not allowed"),
        QuotaExceededError("quota exhausted"),
        InvariantError("unexpected state"),
    ]
    assert {err.code for err in triggered} == set(ErrorCode)
    for err in triggered:
        assert err.retryable is expected_table[err.code]
        response = ErrorResponse.from_error(err, request_id="req-err")
        assert response.error_code is err.code
        assert response.retryable is expected_table[err.code]


def test_upstream_error_rejects_non_upstream_codes() -> None:
    with pytest.raises(ValueError, match="AI_TIMEOUT or AI_UPSTREAM_ERROR"):
        UpstreamError(cast(UpstreamErrorCode, ErrorCode.BAD_REQUEST), "bad code")


def test_error_response_valid_and_invalid_examples() -> None:
    # Valid: request_id omitted (parse failure before request_id is extracted)
    resp_without_id = ErrorResponse(
        error_code=ErrorCode.BAD_REQUEST,
        message="malformed JSON",
        retryable=False,
    )
    assert resp_without_id.request_id is None
    assert resp_without_id.status == "error"

    # Invalid #1: contradictory retryable flag
    with pytest.raises(ValidationError):
        ErrorResponse(
            request_id="req-1",
            error_code=ErrorCode.BAD_REQUEST,
            message="contradictory",
            retryable=True,
        )

    # Invalid #2: unexpected extra field forbidden
    with pytest.raises(ValidationError):
        ErrorResponse.model_validate(
            {
                "error_code": "INTERNAL",
                "message": "boom",
                "retryable": False,
                "unexpected": 123,
            }
        )


def test_turn_request_text_and_forward_inputs_valid() -> None:
    req = parse_turn_request(_valid_request_payload())
    assert isinstance(req.player_input, TextInput)
    assert req.contract_version == "0.2"
    assert req.mode == "chat"

    forward_payload = _valid_request_payload()
    forward_payload["scene"] = "senior_sister_interpret"
    forward_payload["player_input"] = {
        "kind": "forward",
        "item_type": "chat",
        "item_id": "msg_advisor_042",
        "text": "这周组会你把那组数据再好好看看。",
        "subtext_tags": ["dissatisfied_with_result", "gray_hint"],
        "comment": "师姐，老板这话啥意思啊？",
    }
    forward_req = parse_turn_request(forward_payload)
    assert isinstance(forward_req.player_input, ForwardInput)
    assert forward_req.player_input.item_type == "chat"
    assert forward_req.player_input.subtext_tags == ["dissatisfied_with_result", "gray_hint"]


def test_state_summary_accepts_dynamic_snake_case_attrs_and_rejects_bad_keys() -> None:
    """P1-3: adding a gameplay attribute requires no contract change."""
    summary = StateSummary.model_validate(
        {
            "day": 10,
            "semester": 2,
            "mood": "calm",
            "player_attrs": {"academic": 7, "stress_tolerance": 5, "luck_v2": 3},
            "relation": {"senior_sister_trust": 88, "advisor_satisfaction": 40},
        }
    )
    assert summary.player_attrs["stress_tolerance"] == 5
    assert summary.relation["senior_sister_trust"] == 88

    with pytest.raises(ValidationError):
        StateSummary.model_validate(
            {
                "day": 10,
                "semester": 2,
                "mood": "calm",
                "player_attrs": {"SocialScore": 5},
                "relation": {},
            }
        )

    with pytest.raises(ValidationError):
        StateSummary.model_validate(
            {
                "day": 10,
                "semester": 2,
                "mood": "calm",
                "player_attrs": {},
                "relation": {"bad-key": 1},
            }
        )


def test_turn_request_invalid_examples() -> None:
    # Invalid #1: extra unknown field forbidden
    extra_payload = _valid_request_payload()
    extra_payload["rogue_field"] = "nope"
    with pytest.raises(BadRequestError) as exc_info:
        parse_turn_request(extra_payload)
    assert exc_info.value.code is ErrorCode.BAD_REQUEST
    assert exc_info.value.retryable is False

    # Invalid #2: wrong contract version (old v0.1 rejected)
    bad_ver_payload = _valid_request_payload()
    bad_ver_payload["contract_version"] = "0.1"
    with pytest.raises(BadRequestError):
        parse_turn_request(bad_ver_payload)

    # Invalid #3: invalid forward item_type
    bad_forward = _valid_request_payload()
    bad_forward["player_input"] = {
        "kind": "forward",
        "item_type": "unknown_type",
        "item_id": "x1",
        "text": "abc",
    }
    with pytest.raises(BadRequestError):
        parse_turn_request(bad_forward)

    # Invalid #4: duplicate allowed_intents (P2-3)
    dup_intents = _valid_request_payload()
    dup_intents["allowed_intents"] = ["refuse", "refuse"]
    with pytest.raises(BadRequestError):
        parse_turn_request(dup_intents)


def test_turn_request_length_limits_raise_bad_request() -> None:
    """P1-4: exceeding configured length limits must fail with BAD_REQUEST."""
    # Exceeds MAX_HISTORY_MESSAGES (40)
    over_history = _valid_request_payload()
    over_history["history"] = [
        {"speaker": "player", "text": f"msg {i}"} for i in range(MAX_HISTORY_MESSAGES + 1)
    ]
    with pytest.raises(BadRequestError) as exc_history:
        parse_turn_request(over_history)
    assert exc_history.value.code is ErrorCode.BAD_REQUEST

    # Exceeds MAX_PLAYER_TEXT_LEN (500)
    over_text = _valid_request_payload()
    over_text["player_input"] = {"kind": "text", "text": "a" * (MAX_PLAYER_TEXT_LEN + 1)}
    with pytest.raises(BadRequestError) as exc_text:
        parse_turn_request(over_text)
    assert exc_text.value.code is ErrorCode.BAD_REQUEST

    # Exceeds MAX_ALLOWED_INTENTS (20)
    over_intents = _valid_request_payload()
    over_intents["allowed_intents"] = [f"intent_{i}" for i in range(MAX_ALLOWED_INTENTS + 1)]
    with pytest.raises(BadRequestError) as exc_intents:
        parse_turn_request(over_intents)
    assert exc_intents.value.code is ErrorCode.BAD_REQUEST

    # Exceeds MAX_ALLOWED_FACTS (50)
    over_facts = _valid_request_payload()
    over_facts["allowed_facts"] = [
        {"fact_id": f"fact_{i}", "text": "fact body"} for i in range(MAX_ALLOWED_FACTS + 1)
    ]
    with pytest.raises(BadRequestError) as exc_facts:
        parse_turn_request(over_facts)
    assert exc_facts.value.code is ErrorCode.BAD_REQUEST


def test_turn_response_valid_and_invalid_examples() -> None:
    resp = TurnResponse.model_validate(_valid_response_payload())
    assert resp.status == "ok"
    assert len(resp.messages) == 2

    # Valid degraded response & safety/crisis flags (non-error; P0: player_move & offer_id None)
    degraded_payload = _valid_response_payload()
    degraded_payload["status"] = "degraded"
    degraded_payload["player_move"] = None
    degraded_payload["offer_id"] = None
    degraded_payload["revealed_fact_ids"] = []
    degraded_payload["flags"] = {"crisis_detected": True, "content_blocked": True}
    degraded_resp = TurnResponse.model_validate(degraded_payload)
    assert degraded_resp.status == "degraded"
    assert degraded_resp.player_move is None
    assert degraded_resp.offer_id is None
    assert degraded_resp.flags == TurnFlags(crisis_detected=True, content_blocked=True)

    # Invalid #1: empty messages
    empty_msgs = _valid_response_payload()
    empty_msgs["messages"] = []
    with pytest.raises(ValidationError):
        TurnResponse.model_validate(empty_msgs)

    # Invalid #2: negative delay_ms
    neg_delay = _valid_response_payload()
    neg_delay["messages"] = [{"type": "text", "text": "hi", "delay_ms": -1}]
    with pytest.raises(ValidationError):
        TurnResponse.model_validate(neg_delay)

    # Invalid #3: extra field forbidden
    extra_resp = _valid_response_payload()
    extra_resp["score_delta"] = 10
    with pytest.raises(ValidationError):
        TurnResponse.model_validate(extra_resp)


def test_validate_turn_response_enforces_intent_and_fact_whitelists() -> None:
    """Minimum test #5: disallowed intents or leaked facts must be rejected."""
    req: TurnRequest = parse_turn_request(_valid_request_payload())
    valid_resp = TurnResponse.model_validate(_valid_response_payload())
    validate_turn_response(req, valid_resp)

    # Disallowed intent
    bad_intent_payload = _valid_response_payload()
    bad_intent_payload["intent"] = "grant_graduation"
    bad_intent_resp = TurnResponse.model_validate(bad_intent_payload)
    with pytest.raises(ModelOutputError) as exc_intent:
        validate_turn_response(req, bad_intent_resp)
    assert exc_intent.value.code is ErrorCode.AI_OUTPUT_INVALID
    assert exc_intent.value.retryable is False

    # Fact whitelist leak
    leaked_fact_payload = _valid_response_payload()
    leaked_fact_payload["revealed_fact_ids"] = ["f_ccf_b_ok", "f_secret_advisor_fraud"]
    leaked_fact_resp = TurnResponse.model_validate(leaked_fact_payload)
    with pytest.raises(ModelOutputError) as exc_fact:
        validate_turn_response(req, leaked_fact_resp)
    assert exc_fact.value.code is ErrorCode.AI_OUTPUT_INVALID

    # Mismatched request_id
    wrong_id_payload = _valid_response_payload()
    wrong_id_payload["request_id"] = "req-999"
    wrong_id_resp = TurnResponse.model_validate(wrong_id_payload)
    with pytest.raises(ModelOutputError) as exc_id:
        validate_turn_response(req, wrong_id_resp)
    assert exc_id.value.code is ErrorCode.AI_OUTPUT_INVALID


def test_v02_negotiation_mode_chat_exclusion_and_p0_response_invariants() -> None:
    """T-10c: generic negotiation schema, chat/negotiation mutual exclusion, offer_id whitelist."""
    neg_payload = _valid_request_payload()
    neg_payload["mode"] = "negotiation"
    neg_payload["negotiation"] = {
        "issue_id": "semester_paper_goal",
        "issue_summary": "本学期论文目标（当前：年底前投 A 类）",
        "player_ask_id": "lower_one_tier",
        "player_ask_text": "目标降一档",
        "persuasion_band": "softening",
        "round_index": 2,
        "max_rounds": 5,
        "played_chips": [
            {
                "chip_id": "experiment_progress",
                "label": "实验进展截图",
                "summary": "基线已复现完毕，主方法超基线 1.2%",
            }
        ],
        "prior_chip_labels": ["课程表"],
    }
    neg_payload["allowed_offers"] = [
        {"offer_id": "keep", "text": "维持原目标"},
        {"offer_id": "b_weekly", "text": "降为 B 类，但每周汇报进度"},
    ]
    neg_payload["already_revealed_fact_ids"] = ["f_ccf_b_ok"]
    neg_payload["npc_context"] = {
        "current_agenda": "正在赶青基结题报告，晚上要去学院开会",
        "patience_band": "medium",
        "energy_band": "low",
        "core_memories": ["玩家说研一课很多"],
        "bible_topic_chunks": [{"topic": "考核压力", "content": "明年面临非升即走考核"}],
    }
    neg_payload["attachments"] = [
        {
            "attachment_id": "att_01",
            "kind": "experiment_screenshot",
            "title": "主实验收敛曲线",
            "summary": "测试集 Acc=88.4%，高出基线 1.2%",
        }
    ]
    neg_payload["target_bubble_count"] = 2

    neg_req = parse_turn_request(neg_payload)
    assert neg_req.mode == "negotiation"
    assert neg_req.negotiation is not None
    assert neg_req.negotiation.persuasion_band == "softening"

    # Valid response selecting unlocked offer_id
    ok_resp = TurnResponse.model_validate({**_valid_response_payload(), "offer_id": "b_weekly"})
    validate_turn_response(neg_req, ok_resp)

    # Disallowed offer_id rejected by validate_turn_response
    bad_offer_resp = TurnResponse.model_validate(
        {**_valid_response_payload(), "offer_id": "b_plain"}
    )
    with pytest.raises(ModelOutputError, match="not in allowed_offers"):
        validate_turn_response(neg_req, bad_offer_resp)

    # Chat mode MUST NOT accept negotiation context or allowed_offers
    chat_with_offers = _valid_request_payload()
    chat_with_offers["allowed_offers"] = [{"offer_id": "b_weekly", "text": "降为 B 类"}]
    with pytest.raises(BadRequestError):
        parse_turn_request(chat_with_offers)

    # Chat mode MUST reject any non-None offer_id in TurnResponse
    chat_req = parse_turn_request(_valid_request_payload())
    with pytest.raises(ModelOutputError, match="forbidden when mode='chat'"):
        validate_turn_response(chat_req, ok_resp)

    # Negotiation mode MUST require negotiation context
    neg_missing = _valid_request_payload()
    neg_missing["mode"] = "negotiation"
    with pytest.raises(BadRequestError):
        parse_turn_request(neg_missing)

    # P0: ok non-crisis requires player_move; degraded/crisis forbids player_move & offer_id
    with pytest.raises(ValidationError, match="player_move is required"):
        TurnResponse.model_validate({**_valid_response_payload(), "player_move": None})

    with pytest.raises(ValidationError, match="player_move must be None"):
        TurnResponse.model_validate(
            {
                **_valid_response_payload(),
                "status": "degraded",
                "player_move": "plea",
                "revealed_fact_ids": [],
            }
        )

    with pytest.raises(ValidationError, match="offer_id must be None"):
        TurnResponse.model_validate(
            {
                **_valid_response_payload(),
                "status": "ok",
                "player_move": None,
                "offer_id": "b_weekly",
                "revealed_fact_ids": [],
                "flags": {"crisis_detected": True, "content_blocked": False},
            }
        )

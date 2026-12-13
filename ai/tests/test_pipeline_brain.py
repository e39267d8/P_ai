"""Integration tests for pipeline.brain using MockLLMClient (zero real API calls)."""

import json
from pathlib import Path

import pytest

from gradsim_ai.contracts import (
    BadRequestError,
    ErrorCode,
    PersonaCard,
    ProviderConfigError,
    ProviderContentBlocked,
    TurnRequest,
    UpstreamError,
    parse_turn_request,
)
from gradsim_ai.llm_gateway import LLMRouter, MockLLMClient, TokenUsage, load_gateway_config
from gradsim_ai.pipeline import (
    MAX_REPLY_DIRECTIVE_LEN,
    load_prompt_template,
    run_brain,
    select_safe_fallback_intent,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
BRAIN_PROMPT_PATH = REPO_ROOT / "prompts" / "brain_base.v2.md"
TEST_CONFIG_PATH = REPO_ROOT / "config" / "models.test.json"
ADVISOR_PATH = REPO_ROOT / "content" / "personas" / "advisor_qingjiao.v1.json"
SISTER_PATH = REPO_ROOT / "content" / "personas" / "senior_sister.v1.json"


def _load_persona(path: Path) -> PersonaCard:
    return PersonaCard.model_validate(json.loads(path.read_text(encoding="utf-8")))


def _make_advisor_request(
    *,
    allowed_intents: list[str] | None = None,
    allowed_facts: list[dict[str, str]] | None = None,
    mood: str = "impatient",
) -> TurnRequest:
    return parse_turn_request(
        {
            "contract_version": "0.2",
            "request_id": "req-brain-001",
            "session_id": "save-001",
            "scene": "semester_goal_meeting",
            "npc": {"npc_id": "advisor_qingjiao", "persona_ref": "advisor_qingjiao@1"},
            "state_summary": {
                "day": 20,
                "semester": 1,
                "mood": mood,
                "player_attrs": {"social": 5, "academic": 4},
                "relation": {"trust": 45, "satisfaction": 50},
            },
            "allowed_intents": allowed_intents
            or ["conditional_accept", "deflect", "refuse", "pressure"],
            "allowed_facts": allowed_facts
            if allowed_facts is not None
            else [{"fact_id": "f_ccf_b_ok", "text": "年底前投出可接受 B 类"}],
            "history": [],
            "player_input": {"kind": "text", "text": "老师，A类太难了，B类行不行？"},
        }
    )


def _make_router(mock: MockLLMClient) -> LLMRouter:
    cfg = load_gateway_config(TEST_CONFIG_PATH)
    return LLMRouter(cfg, clients={"mock_default": mock})


def test_brain_parses_fenced_json_ignores_extra_fields_and_dedupes_facts() -> None:
    persona = _load_persona(ADVISOR_PATH)
    prompt = load_prompt_template(BRAIN_PROMPT_PATH)
    req = _make_advisor_request()

    raw_json = (
        "```json\n"
        + json.dumps(
            {
                "player_move": "bargain",
                "intent": "conditional_accept",
                "offer_id": None,
                "revealed_fact_ids": ["f_ccf_b_ok", "f_ccf_b_ok"],
                "inner_thought": "年底前能投一篇B类也算交差，先卡死时间。",
                "reply_directive": "有条件松口；卡死年底截稿；不许拖延",
                "harmless_extra_debug": "ignored without retry",
            },
            ensure_ascii=False,
        )
        + "\n```"
    )
    mock = MockLLMClient([raw_json], default_usage=TokenUsage(tokens_in=500, tokens_out=80))
    decision = run_brain(req, persona, _make_router(mock), prompt)

    assert decision.status == "ok"
    assert decision.player_move == "bargain"
    assert decision.intent == "conditional_accept"
    assert decision.offer_id is None
    assert decision.revealed_fact_ids == ["f_ccf_b_ok"]
    assert decision.attempts == 1
    assert decision.prompt_version == "brain_base@2"
    assert decision.cost_estimate > 0.0
    assert len(mock.calls) == 1


def test_brain_repairs_once_on_invalid_json_or_overlong_directive_and_sums_cost() -> None:
    persona = _load_persona(ADVISOR_PATH)
    prompt = load_prompt_template(BRAIN_PROMPT_PATH)
    req = _make_advisor_request()

    # Attempt 1: reply_directive exceeds 60 chars (P2-1); Attempt 2: valid JSON
    overlong_first = json.dumps(
        {
            "player_move": "bargain",
            "intent": "refuse",
            "offer_id": None,
            "revealed_fact_ids": [],
            "inner_thought": "别跟我讨价还价。",
            "reply_directive": "字" * (MAX_REPLY_DIRECTIVE_LEN + 5),
        },
        ensure_ascii=False,
    )
    valid_second = json.dumps(
        {
            "player_move": "bargain",
            "intent": "refuse",
            "offer_id": "",  # empty string normalized to None without retry
            "revealed_fact_ids": [],
            "inner_thought": "刚进组就想砍目标，没门。",
            "reply_directive": "直接拒绝；催基线；别讨价还价",
        },
        ensure_ascii=False,
    )
    mock = MockLLMClient(
        [overlong_first, valid_second],
        default_usage=TokenUsage(tokens_in=1000, tokens_out=100),
    )
    decision = run_brain(req, persona, _make_router(mock), prompt)

    assert decision.status == "ok"
    assert decision.intent == "refuse"
    assert decision.attempts == 2
    assert len(mock.calls) == 2
    assert decision.usage.tokens_in == 2000
    assert decision.usage.tokens_out == 200
    # Second call includes explicit repair feedback
    assert "不合规" in mock.calls[1].messages[-1].content


def test_brain_rejects_disallowed_intent_and_fact_leak_and_degrades_safely() -> None:
    """Minimum test #5 + T-06 acceptance: out-of-whitelist intent/fact degrades safely."""
    persona = _load_persona(ADVISOR_PATH)
    prompt = load_prompt_template(BRAIN_PROMPT_PATH)
    req = _make_advisor_request(allowed_intents=["conditional_accept", "deflect"])

    # 1. Persistent out-of-whitelist intent -> degrades to safe neutral fallback (deflect)
    bad_intent_json = json.dumps(
        {
            "player_move": "bargain",
            "intent": "grant_graduation",
            "offer_id": None,
            "revealed_fact_ids": [],
            "inner_thought": "算了放过他。",
            "reply_directive": "直接放行",
        },
        ensure_ascii=False,
    )
    mock_intent = MockLLMClient([bad_intent_json, bad_intent_json])
    d_intent = run_brain(req, persona, _make_router(mock_intent), prompt)

    assert d_intent.status == "degraded"
    assert d_intent.player_move is None
    assert d_intent.offer_id is None
    assert d_intent.error_code is ErrorCode.AI_OUTPUT_INVALID
    assert d_intent.intent == "deflect"
    assert d_intent.revealed_fact_ids == []
    assert d_intent.attempts == 2

    # 2. Persistent fact whitelist leak -> must be blocked and degraded with empty facts
    leaked_fact_json = json.dumps(
        {
            "player_move": "bargain",
            "intent": "deflect",
            "offer_id": None,
            "revealed_fact_ids": ["f_ccf_b_ok", "f_secret_tenure_crisis"],
            "inner_thought": "忍不住说漏嘴了。",
            "reply_directive": "甩锅；催图",
        },
        ensure_ascii=False,
    )
    mock_fact = MockLLMClient([leaked_fact_json, leaked_fact_json])
    d_fact = run_brain(req, persona, _make_router(mock_fact), prompt)

    assert d_fact.status == "degraded"
    assert d_fact.error_code is ErrorCode.AI_OUTPUT_INVALID
    assert d_fact.revealed_fact_ids == []
    assert d_fact.intent == "deflect"
    assert d_fact.attempts == 2


def test_p0_content_blocked_degrades_to_neutral_intent_not_first_concession() -> None:
    """P0: allowed_intents=['conditional_accept','deflect'] + content block -> deflect."""
    persona = _load_persona(ADVISOR_PATH)
    prompt = load_prompt_template(BRAIN_PROMPT_PATH)
    req = _make_advisor_request(allowed_intents=["conditional_accept", "deflect"])

    mock = MockLLMClient(
        [ProviderContentBlocked("content filtered", provider_code="content_filter")]
    )
    decision = run_brain(req, persona, _make_router(mock), prompt)

    assert decision.status == "degraded"
    assert decision.content_blocked is True
    assert decision.error_code is None
    assert decision.intent == "deflect"
    assert decision.revealed_fact_ids == []
    assert decision.attempts == 1
    assert len(mock.calls) == 1

    # Even when persona.fallback_intent ('deflect') is absent, select neutral ('refuse') over first
    req_no_deflect = _make_advisor_request(allowed_intents=["conditional_accept", "refuse"])
    assert select_safe_fallback_intent(req_no_deflect, persona) == "refuse"


def test_brain_upstream_timeout_degrades_while_config_and_caller_errors_raise() -> None:
    persona = _load_persona(ADVISOR_PATH)
    prompt = load_prompt_template(BRAIN_PROMPT_PATH)
    req = _make_advisor_request(allowed_intents=["conditional_accept", "deflect"])

    # Upstream timeout (after gateway retries exhausted) -> safe degraded decision
    mock_timeout = MockLLMClient(
        [
            UpstreamError(ErrorCode.AI_TIMEOUT, "timeout 1"),
            UpstreamError(ErrorCode.AI_TIMEOUT, "timeout 2"),
        ]
    )
    d_timeout = run_brain(req, persona, _make_router(mock_timeout), prompt)
    assert d_timeout.status == "degraded"
    assert d_timeout.error_code is ErrorCode.AI_TIMEOUT
    assert d_timeout.intent == "deflect"
    assert d_timeout.revealed_fact_ids == []

    # ProviderConfigError (401/balance) MUST propagate, never masked as degradation
    mock_cfg_err = MockLLMClient([ProviderConfigError("HTTP 401 invalid key")])
    with pytest.raises(ProviderConfigError):
        run_brain(req, persona, _make_router(mock_cfg_err), prompt)

    # TD-009: allowed_intents not in persona.intents -> BadRequestError before any LLM call
    bad_intent_req = _make_advisor_request(allowed_intents=["deflect", "typo_intent"])
    mock_unused = MockLLMClient(["{}"])
    with pytest.raises(BadRequestError, match="typo_intent"):
        run_brain(bad_intent_req, persona, _make_router(mock_unused), prompt)
    assert len(mock_unused.calls) == 0

    # TD-010: state_summary.mood not in persona.moods -> BadRequestError before any LLM call
    bad_mood_req = _make_advisor_request(mood="unknown_mood")
    with pytest.raises(BadRequestError, match="unknown_mood"):
        run_brain(bad_mood_req, persona, _make_router(mock_unused), prompt)
    assert len(mock_unused.calls) == 0


def test_brain_formats_forward_input_for_senior_sister() -> None:
    sister = _load_persona(SISTER_PATH)
    prompt = load_prompt_template(BRAIN_PROMPT_PATH)
    req = parse_turn_request(
        {
            "contract_version": "0.2",
            "request_id": "req-sister-01",
            "session_id": "save-002",
            "scene": "senior_sister_interpret",
            "npc": {"npc_id": "senior_sister", "persona_ref": "senior_sister@1"},
            "state_summary": {
                "day": 30,
                "semester": 1,
                "mood": "amused",
                "player_attrs": {"social": 5},
                "relation": {"trust": 70},
            },
            "allowed_intents": ["decode_subtext", "practical_advice"],
            "allowed_facts": [{"fact_id": "f_pie_trap", "text": "中了再放行大概率拖半年"}],
            "history": [],
            "player_input": {
                "kind": "forward",
                "item_type": "chat",
                "item_id": "msg_01",
                "text": "中了这篇A会后面实习签字一路绿灯。",
                "subtext_tags": ["pie_painting"],
                "comment": "师姐老板这话能信吗？",
            },
        }
    )
    mock = MockLLMClient(
        [
            json.dumps(
                {
                    "player_move": "ask_question",
                    "intent": "decode_subtext",
                    "offer_id": None,
                    "revealed_fact_ids": ["f_pie_trap"],
                    "inner_thought": "又是这套画饼话术，赶紧给他翻译醒。",
                    "reply_directive": "拆穿画饼；点出审稿周期；让落微信文字",
                },
                ensure_ascii=False,
            )
        ]
    )
    decision = run_brain(req, sister, _make_router(mock), prompt)
    assert decision.status == "ok"
    assert decision.player_move == "ask_question"
    assert decision.intent == "decode_subtext"
    assert decision.revealed_fact_ids == ["f_pie_trap"]
    user_msg = mock.calls[0].messages[1].content
    assert "pie_painting" in user_msg
    assert "师姐老板这话能信吗？" in user_msg


def test_t10c_brain_negotiation_offer_whitelist_and_prefix_cache_invariance() -> None:
    """T-10c: brain validates player_move/offer_id and keeps system prompt cache-stable."""
    persona = _load_persona(ADVISOR_PATH)
    prompt = load_prompt_template(BRAIN_PROMPT_PATH)

    chat_req = _make_advisor_request()
    neg_req = parse_turn_request(
        {
            "contract_version": "0.2",
            "request_id": "req-neg-01",
            "session_id": "save-001",
            "scene": "semester_goal_meeting",
            "mode": "negotiation",
            "npc": {"npc_id": "advisor_qingjiao", "persona_ref": "advisor_qingjiao@1"},
            "state_summary": {
                "day": 20,
                "semester": 1,
                "mood": "calculating",
                "player_attrs": {"social": 6, "academic": 5},
                "relation": {"trust": 55, "satisfaction": 55},
            },
            "allowed_intents": ["conditional_accept", "deflect", "refuse"],
            "allowed_facts": [{"fact_id": "f_ccf_b_ok", "text": "年底前投出可接受 B 类"}],
            "negotiation": {
                "issue_id": "semester_paper_goal",
                "issue_summary": "本学期论文目标（当前 A 类）",
                "player_ask_id": "lower_one_tier",
                "player_ask_text": "目标降一档",
                "persuasion_band": "softening",
                "round_index": 2,
                "max_rounds": 5,
            },
            "allowed_offers": [
                {"offer_id": "b_weekly", "text": "降为 B 类，但每周汇报进度"},
            ],
            "npc_context": {
                "current_agenda": "正在赶结题报告",
                "patience_band": "medium",
                "core_memories": ["学生研一课多"],
            },
            "history": [],
            "player_input": {"kind": "text", "text": "我保证年底前投出完整稿，降成B类行吗"},
        }
    )

    # Attempt 1 emits disallowed offer_id; Attempt 2 emits valid offer_id
    bad_offer = json.dumps(
        {
            "player_move": "commit",
            "intent": "conditional_accept",
            "offer_id": "b_plain",
            "revealed_fact_ids": [],
            "inner_thought": "放他一马。",
            "reply_directive": "直接降为B类",
        },
        ensure_ascii=False,
    )
    good_offer = json.dumps(
        {
            "player_move": "commit",
            "intent": "conditional_accept",
            "offer_id": "b_weekly",
            "revealed_fact_ids": ["f_ccf_b_ok"],
            "inner_thought": "每周汇报盯着进度，B类也行。",
            "reply_directive": "降为B类；必须每周汇报",
        },
        ensure_ascii=False,
    )
    chat_ok = json.dumps(
        {
            "player_move": "bargain",
            "intent": "deflect",
            "offer_id": None,
            "revealed_fact_ids": [],
            "inner_thought": "闲聊不谈目标。",
            "reply_directive": "岔开话题；让来办公室谈",
        },
        ensure_ascii=False,
    )
    mock = MockLLMClient([chat_ok, bad_offer, good_offer])
    router = _make_router(mock)

    d_chat = run_brain(chat_req, persona, router, prompt)
    d_neg = run_brain(neg_req, persona, router, prompt)

    assert d_chat.status == "ok"
    assert d_chat.offer_id is None
    assert d_neg.status == "ok"
    assert d_neg.player_move == "commit"
    assert d_neg.offer_id == "b_weekly"
    assert d_neg.attempts == 2

    # Prefix cache invariant: system message is byte-identical between chat and negotiation+context
    assert mock.calls[0].messages[0].content == mock.calls[1].messages[0].content
    assert "正在赶结题报告" in mock.calls[1].messages[1].content
    assert "b_weekly" in mock.calls[1].messages[1].content

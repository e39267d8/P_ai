"""Integration and unit tests for pipeline.mouth using MockLLMClient (zero real API calls)."""

import json
from pathlib import Path

import pytest

from gradsim_ai.contracts import (
    ErrorCode,
    HistoryMessage,
    PersonaCard,
    ProviderConfigError,
    ProviderContentBlocked,
    SpeechConstraints,
    TurnRequest,
    UpstreamError,
    parse_turn_request,
)
from gradsim_ai.llm_gateway import LLMRouter, MockLLMClient, TokenUsage, load_gateway_config
from gradsim_ai.pipeline import (
    BrainDecision,
    load_prompt_template,
    run_mouth,
    select_fallback_line,
    select_prefill_starter,
    select_target_bubble_count,
    split_and_constrain_bubbles,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
MOUTH_PROMPT_PATH = REPO_ROOT / "prompts" / "mouth_base.v1.md"
TEST_CONFIG_PATH = REPO_ROOT / "config" / "models.test.json"
ADVISOR_PATH = REPO_ROOT / "content" / "personas" / "advisor_qingjiao.v1.json"


def _load_advisor() -> PersonaCard:
    return PersonaCard.model_validate(json.loads(ADVISOR_PATH.read_text(encoding="utf-8")))


def _make_request(
    *,
    request_id: str = "req-mouth-001",
    mood: str = "impatient",
    history: list[dict[str, str]] | None = None,
) -> TurnRequest:
    return parse_turn_request(
        {
            "contract_version": "0.2",
            "request_id": request_id,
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
            "allowed_intents": ["refuse", "pressure", "conditional_accept", "deflect"],
            "allowed_facts": [
                {"fact_id": "f_approved_ddl", "text": "年底前必须投出去"},
                {"fact_id": "f_unapproved_secret", "text": "绝不能让嘴巴看到的未批准事实"},
            ],
            "history": history or [],
            "player_input": {"kind": "text", "text": "老师，B类行不行？"},
        }
    )


def _make_decision(
    *,
    status: str = "ok",
    intent: str = "refuse",
    offer_id: str | None = None,
    revealed_fact_ids: list[str] | None = None,
    content_blocked: bool = False,
    error_code: ErrorCode | None = None,
    degrade_reason: str | None = None,
) -> BrainDecision:
    return BrainDecision(
        status="ok" if status == "ok" else "degraded",
        player_move="bargain" if status == "ok" else None,
        intent=intent,
        offer_id=offer_id if status == "ok" else None,
        revealed_fact_ids=revealed_fact_ids or [],
        inner_thought="别跟我讨价还价，先把图交上来。",
        reply_directive="拒绝降标；催进度；要今晚发图",
        content_blocked=content_blocked,
        degrade_reason=degrade_reason,
        error_code=error_code,
        attempts=1,
        model="mock-brain-v1",
        prompt_version="brain_base@1",
        usage=TokenUsage(tokens_in=200, tokens_out=40),
        cost_estimate=0.001,
        latency_ms=10,
    )


def _make_router(mock: MockLLMClient) -> LLMRouter:
    cfg = load_gateway_config(TEST_CONFIG_PATH)
    return LLMRouter(cfg, clients={"mock_default": mock})


def test_p1_system_prompt_is_byte_identical_across_intents_and_moods() -> None:
    """P1 acceptance: same persona under different intents/moods emits identical system prompt."""
    persona = _load_advisor()
    prompt = load_prompt_template(MOUTH_PROMPT_PATH)
    mock = MockLLMClient(["别扯了\n今晚发我", "行吧\n年底前投出去", "图呢？"])
    router = _make_router(mock)

    out_refuse = run_mouth(
        _make_request(request_id="req-1", mood="angry"),
        persona,
        _make_decision(intent="refuse"),
        router,
        prompt,
        prefill_probability=0.0,
    )
    out_cond = run_mouth(
        _make_request(request_id="req-2", mood="calculating"),
        persona,
        _make_decision(intent="conditional_accept", revealed_fact_ids=["f_approved_ddl"]),
        router,
        prompt,
        prefill_probability=0.0,
    )
    out_pressure = run_mouth(
        _make_request(request_id="req-3", mood="anxious"),
        persona,
        _make_decision(intent="pressure"),
        router,
        prompt,
        prefill_probability=0.0,
    )

    assert out_refuse.status == "ok"
    assert out_cond.status == "ok"
    assert out_pressure.status == "ok"

    sys_1 = mock.calls[0].messages[0].content
    sys_2 = mock.calls[1].messages[0].content
    sys_3 = mock.calls[2].messages[0].content
    assert sys_1 == sys_2 == sys_3
    assert "例 1" in sys_1
    assert f"例 {len(persona.sample_dialogues)}" in sys_1

    # User prompts specify per-turn reference examples and isolate unapproved facts
    user_2 = mock.calls[1].messages[1].content
    assert "本轮重点参考：例 " in user_2
    assert "年底前必须投出去" in user_2
    assert "绝不能让嘴巴看到的未批准事实" not in user_2
    assert "绝不能让嘴巴看到的未批准事实" not in sys_2


def test_p2_prefill_probability_avoids_repetition_and_never_double_prefixes() -> None:
    """P2-1: prefill skips recent NPC starters, respects configured probability, no double-join."""
    persona = _load_advisor()
    prompt = load_prompt_template(MOUTH_PROMPT_PATH)

    # 1. Probability gating around 60% across 100 distinct request_ids
    hits = 0
    for i in range(100):
        picked = select_prefill_starter(
            persona,
            intent="pressure",
            history=[],
            seed_key=f"req-prob-{i}",
            prefill_probability=0.6,
        )
        if picked is not None:
            hits += 1
    assert 40 <= hits <= 80

    # 2. Avoid repeating starters used in recent NPC turns
    starters = persona.prefill_starters["pressure"]
    recent_history = [
        HistoryMessage(speaker="npc", text=f"{starters[0]}怎么还没发"),
        HistoryMessage(speaker="npc", text=f"{starters[1]}你看看几点了"),
        HistoryMessage(speaker="npc", text=f"{starters[2]}直接发图"),
    ]
    picked_fresh = select_prefill_starter(
        persona,
        intent="pressure",
        history=recent_history,
        seed_key="req-anti-repeat",
        prefill_probability=1.0,
    )
    assert picked_fresh == starters[3]

    # 3. MockLLM returns full text (prefix + continuation); mouth MUST NOT prepend prefix twice
    mock = MockLLMClient(["别拿研一当借口\n今晚发我"], prefill_mode="deepseek_prefix")
    out = run_mouth(
        _make_request(request_id="req-prefill-full"),
        persona,
        _make_decision(intent="refuse"),
        _make_router(mock),
        prompt,
        prefill_probability=1.0,
    )
    assert out.prefill_used is not None
    assert out.prefill_applied is True
    assert out.messages[0].text.startswith(out.prefill_used)
    assert not out.messages[0].text.startswith(out.prefill_used + out.prefill_used)
    assert len(out.messages) == 2


def test_p2_overlong_bubble_splits_first_then_punct_truncates_then_hard_truncates() -> None:
    """P2-3 & P2-4: newline-only splitting, split-into-two > punct truncate > hard truncate."""
    constraints = SpeechConstraints(max_chars_per_bubble=20, max_bubbles=3)

    # 1. Overlong line with punctuation and room in max_bubbles -> split into 2, truncated=False
    split_msgs, split_trunc = split_and_constrain_bubbles(
        "周明远：你忙了一整周图都没画，明早九点前把曲线发我。",
        display_name="周明远",
        constraints=constraints,
    )
    assert split_trunc is False
    assert len(split_msgs) == 2
    assert all(len(m.text) <= 20 for m in split_msgs)
    assert not split_msgs[0].text.startswith("周明远")

    # 2. Bubble quota full but sentence-end punctuation exists -> natural truncate, truncated=False
    one_bubble_constraints = SpeechConstraints(max_chars_per_bubble=20, max_bubbles=1)
    punct_msgs, punct_trunc = split_and_constrain_bubbles(
        "别跟我绕弯子！后面还有一长串超过二十字的多余解释内容。",
        display_name="周明远",
        constraints=one_bubble_constraints,
    )
    assert punct_trunc is False
    assert len(punct_msgs) == 1
    assert punct_msgs[0].text == "别跟我绕弯子！"

    # 3. No punctuation at all and over max_chars -> hard truncate and truncated=True
    hard_msgs, hard_trunc = split_and_constrain_bubbles(
        "这是一句没有任何标点符号而且故意写得非常非常长的超长微信消息内容",
        display_name="周明远",
        constraints=one_bubble_constraints,
    )
    assert hard_trunc is True
    assert len(hard_msgs) == 1
    assert len(hard_msgs[0].text) == 20


def test_brain_degraded_short_circuits_mouth_with_zero_llm_calls() -> None:
    persona = _load_advisor()
    prompt = load_prompt_template(MOUTH_PROMPT_PATH)
    mock = MockLLMClient(["should never be called"])
    degraded_brain = _make_decision(
        status="degraded",
        intent="deflect",
        content_blocked=True,
        degrade_reason="provider_content_blocked",
    )

    out = run_mouth(
        _make_request(request_id="req-short-circuit"),
        persona,
        degraded_brain,
        _make_router(mock),
        prompt,
    )
    assert out.status == "degraded"
    assert out.attempts == 0
    assert out.cost_estimate == 0.0
    assert out.content_blocked is True
    assert out.messages[0].text in persona.fallback_lines["content_blocked"]
    assert len(mock.calls) == 0


def test_p2_fallback_rotation_and_mouth_error_handling() -> None:
    persona = _load_advisor()
    prompt = load_prompt_template(MOUTH_PROMPT_PATH)

    # Fallback rotation avoids recently used content_blocked line
    first_fb = select_fallback_line(
        persona,
        intent="deflect",
        content_blocked=True,
        history=[],
        seed_key="req-fb-1",
    )
    second_fb = select_fallback_line(
        persona,
        intent="deflect",
        content_blocked=True,
        history=[HistoryMessage(speaker="npc", text=first_fb)],
        seed_key="req-fb-1",
    )
    assert second_fb != first_fb
    assert second_fb in persona.fallback_lines["content_blocked"]

    # Mouth hits ProviderContentBlocked -> degraded content_blocked with no error_code
    mock_block = MockLLMClient([ProviderContentBlocked("filtered", provider_code="content_filter")])
    out_block = run_mouth(
        _make_request(request_id="req-m-block"),
        persona,
        _make_decision(intent="refuse"),
        _make_router(mock_block),
        prompt,
        rewrite_hint="上一版太像客服，请更短更冲。",
    )
    assert out_block.status == "degraded"
    assert out_block.content_blocked is True
    assert out_block.error_code is None
    assert "上一版太像客服" in mock_block.calls[0].messages[1].content

    # Mouth hits UpstreamError -> degraded with AI_TIMEOUT
    mock_timeout = MockLLMClient(
        [
            UpstreamError(ErrorCode.AI_TIMEOUT, "t1"),
            UpstreamError(ErrorCode.AI_TIMEOUT, "t2"),
        ]
    )
    out_timeout = run_mouth(
        _make_request(request_id="req-m-timeout"),
        persona,
        _make_decision(intent="refuse"),
        _make_router(mock_timeout),
        prompt,
    )
    assert out_timeout.status == "degraded"
    assert out_timeout.error_code is ErrorCode.AI_TIMEOUT
    assert out_timeout.messages[0].text in persona.fallback_lines["default"]

    # Mouth empty output -> degraded with AI_OUTPUT_INVALID
    mock_empty = MockLLMClient(["   \n  "])
    out_empty = run_mouth(
        _make_request(request_id="req-m-empty"),
        persona,
        _make_decision(intent="refuse"),
        _make_router(mock_empty),
        prompt,
        prefill_probability=0.0,
    )
    assert out_empty.status == "degraded"
    assert out_empty.error_code is ErrorCode.AI_OUTPUT_INVALID

    # ProviderConfigError MUST propagate
    mock_cfg = MockLLMClient([ProviderConfigError("HTTP 401")])
    with pytest.raises(ProviderConfigError):
        run_mouth(
            _make_request(request_id="req-m-cfg"),
            persona,
            _make_decision(intent="refuse"),
            _make_router(mock_cfg),
            prompt,
        )


def test_prefill_window_counts_npc_turns_and_user_prompt_lists_recent_npc_lines() -> None:
    """Bug fix: anti-repetition spans 3 full NPC turns and frames catchphrases as seasoning."""
    persona = _load_advisor()
    prompt = load_prompt_template(MOUTH_PROMPT_PATH)

    # 3 previous NPC turns, each with 3 bubbles (9 NPC messages total)
    multi_bubble_history: list[dict[str, str]] = [
        {"speaker": "player", "text": "老师好"},
        {"speaker": "npc", "text": "不是，先别客套"},
        {"speaker": "npc", "text": "年底 A 类记着没"},
        {"speaker": "npc", "text": "今晚发我"},
        {"speaker": "player", "text": "我最近很累"},
        {"speaker": "npc", "text": "？"},
        {"speaker": "npc", "text": "累不累先放一边"},
        {"speaker": "npc", "text": "今晚十点发进展"},
        {"speaker": "player", "text": "通融一下吧"},
        {"speaker": "npc", "text": "别跟我绕，少废话"},
        {"speaker": "npc", "text": "少一句废话多一组数据"},
        {"speaker": "npc", "text": "再拖我换人"},
    ]

    # For 'pressure', starters are ["？", "不是，", "别跟我绕，", "图呢？"].
    # Turns 1..3 used the first three -> only "图呢？" remains fresh across 3 turns.
    history_models = _make_request(history=multi_bubble_history).history
    for idx in range(10):
        picked = select_prefill_starter(
            persona,
            intent="pressure",
            history=history_models,
            seed_key=f"turn-window-{idx}",
            prefill_probability=1.0,
        )
        assert picked == "图呢？"

    # System prompt frames catchphrases as seasoning (not "高频口癖")
    # and user prompt explicitly lists recent NPC lines to avoid repeating.
    mock = MockLLMClient(["今晚把消融表补齐"])
    out = run_mouth(
        _make_request(request_id="req-anti-repeat", history=multi_bubble_history),
        persona,
        _make_decision(intent="pressure"),
        _make_router(mock),
        prompt,
        prefill_probability=0.0,
    )
    assert out.status == "ok"
    sys_msg = mock.calls[0].messages[0].content
    user_msg = mock.calls[0].messages[1].content
    assert "高频口癖" not in sys_msg
    assert "调味料" in sys_msg
    assert "你最近已经说过的话" in user_msg
    assert "今晚十点发进展" in user_msg
    assert "不是，先别客套" in user_msg


def test_t10c_mouth_isolates_unchosen_offers_and_keeps_system_prompt_cache_stable() -> None:
    """T-10c: mouth only sees chosen offer_id text and keeps system prompt byte-identical."""
    persona = _load_advisor()
    prompt = load_prompt_template(MOUTH_PROMPT_PATH)

    chat_req = _make_request(request_id="req-m-chat")
    neg_req = parse_turn_request(
        {
            "contract_version": "0.2",
            "request_id": "req-m-neg",
            "session_id": "save-001",
            "scene": "semester_goal_meeting",
            "mode": "negotiation",
            "npc": {"npc_id": "advisor_qingjiao", "persona_ref": "advisor_qingjiao@1"},
            "state_summary": {
                "day": 20,
                "semester": 1,
                "mood": "calculating",
                "player_attrs": {"social": 6},
                "relation": {"trust": 55},
            },
            "allowed_intents": ["conditional_accept", "refuse"],
            "allowed_facts": [],
            "negotiation": {
                "issue_id": "semester_paper_goal",
                "issue_summary": "学期论文目标",
                "player_ask_id": "lower_one_tier",
                "player_ask_text": "降一档",
                "persuasion_band": "considering",
                "round_index": 3,
                "max_rounds": 5,
                "played_chips": [
                    {
                        "chip_id": "experiment_progress",
                        "label": "实验进展截图",
                        "summary": "主方法已超过基线 1.5%",
                    }
                ],
            },
            "allowed_offers": [
                {"offer_id": "b_weekly", "text": "降为 B 类，但每周汇报进度"},
                {"offer_id": "b_plain", "text": "无条件降为 B 类绝不泄露给嘴巴"},
            ],
            "npc_context": {
                "current_agenda": "晚上要去学院开会",
                "patience_band": "low",
                "bible_topic_chunks": [{"topic": "考核", "content": "明年面临考核"}],
            },
            "history": [],
            "player_input": {"kind": "text", "text": "我保证年底投出去"},
        }
    )

    mock = MockLLMClient(["闲聊别提改目标", "行，B类可以，每周汇报进度"])
    router = _make_router(mock)
    run_mouth(
        chat_req,
        persona,
        _make_decision(intent="refuse"),
        router,
        prompt,
        prefill_probability=0.0,
    )
    run_mouth(
        neg_req,
        persona,
        _make_decision(intent="conditional_accept", offer_id="b_weekly"),
        router,
        prompt,
        prefill_probability=0.0,
    )

    # System prompt remains byte-identical across chat and negotiation+npc_context
    assert mock.calls[0].messages[0].content == mock.calls[1].messages[0].content
    chat_user = mock.calls[0].messages[1].content
    neg_user = mock.calls[1].messages[1].content
    assert "严禁对论文目标、任务、实习许可等硬性要求许下具体承诺" in chat_user
    assert "降为 B 类，但每周汇报进度" in neg_user
    assert "无条件降为 B 类绝不泄露给嘴巴" not in neg_user
    assert "晚上要去学院开会" in neg_user
    assert "实验进展截图" in neg_user
    assert "主方法已超过基线 1.5%" in neg_user


def test_t10e_target_bubble_count_distribution_and_1_bubble_prefill_guard() -> None:
    """T-10e: weighted hash distribution covers 1/2/3 bubbles and skips standalone '?' for N=1."""
    persona = _load_advisor()
    prompt = load_prompt_template(REPO_ROOT / "prompts" / "mouth_base.v2.md")
    weights = {"1": 0.4, "2": 0.4, "3": 0.2}

    counts = {1: 0, 2: 0, 3: 0}
    for i in range(200):
        req = _make_request(request_id=f"bubble-seed-{i}")
        picked = select_target_bubble_count(req, persona, weights)
        assert picked in (1, 2, 3)
        counts[picked] += 1
    assert 55 <= counts[1] <= 105
    assert 55 <= counts[2] <= 105
    assert 20 <= counts[3] <= 65

    # Explicit request.target_bubble_count=1 skips standalone '？' prefill & injects user hint
    req_one = _make_request(request_id="req-one").model_copy(update={"target_bubble_count": 1})
    for idx in range(15):
        starter = select_prefill_starter(
            persona,
            intent="pressure",
            history=[],
            seed_key=f"one-starter-{idx}",
            prefill_probability=1.0,
            target_bubble_count=1,
        )
        assert starter != "？"

    mock = MockLLMClient(["今晚把消融图发我"])
    out = run_mouth(
        req_one,
        persona,
        _make_decision(intent="pressure"),
        _make_router(mock),
        prompt,
        prefill_probability=0.0,
    )
    assert out.target_bubble_count == 1
    assert "本轮目标气泡条数：1" in mock.calls[0].messages[1].content

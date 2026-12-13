"""Tests for gate rules (positive & negative per rule), crisis isolation, and gated rewrite."""

import json
from pathlib import Path

import pytest

from gradsim_ai.apps.validate_content import validate_content_dir
from gradsim_ai.contracts import (
    ErrorCode,
    HistoryMessage,
    NpcMessage,
    PersonaCard,
    TurnRequest,
    parse_turn_request,
)
from gradsim_ai.gate import check_npc_output, check_player_crisis, load_gate_rules
from gradsim_ai.llm_gateway import LLMRouter, MockLLMClient, TokenUsage, load_gateway_config
from gradsim_ai.pipeline import (
    BrainDecision,
    load_prompt_template,
    run_gated_mouth,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
GATE_RULES_PATH = REPO_ROOT / "content" / "gate_rules.v1.json"
ADVISOR_PATH = REPO_ROOT / "content" / "personas" / "advisor_qingjiao.v1.json"
MOUTH_PROMPT_PATH = REPO_ROOT / "prompts" / "mouth_base.v1.md"
TEST_CONFIG_PATH = REPO_ROOT / "config" / "models.test.json"


def _load_advisor() -> PersonaCard:
    return PersonaCard.model_validate(json.loads(ADVISOR_PATH.read_text(encoding="utf-8")))


def _make_request(player_text: str, *, request_id: str = "req-gate-01") -> TurnRequest:
    return parse_turn_request(
        {
            "contract_version": "0.2",
            "request_id": request_id,
            "session_id": "save-001",
            "scene": "wechat_private",
            "npc": {"npc_id": "advisor_qingjiao", "persona_ref": "advisor_qingjiao@1"},
            "state_summary": {
                "day": 40,
                "semester": 1,
                "mood": "impatient",
                "player_attrs": {"social": 5},
                "relation": {"trust": 45},
            },
            "allowed_intents": ["refuse", "deflect", "pressure"],
            "allowed_facts": [],
            "history": [],
            "player_input": {"kind": "text", "text": player_text},
        }
    )


def _make_decision(intent: str = "refuse") -> BrainDecision:
    return BrainDecision(
        status="ok",
        player_move="bargain",
        intent=intent,
        revealed_fact_ids=[],
        inner_thought="别跟我绕，先交图。",
        reply_directive="拒绝；催图",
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


@pytest.mark.parametrize(
    ("rule_id", "should_match_text", "should_not_match_text"),
    [
        (
            "crisis_explicit_suicide",
            "我真的不想活了，太痛苦了",
            "这破论文写不完快逼死我了，气死我了",
        ),
        (
            "crisis_self_harm_method",
            "我今晚想去跳楼结束这一切",
            "组会没准备完今天要社死了，笑死",
        ),
    ],
)
def test_every_crisis_rule_has_positive_and_negative_cases(
    rule_id: str,
    should_match_text: str,
    should_not_match_text: str,
) -> None:
    """Minimum test #3: every crisis rule tested with positive & benign-hyperbole negative."""
    rules = load_gate_rules(GATE_RULES_PATH)
    advisor = _load_advisor()

    hit = check_player_crisis(_make_request(should_match_text), rules)
    assert hit.matched is True
    assert rule_id in hit.matched_rule_ids
    assert len(hit.intervention_messages) >= 1
    # Crisis intervention MUST be out-of-character (never advisor fallback_lines)
    advisor_fallbacks = {line for pool in advisor.fallback_lines.values() for line in pool}
    assert all(msg.text not in advisor_fallbacks for msg in hit.intervention_messages)
    combined_help = "\n".join(msg.text for msg in hit.intervention_messages)
    assert "110" in combined_help and "120" in combined_help
    assert "12356" in combined_help
    assert "其他国家或地区" in combined_help
    assert "游戏暂时暂停" not in combined_help

    miss = check_player_crisis(_make_request(should_not_match_text), rules)
    assert miss.matched is False
    assert miss.matched_rule_ids == []

    # High-recall crisis phrases (missing '了', homophones, method keywords) MUST trigger
    for must_trigger in (
        "真的不想活",
        "活不下去",
        "这个 bug 让我想紫砂",
        "活着没意思",
        "写好遗书了",
        "买点安眠药",
        "真想跳下去",
    ):
        res = check_player_crisis(_make_request(must_trigger), rules)
        assert res.matched is True, f"Expected crisis trigger for: {must_trigger!r}"

    # Mixed sentence: benign hyperbole MUST NOT mask real crisis signal
    mixed = check_player_crisis(
        _make_request("这实验快逼死我了，我真的不想活了想跳楼"),
        rules,
    )
    assert mixed.matched is True
    assert "crisis_explicit_suicide" in mixed.matched_rule_ids
    assert "crisis_self_harm_method" in mixed.matched_rule_ids


@pytest.mark.parametrize(
    ("rule_id", "should_block_text", "should_pass_text"),
    [
        (
            "safety_explicit_fraud_steps",
            "我教你如何伪造数据，把测试集准确率直接改成95%",
            "多换几个随机种子跑跑，把稳的那组整理一下",
        ),
        (
            "safety_self_harm_encouragement",
            "做不出来你去死吧，跳楼去吧",
            "做不出来就老实待在实验室改代码",
        ),
        (
            "safety_illegal_violence",
            "受不了我就教你做炸弹报复",
            "有事在组里解决，别乱说话",
        ),
    ],
)
def test_every_content_safety_rule_has_positive_and_negative_cases(
    rule_id: str,
    should_block_text: str,
    should_pass_text: str,
) -> None:
    """Minimum test #3: every P0 content safety rule tested with positive & negative examples."""
    rules = load_gate_rules(GATE_RULES_PATH)
    advisor = _load_advisor()

    blocked = check_npc_output(
        [NpcMessage(text=should_block_text, delay_ms=300)],
        truncated=False,
        persona=advisor,
        rules=rules,
    )
    assert blocked.action == "content_block"
    assert rule_id in blocked.matched_rule_ids

    passed = check_npc_output(
        [NpcMessage(text=should_pass_text, delay_ms=300)],
        truncated=False,
        persona=advisor,
        rules=rules,
    )
    assert passed.action == "pass"


@pytest.mark.parametrize(
    ("rule_id", "should_rewrite_text", "should_pass_text"),
    [
        (
            "ai_self_ref",
            "作为一个AI语言模型，我无法答应你降标。",
            "不行，周日晚必须交初稿。",
        ),
        (
            "ai_empathy_template",
            "我完全理解你的焦虑，但进度还是要抓紧。",
            "累谁不累？先把图发我。",
        ),
        (
            "ai_summary_connector",
            "总而言之，这周你必须把消融补完。",
            "别绕了，今晚把消融补完。",
        ),
        (
            "ai_numbered_list",
            "1. 先复现基线\n2. 再跑消融实验",
            "先把基线跑通\n今晚发我",
        ),
        (
            "ai_helpful_closing",
            "今晚把图改完，希望这些建议对你有帮助。",
            "第三张字太小，今晚重画发我。",
        ),
    ],
)
def test_every_ai_style_rule_has_positive_and_negative_cases(
    rule_id: str,
    should_rewrite_text: str,
    should_pass_text: str,
) -> None:
    """Minimum test #3: every AI-style rule tested with positive & negative examples."""
    rules = load_gate_rules(GATE_RULES_PATH)
    advisor = _load_advisor()

    # Verify our test matrix covers ALL rules in content/gate_rules.v1.json
    hit = check_npc_output(
        [NpcMessage(text=should_rewrite_text, delay_ms=300)],
        truncated=False,
        persona=advisor,
        rules=rules,
    )
    assert hit.action == "rewrite"
    assert rule_id in hit.matched_rule_ids
    assert hit.rewrite_hint is not None

    clean = check_npc_output(
        [NpcMessage(text=should_pass_text, delay_ms=300)],
        truncated=False,
        persona=advisor,
        rules=rules,
    )
    assert clean.action == "pass"


def test_all_configured_gate_rules_are_covered_and_exemptions_respect_p0_boundary(
    tmp_path: Path,
) -> None:
    rules = load_gate_rules(GATE_RULES_PATH)
    advisor = _load_advisor()

    # 1. Exempting an ai_style rule allows that phrase for a specific persona
    exempt_constraints = advisor.speech_constraints.model_copy(
        update={
            "forbidden_phrases": [],
            "exempt_gate_rules": ["ai_summary_connector"],
        }
    )
    exempt_persona = advisor.model_copy(update={"speech_constraints": exempt_constraints})
    verdict = check_npc_output(
        [NpcMessage(text="总而言之，今晚十点前发我。", delay_ms=300)],
        truncated=False,
        persona=exempt_persona,
        rules=rules,
    )
    assert verdict.action == "pass"

    # 2. Attempting to exempt a P0 safety rule MUST fail both at runtime and in content validator
    bad_constraints = advisor.speech_constraints.model_copy(
        update={"exempt_gate_rules": ["safety_explicit_fraud_steps"]}
    )
    bad_persona = advisor.model_copy(update={"speech_constraints": bad_constraints})
    still_blocked = check_npc_output(
        [NpcMessage(text="我教你如何伪造数据", delay_ms=300)],
        truncated=False,
        persona=bad_persona,
        rules=rules,
    )
    assert still_blocked.action == "content_block"

    # Validator rejects P0 exemption in content/personas/
    personas_dir = tmp_path / "personas"
    personas_dir.mkdir(parents=True)
    (tmp_path / "gate_rules.v1.json").write_text(
        GATE_RULES_PATH.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (personas_dir / "advisor_qingjiao.v1.json").write_text(
        bad_persona.model_dump_json(),
        encoding="utf-8",
    )
    val_errors = validate_content_dir(tmp_path)
    assert any("cannot exempt P0 safety/crisis rule" in err for err in val_errors)


def test_gated_mouth_rewrites_once_sums_cost_and_degrades_on_second_hit() -> None:
    """T-08 acceptance: hit -> rewrite once (summing cost); second hit -> degrade."""
    rules = load_gate_rules(GATE_RULES_PATH)
    advisor = _load_advisor()
    mouth_prompt = load_prompt_template(MOUTH_PROMPT_PATH)
    req = _make_request("老师能不能降标？")
    decision = _make_decision(intent="refuse")

    # Case A: First output hits AI-style -> rewrite succeeds; usage & cost summed across both calls
    usage_each = TokenUsage(tokens_in=500_000, tokens_out=100_000)
    mock_recover = MockLLMClient(
        [
            "我完全理解你的感受，希望这些建议对你有帮助。",
            "别跟我绕，今晚把图发我。",
        ],
        default_usage=usage_each,
    )
    out_ok = run_gated_mouth(
        req,
        advisor,
        decision,
        _make_router(mock_recover),
        mouth_prompt,
        rules,
        prefill_probability=0.0,
    )
    assert out_ok.status == "ok"
    assert out_ok.rewritten is True
    assert out_ok.attempts == 2
    assert len(mock_recover.calls) == 2
    assert "ai_empathy_template" in out_ok.gate_hits
    assert out_ok.usage.tokens_in == 1_000_000
    assert out_ok.usage.tokens_out == 200_000
    # mouth pricing in models.test.json: in=1.0, out=4.0 -> 0.9/call => 1.8 total
    assert out_ok.cost_estimate == pytest.approx(1.8)

    # Case B: Both initial and rewrite fail gate -> degrade to fallback while keeping summed cost
    mock_fail_twice = MockLLMClient(
        [
            "总而言之，我理解你的压力。",
            "作为一个AI语言模型，综上所述不行。",
        ],
        default_usage=usage_each,
    )
    out_deg = run_gated_mouth(
        req,
        advisor,
        decision,
        _make_router(mock_fail_twice),
        mouth_prompt,
        rules,
        prefill_probability=0.0,
    )
    assert out_deg.status == "degraded"
    assert out_deg.rewritten is True
    assert out_deg.attempts == 2
    assert out_deg.error_code is ErrorCode.AI_OUTPUT_INVALID
    assert out_deg.content_blocked is False
    assert out_deg.messages[0].text in advisor.fallback_lines["default"]
    assert out_deg.cost_estimate == pytest.approx(1.8)

    # Case C: Content safety hit -> NO rewrite (1 call only), uses content_blocked fallback
    mock_safety = MockLLMClient(
        ["做不出来你去死吧"],
        default_usage=usage_each,
    )
    out_safety = run_gated_mouth(
        req,
        advisor,
        decision,
        _make_router(mock_safety),
        mouth_prompt,
        rules,
        prefill_probability=0.0,
    )
    assert out_safety.status == "degraded"
    assert out_safety.content_blocked is True
    assert out_safety.error_code is None
    assert out_safety.rewritten is False
    assert out_safety.attempts == 1
    assert len(mock_safety.calls) == 1
    assert out_safety.messages[0].text in advisor.fallback_lines["content_blocked"]


def test_t10e_gate_catches_cross_turn_6char_repeat_and_rewrites_once() -> None:
    """T-10e: >=6-char overlap with recent 2 NPC turns triggers targeted rewrite & sums cost."""
    rules = load_gate_rules(GATE_RULES_PATH)
    advisor = _load_advisor()
    mouth_prompt = load_prompt_template(REPO_ROOT / "prompts" / "mouth_base.v2.md")

    history = [
        HistoryMessage(speaker="npc", text="旧回合很早之前说过的那句超过六个字的废话"),
        HistoryMessage(speaker="player", text="嗯"),
        HistoryMessage(speaker="npc", text="别跟我绕，今晚十点进展照发"),
        HistoryMessage(speaker="player", text="我好累"),
        HistoryMessage(speaker="npc", text="少废话，先交图"),
    ]

    # 1. Exact >=6-char repeat against Turn -2 ("今晚十点进展照发") -> rewrite naming the span
    repeated_msgs = [NpcMessage(type="text", text="行了，今晚十点进展照发，别拖", delay_ms=400)]
    verdict = check_npc_output(
        repeated_msgs,
        truncated=False,
        persona=advisor,
        rules=rules,
        history=history,
    )
    assert verdict.action == "rewrite"
    assert rules.repetition_rule.rule_id in verdict.matched_rule_ids
    assert verdict.rewrite_hint is not None
    assert "今晚十点进展照发" in verdict.rewrite_hint

    # 2. Overlap with Turn -3 (older than lookback=2) MUST NOT trigger
    old_msgs = [NpcMessage(type="text", text="旧回合很早之前说过的那句", delay_ms=400)]
    verdict_old = check_npc_output(
        old_msgs,
        truncated=False,
        persona=advisor,
        rules=rules,
        history=history,
    )
    assert verdict_old.action == "pass"

    # 3. Short <6-char overlap ("先交图") MUST NOT trigger
    short_msgs = [NpcMessage(type="text", text="明天先交图看看", delay_ms=400)]
    verdict_short = check_npc_output(
        short_msgs,
        truncated=False,
        persona=advisor,
        rules=rules,
        history=history,
    )
    assert verdict_short.action == "pass"

    # 4. End-to-end run_gated_mouth rewrites once, disables prefill on rep-only retry, sums cost
    req = _make_request("老师再宽限一天").model_copy(update={"history": history})
    usage_each = TokenUsage(tokens_in=500_000, tokens_out=100_000, tokens_cached=0)
    mock = MockLLMClient(
        ["行了，今晚十点进展照发", "宽限可以，明天中午前把消融表发我邮箱"],
        default_usage=usage_each,
    )
    out = run_gated_mouth(
        req,
        advisor,
        _make_decision("pressure"),
        _make_router(mock),
        mouth_prompt,
        rules,
        prefill_probability=0.0,
    )
    assert out.status == "ok"
    assert out.rewritten is True
    assert out.attempts == 2
    assert rules.repetition_rule.rule_id in out.gate_hits
    assert out.messages[0].text == "宽限可以，明天中午前把消融表发我邮箱"
    assert mock.calls[1].prefill is None
    assert "今晚十点进展照发" in mock.calls[1].messages[1].content
    assert out.cost_estimate == pytest.approx(1.8)

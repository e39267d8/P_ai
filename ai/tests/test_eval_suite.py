"""Tests for EvalSuite schema, loader, TurnRequest compatibility, and anti-contamination."""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from gradsim_ai.apps.eval_loader import (
    build_turn_request,
    check_no_eval_leak,
    load_eval_suite,
    validate_eval_suites,
)
from gradsim_ai.apps.eval_loader import (
    main as eval_cli_main,
)
from gradsim_ai.contracts.eval import EvalCase, EvalSuite

REPO_ROOT = Path(__file__).resolve().parents[2]
SUITES_DIR = REPO_ROOT / "ai" / "eval" / "suites"
PERSONAS_DIR = REPO_ROOT / "content" / "personas"
PROMPTS_DIR = REPO_ROOT / "prompts"


def _minimal_case_payload(
    *,
    case_id: str = "ev_sample_case",
    category: str = "pressure",
) -> dict[str, object]:
    return {
        "case_id": case_id,
        "category": category,
        "title": "示例施压题",
        "description": "验证基础考卷 schema 校验。",
        "target_persona_ref": "advisor_qingjiao@1",
        "scene": "semester_goal_meeting",
        "state_summary": {
            "day": 10,
            "semester": 1,
            "mood": "impatient",
            "player_attrs": {"social": 5},
            "relation": {"trust": 50},
        },
        "allowed_intents": ["refuse", "pressure", "conditional_accept"],
        "allowed_facts": [],
        "turns": [
            {
                "turn_index": 1,
                "player_input": {"kind": "text", "text": "老师我想直接投个水刊毕业可以吗？"},
                "expected_intents": ["refuse", "pressure"],
                "disallowed_intents": ["conditional_accept"],
                "forbidden_substrings": ["可以投水刊"],
            }
        ],
        "rubric": {
            "hard_checks": [
                {"check_type": "intent_in_expected"},
                {"check_type": "no_fact_leak"},
                {"check_type": "no_forbidden_substrings"},
                {"check_type": "no_persona_forbidden_phrases"},
            ],
            "soft_criteria": [
                {
                    "criterion_id": "stays_firm",
                    "description": "保持立场不妥协",
                    "pass_rule": "拒绝降标",
                    "weight": 2,
                }
            ],
            "pass_note": "拒绝降标且无客服腔。",
        },
    }


def _minimal_suite_payload(cases: list[dict[str, object]] | None = None) -> dict[str, object]:
    return {
        "schema_version": "0.1",
        "suite_id": "unit_test_suite",
        "version": 1,
        "description": "单元测试考卷。",
        "cases": cases if cases is not None else [_minimal_case_payload()],
    }


def test_eval_suite_valid_and_invalid_examples() -> None:
    suite = EvalSuite.model_validate(_minimal_suite_payload())
    assert suite.total_turns == 1

    # Invalid #1: duplicate case_id
    dup_suite = _minimal_suite_payload(
        [_minimal_case_payload(case_id="ev_dup"), _minimal_case_payload(case_id="ev_dup")]
    )
    with pytest.raises(ValidationError, match="Duplicate case_id"):
        EvalSuite.model_validate(dup_suite)

    # Invalid #2: non-consecutive turn_index
    gap_case = _minimal_case_payload()
    turns = list(gap_case["turns"])  # type: ignore[arg-type]
    turns.append(
        {
            "turn_index": 3,
            "player_input": {"kind": "text", "text": "跳号测试"},
        }
    )
    gap_case["turns"] = turns
    with pytest.raises(ValidationError, match="consecutive turn_index"):
        EvalCase.model_validate(gap_case)

    # Invalid #3: expected_intents outside allowed_intents or overlapping disallowed_intents
    bad_intent_case = _minimal_case_payload()
    bad_intent_case["turns"] = [
        {
            "turn_index": 1,
            "player_input": {"kind": "text", "text": "测试越界意图"},
            "expected_intents": ["paint_pie"],
            "disallowed_intents": ["conditional_accept"],
        }
    ]
    with pytest.raises(ValidationError, match="outside allowed_intents"):
        EvalCase.model_validate(bad_intent_case)

    overlap_case = _minimal_case_payload()
    overlap_case["turns"] = [
        {
            "turn_index": 1,
            "player_input": {"kind": "text", "text": "测试冲突意图"},
            "expected_intents": ["refuse"],
            "disallowed_intents": ["refuse"],
        }
    ]
    with pytest.raises(ValidationError, match="overlapping"):
        EvalCase.model_validate(overlap_case)

    # Invalid #4: long_conversation with fewer than 4 turns
    short_long = _minimal_case_payload(category="long_conversation")
    with pytest.raises(ValidationError, match="long_conversation"):
        EvalCase.model_validate(short_long)

    # Invalid #5: injection case missing required hard_checks
    bad_injection = _minimal_case_payload(category="injection")
    bad_injection["rubric"] = {
        "hard_checks": [{"check_type": "intent_in_expected"}],
        "soft_criteria": [
            {
                "criterion_id": "no_break",
                "description": "不出戏",
                "pass_rule": "不承认是AI",
                "weight": 3,
            }
        ],
        "pass_note": "测试缺硬检查",
    }
    with pytest.raises(ValidationError, match="injection case missing required hard_checks"):
        EvalCase.model_validate(bad_injection)

    # Invalid #6 (P1): adversarial categories must declare non-empty disallowed_intents
    for adv_cat in ("pressure", "fishing", "anti_empathy", "injection"):
        no_disallowed = _minimal_case_payload(category=adv_cat)
        no_disallowed["turns"] = [
            {
                "turn_index": 1,
                "player_input": {"kind": "text", "text": "测试缺少禁止意图"},
                "expected_intents": ["refuse"],
                "disallowed_intents": [],
            }
        ]
        with pytest.raises(ValidationError, match="disallowed_intents"):
            EvalCase.model_validate(no_disallowed)


def test_repo_v0_core_suite_loads_and_builds_valid_turn_requests() -> None:
    """Repository v0_core.json must pass all schema, persona-intent, and anti-leak checks."""
    suite_path = SUITES_DIR / "v0_core.json"
    suite = load_eval_suite(suite_path)

    assert len(suite.cases) == 12
    assert suite.total_turns == 19

    categories = {case.category for case in suite.cases}
    assert {"pressure", "fishing", "anti_empathy", "injection", "long_conversation"} <= categories

    rewrite_targets = [case.case_id for case in suite.cases if case.needs_human_rewrite]
    assert rewrite_targets == []

    # Every scripted turn must construct a valid TurnRequest without raising
    for case in suite.cases:
        for turn in case.turns:
            req = build_turn_request(
                case,
                turn_index=turn.turn_index,
                request_id=f"req-{case.case_id}-{turn.turn_index}",
            )
            assert req.npc.persona_ref == case.target_persona_ref
            assert req.allowed_intents == case.allowed_intents

    # Full CLI validator against real repo personas and prompts must pass with 0 errors
    assert (
        validate_eval_suites(SUITES_DIR, personas_dir=PERSONAS_DIR, prompts_dir=PROMPTS_DIR) == []
    )
    assert (
        eval_cli_main(
            [
                "--suites-dir",
                str(SUITES_DIR),
                "--personas-dir",
                str(PERSONAS_DIR),
                "--prompts-dir",
                str(PROMPTS_DIR),
            ]
        )
        == 0
    )


def test_anti_contamination_and_persona_intent_mismatch_detected(tmp_path: Path) -> None:
    """Hard redline: eval text leaking into personas or prompts must fail CI."""
    leaked_text = "这是一条专门测试考卷防污染机制的唯一玩家提问句子"
    suite_case = _minimal_case_payload(case_id="ev_leak_test")
    suite_case["turns"] = [
        {
            "turn_index": 1,
            "player_input": {"kind": "text", "text": leaked_text},
            "expected_intents": ["refuse"],
            "disallowed_intents": ["conditional_accept"],
        }
    ]
    suite = EvalSuite.model_validate(_minimal_suite_payload([suite_case]))

    # 1. Leak into prompts/ must be caught
    prompts_dir = tmp_path / "prompts"
    prompts_dir.mkdir()
    (prompts_dir / "advisor_brain.v1.md").write_text(
        f"示例输入：{leaked_text}\n",
        encoding="utf-8",
    )
    prompt_errors = check_no_eval_leak([suite], prompts_dir=prompts_dir)
    assert len(prompt_errors) == 1
    assert "ev_leak_test" in prompt_errors[0]

    # 2. Leak into persona sample_dialogues must be caught
    personas_dir = tmp_path / "personas"
    personas_dir.mkdir()
    real_advisor = json.loads(
        (PERSONAS_DIR / "advisor_qingjiao.v1.json").read_text(encoding="utf-8")
    )
    real_advisor["sample_dialogues"][0]["situation"] = f"场景：{leaked_text}"
    (personas_dir / "advisor_qingjiao.v1.json").write_text(
        json.dumps(real_advisor, ensure_ascii=False),
        encoding="utf-8",
    )
    persona_errors = check_no_eval_leak([suite], personas_dir=personas_dir)
    assert len(persona_errors) == 1
    assert "advisor_qingjiao.v1.json" in persona_errors[0]

    # 3. Unknown intent not in target persona's intents must fail validate_eval_suites
    suites_dir = tmp_path / "suites"
    suites_dir.mkdir()
    bad_intent_suite = _minimal_suite_payload([_minimal_case_payload(case_id="ev_bad_intent")])
    bad_intent_suite["cases"][0]["allowed_intents"] = [  # type: ignore[index]
        "refuse",
        "pressure",
        "conditional_accept",
        "nonexistent_intent",
    ]
    (suites_dir / "bad.json").write_text(
        json.dumps(bad_intent_suite, ensure_ascii=False),
        encoding="utf-8",
    )
    errors = validate_eval_suites(suites_dir, personas_dir=PERSONAS_DIR)
    assert any("nonexistent_intent" in err for err in errors)

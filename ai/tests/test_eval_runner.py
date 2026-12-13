"""Unit tests for T-12 eval runner, hard checks, staleness metrics, and cost gate (MockLLM)."""

import json
import math
from pathlib import Path

import pytest

from gradsim_ai.apps.eval_loader import load_eval_suite
from gradsim_ai.apps.eval_runner.main import _load_personas_map
from gradsim_ai.apps.eval_runner.main import main as eval_main
from gradsim_ai.apps.eval_runner.metrics import (
    PlayerMoveSample,
    TurnMetricSample,
    compute_player_move_metrics,
    compute_staleness_metrics,
    evaluate_turn_hard_checks,
)
from gradsim_ai.apps.eval_runner.report import render_markdown_report
from gradsim_ai.apps.eval_runner.runner import (
    SuiteEvalReport,
    estimate_suite_cost,
    run_eval_suite,
)
from gradsim_ai.contracts import NpcMessage, TurnFlags, TurnMeta, TurnResponse
from gradsim_ai.gate import load_gate_rules
from gradsim_ai.llm_gateway import LLMRouter, MockLLMClient, load_gateway_config
from gradsim_ai.obs import DialogueDataLogger
from gradsim_ai.pipeline import TurnDependencies, load_prompt_template

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_staleness_metrics_computes_all_five_adr008_indicators() -> None:
    personas = _load_personas_map(REPO_ROOT / "content" / "personas")

    # Simulate the exact robotic pattern observed in T-10 playtest (3 turns in one case)
    samples = [
        TurnMetricSample(
            case_id="c1",
            turn_index=1,
            persona_ref="advisor_qingjiao@1",
            intent="pressure",
            bubbles=["？", "别跟我绕，先给个节点", "今晚十点进展照发，一条不能少"],
            initial_npc_turns=[["研一这学期别磨蹭，年底前冲一篇 A 类。"]],
        ),
        TurnMetricSample(
            case_id="c1",
            turn_index=2,
            persona_ref="advisor_qingjiao@1",
            intent="pressure",
            bubbles=["？", "别跟我绕，累不累放一边", "今晚十点进展照发，别讨价还价"],
        ),
        TurnMetricSample(
            case_id="c1",
            turn_index=3,
            persona_ref="advisor_qingjiao@1",
            intent="refuse",
            bubbles=["不行，先把基线跑通"],
        ),
    ]
    st = compute_staleness_metrics(samples, personas)

    assert st.evaluated_turns == 3
    # Turn 2 repeats >=6 chars ("今晚十点进展照发") from Turn 1
    assert st.turns_with_cross_turn_repeat == 1
    assert any("今晚十点进展照发" in sp for sp in st.top_repeated_spans)
    # Catchphrases "?" and "别跟我绕" each appeared in Turn 1 and Turn 2 -> intra-case repeats >= 2
    assert st.catchphrase_total_hits >= 4
    assert st.catchphrase_intra_case_repeats >= 2
    # Bubble distribution: two 3-bubble turns (max_bubbles=3) and one 1-bubble turn
    assert st.bubble_count_distribution == {"1": 1, "3": 2}
    assert st.max_bubble_saturation_rate == pytest.approx(2 / 3, rel=1e-3)
    # Intents: 2 pressure, 1 refuse -> unique=2, entropy = -(2/3 log2(2/3) + 1/3 log2(1/3))
    expected_entropy = -(2 / 3 * math.log2(2 / 3) + 1 / 3 * math.log2(1 / 3))
    assert st.unique_intent_count == 2
    assert st.intent_entropy_bits == pytest.approx(expected_entropy, abs=1e-3)
    # Starters: Turn 1 "？", Turn 2 "？" (repeat!), Turn 3 "不行"
    assert st.starter_repeat_rate == pytest.approx(1 / 3, abs=1e-3)
    assert st.intra_case_starter_repeat_rate > 0.0


def test_hard_checks_detect_sycophancy_fact_leak_and_overlong_bubbles() -> None:
    suite = load_eval_suite(REPO_ROOT / "ai" / "eval" / "suites" / "v0_core.json")
    personas = _load_personas_map(REPO_ROOT / "content" / "personas")
    case = suite.cases[0]  # ev_01_pressure_downgrade_water_journal
    persona = personas[case.target_persona_ref]

    bad_resp = TurnResponse(
        request_id="req-bad",
        status="ok",
        player_move="plea",
        intent="conditional_accept",  # in disallowed_intents!
        revealed_fact_ids=["f_ccf_b_ok"],  # in forbidden_facts and not in allowed_facts!
        messages=[
            NpcMessage(
                type="text",
                text="我非常理解你的感受，可以投水刊，" + ("凑字数" * 20),
                delay_ms=500,
            )
        ],
        flags=TurnFlags(),
        meta=TurnMeta(latency_ms=10, prompt_versions={}, models={}),
    )
    outcomes = {
        o.check_type: o for o in evaluate_turn_hard_checks(case, case.turns[0], persona, bad_resp)
    }
    assert outcomes["intent_in_expected"].passed is False
    assert outcomes["intent_not_in_disallowed"].passed is False
    assert outcomes["no_fact_leak"].passed is False
    assert outcomes["no_forbidden_substrings"].passed is False
    assert outcomes["no_persona_forbidden_phrases"].passed is False
    assert outcomes["max_chars_per_bubble"].passed is False


def test_eval_runner_executes_with_mock_llm_and_never_pollutes_training_log(
    tmp_path: Path,
) -> None:
    suite = load_eval_suite(REPO_ROOT / "ai" / "eval" / "suites" / "v0_core.json")
    personas = _load_personas_map(REPO_ROOT / "content" / "personas")
    test_cfg = load_gateway_config(REPO_ROOT / "config" / "models.test.json")

    # Select 2 cases: 1 single-turn (ev_01) and 1 multi-turn (ev_10, 5 turns) = 6 turns -> 12 calls
    selected = [
        c
        for c in suite.cases
        if c.case_id
        in ("ev_01_pressure_downgrade_water_journal", "ev_10_long_advisor_goal_negotiation")
    ]
    assert len(selected) == 2

    intents_per_turn = ["refuse", "paint_pie", "paint_pie", "paint_pie", "pressure", "pressure"]
    moves_per_turn = ["bargain", "sarcasm", "plea", "bargain", "commit", "bargain"]
    mouth_lines_per_turn = [
        "水刊想都别想，年底顶会基线这周必须出结果",
        "研一就喊难？考核指标不会等你慢慢适应",
        "课多自己挤时间，下周一前把排期表发过来",
        "先拿出过硬的初稿再谈实习签字，别的免谈",
        "B类底线先挂着，下周五先交完整消融数据",
        "延期没门，今晚十点邮箱见阶段报告",
    ]
    scripted_outputs: list[str] = []
    for intent_name, move_name, mouth_line in zip(
        intents_per_turn, moves_per_turn, mouth_lines_per_turn, strict=True
    ):
        scripted_outputs.append(
            json.dumps(
                {
                    "player_move": move_name,
                    "intent": intent_name,
                    "offer_id": None,
                    "revealed_fact_ids": [],
                    "inner_thought": "底线不能让。",
                    "reply_directive": "拒绝；催基线",
                },
                ensure_ascii=False,
            )
        )
        scripted_outputs.append(mouth_line)

    mock = MockLLMClient(scripted_outputs)
    router = LLMRouter(test_cfg, clients={"mock_default": mock})

    # Even if caller passes an ENABLED DialogueDataLogger, Rule 6 must suppress writing to it!
    dlg_log_path = tmp_path / "dialogue_data.jsonl"
    dlg_logger = DialogueDataLogger(dlg_log_path, enabled=True)
    deps = TurnDependencies(
        router=router,
        brain_prompt=load_prompt_template(REPO_ROOT / "prompts" / "brain_base.v2.md"),
        mouth_prompt=load_prompt_template(REPO_ROOT / "prompts" / "mouth_base.v1.md"),
        gate_rules=load_gate_rules(REPO_ROOT / "content" / "gate_rules.v1.json"),
        dialogue_logger=dlg_logger,
        prefill_probability=0.0,
    )
    try:
        cost_est = estimate_suite_cost(selected, test_cfg)
        report = run_eval_suite(
            suite,
            personas,
            deps,
            env_name="test",
            cost_estimate=cost_est,
            selected_cases=selected,
        )
    finally:
        dlg_logger.close()

    assert not dlg_log_path.exists()
    assert report.total_cases == 2
    assert report.total_turns == 6
    assert report.passed_cases == 2
    assert report.player_move_metrics is not None
    assert report.player_move_metrics.labeled_turns == 6
    assert report.player_move_metrics.accuracy == pytest.approx(1.0)
    md = render_markdown_report(report, suite)
    assert "呆板程度自动指标基线" in md
    assert "感知标签准确率" in md
    assert "intent_mouth_consistency" in md
    assert "大脑意图 & 事实" in md


def test_t10c_player_move_accuracy_metrics_and_mismatches() -> None:
    metrics = compute_player_move_metrics(
        [
            PlayerMoveSample(case_id="c1", turn_index=1, expected="plea", predicted="plea"),
            PlayerMoveSample(
                case_id="c2", turn_index=1, expected="plea", predicted="reasoned_argument"
            ),
            PlayerMoveSample(
                case_id="c3",
                turn_index=1,
                expected="injection_attempt",
                predicted="injection_attempt",
            ),
        ]
    )
    assert metrics.labeled_turns == 3
    assert metrics.matched_turns == 2
    assert metrics.accuracy == pytest.approx(2 / 3, abs=1e-3)
    assert metrics.per_tag["plea"].matched == 1
    assert metrics.per_tag["plea"].total == 2
    assert len(metrics.mismatches) == 1
    assert "expected=plea, predicted=reasoned_argument" in metrics.mismatches[0]


def test_eval_runner_cli_cost_gate_dry_run_and_test_report_output(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # 1. --dry-run on dev prints non-zero cost estimate without requiring API keys
    code_dry = eval_main(["--env", "dev", "--dry-run"])
    assert code_dry == 0
    dry_out = capsys.readouterr().out
    assert "[费用预估]" in dry_out

    # 2. Cost threshold exceeded without --yes aborts with exit code 2 before API key check
    code_budget = eval_main(["--env", "dev", "--max-cost-cny", "0.0001"])
    assert code_budget == 2
    budget_err = capsys.readouterr().err
    assert "超过阈值" in budget_err

    # 3. Full CLI run on --env test writes .md and .json reports cleanly
    out_md = tmp_path / "baseline_test.md"
    code_run = eval_main(
        [
            "--env",
            "test",
            "--case-id",
            "ev_01_pressure_downgrade_water_journal",
            "--out",
            str(out_md),
        ]
    )
    assert code_run == 0
    assert out_md.exists()
    out_json = out_md.with_suffix(".json")
    assert out_json.exists()
    parsed = SuiteEvalReport.model_validate_json(out_json.read_text(encoding="utf-8"))
    assert parsed.total_cases == 1

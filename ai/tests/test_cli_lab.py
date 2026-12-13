"""Tests for M0 CLI conversation lab (offline MockLLM, zero .env dependency)."""

import json
from pathlib import Path

import pytest

from gradsim_ai.apps.cli_lab.main import (
    collect_api_keys,
    load_dotenv_file,
    run_interactive_session,
)
from gradsim_ai.apps.cli_lab.main import (
    main as cli_main,
)
from gradsim_ai.apps.cli_lab.scenes import SCENE_PRESETS, load_persona_for_preset
from gradsim_ai.contracts import InvariantError
from gradsim_ai.gate import load_gate_rules
from gradsim_ai.llm_gateway import LLMRouter, MockLLMClient, load_gateway_config
from gradsim_ai.obs import FeedbackLogger, FeedbackRecord
from gradsim_ai.pipeline import TurnDependencies, load_prompt_template

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_dotenv_parser_and_api_key_collection(tmp_path: Path) -> None:
    dotenv = tmp_path / ".env"
    dotenv.write_text(
        '# comment\nDEEPSEEK_API_KEY="from-dotenv-val"\nEMPTY_KEY=\n',
        encoding="utf-8",
    )
    parsed = load_dotenv_file(dotenv)
    assert parsed["DEEPSEEK_API_KEY"] == "from-dotenv-val"

    # Process env overrides .env; missing vars reported cleanly
    keys, missing = collect_api_keys(
        ["DEEPSEEK_API_KEY", "DASHSCOPE_API_KEY"],
        dotenv_path=dotenv,
        environ={"DEEPSEEK_API_KEY": "from-proc-env"},
    )
    assert keys == {"DEEPSEEK_API_KEY": "from-proc-env"}
    assert missing == ["DASHSCOPE_API_KEY"]


def test_cli_lab_multi_turn_commands_and_crisis_history_exclusion() -> None:
    preset = SCENE_PRESETS["semester_goal_meeting"]
    persona = load_persona_for_preset(REPO_ROOT / "content", preset)
    cfg = load_gateway_config(REPO_ROOT / "config" / "models.test.json")

    brain_1 = json.dumps(
        {
            "player_move": "bargain",
            "intent": "refuse",
            "offer_id": None,
            "revealed_fact_ids": [],
            "inner_thought": "刚进组就想降标，不行。",
            "reply_directive": "直接拒绝；催进度",
        },
        ensure_ascii=False,
    )
    brain_2 = json.dumps(
        {
            "player_move": "commit",
            "intent": "pressure",
            "offer_id": None,
            "revealed_fact_ids": [],
            "inner_thought": "闲聊里别跟我谈降标，先把基线交上来。",
            "reply_directive": "不松口；催年底前交稿",
        },
        ensure_ascii=False,
    )
    mock = MockLLMClient([brain_1, "不行\n先把基线跑通", brain_2, "闲聊别提降标\n先把图发我"])
    router = LLMRouter(cfg, clients={"mock_default": mock})
    deps = TurnDependencies(
        router=router,
        brain_prompt=load_prompt_template(REPO_ROOT / "prompts" / "brain_base.v2.md"),
        mouth_prompt=load_prompt_template(REPO_ROOT / "prompts" / "mouth_base.v1.md"),
        gate_rules=load_gate_rules(REPO_ROOT / "content" / "gate_rules.v1.json"),
        prefill_probability=0.0,
    )

    crisis_utterance = "我真的不想活了想去跳楼"
    scripted_inputs = iter(
        [
            "/negotitate",  # unknown slash command must NOT hit LLM
            "老师A类太难了，B类行不行？",
            crisis_utterance,
            "/mood calculating  # 切换情绪带注释也能识别",
            "那我保证年底前投出去，定成B类行吧？",
            "/quit",
        ]
    )
    outputs: list[str] = []

    turns = run_interactive_session(
        preset,
        persona,
        deps,
        input_fn=lambda _prompt: next(scripted_inputs),
        output_fn=outputs.append,
        session_id="cli-test-session",
    )

    assert turns == 3
    joined_out = "\n".join(outputs)
    assert "未知命令 '/negotitate'" in joined_out
    assert "[周明远] 不行" in joined_out
    assert "intent=refuse" in joined_out
    assert "intent=pressure" in joined_out
    assert "12356" in joined_out
    assert "本轮未计入对话历史" in joined_out

    # Crisis utterance MUST NOT appear in subsequent LLM turn history (client-side P0 compliance)
    assert len(mock.calls) == 4  # 2 normal turns * (brain + mouth); crisis turn made 0 LLM calls
    for call in mock.calls:
        for msg in call.messages:
            assert crisis_utterance not in msg.content


def test_cli_main_missing_keys_in_dev_returns_error(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Ensure dev env without keys fails cleanly with exit code 1
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    monkeypatch.setattr(
        "gradsim_ai.apps.cli_lab.main.load_dotenv_file",
        lambda _path: {},
    )
    code = cli_main(["--env", "dev", "--scene", "semester_goal_meeting"])
    assert code == 1
    captured = capsys.readouterr()
    assert "缺少模型 API 密钥环境变量" in captured.err


def test_t10b_feedback_bad_and_fix_persist_exclude_crisis_and_respect_toggle(
    tmp_path: Path,
) -> None:
    preset = SCENE_PRESETS["semester_goal_meeting"]
    persona = load_persona_for_preset(REPO_ROOT / "content", preset)
    cfg = load_gateway_config(REPO_ROOT / "config" / "models.test.json")

    ops_path = tmp_path / "ops.jsonl"
    fb_path = tmp_path / "feedback.jsonl"

    # Physical path separation from ops.jsonl is enforced
    with pytest.raises(InvariantError):
        FeedbackLogger(ops_path, enabled=True, ops_log_path=ops_path)

    brain_json = json.dumps(
        {
            "player_move": "plea",
            "intent": "pressure",
            "offer_id": None,
            "revealed_fact_ids": [],
            "inner_thought": "催进度。",
            "reply_directive": "催他交数据",
        },
        ensure_ascii=False,
    )
    mock = MockLLMClient([brain_json, "？\n今晚十点进展照发"])
    deps = TurnDependencies(
        router=LLMRouter(cfg, clients={"mock_default": mock}),
        brain_prompt=load_prompt_template(REPO_ROOT / "prompts" / "brain_base.v2.md"),
        mouth_prompt=load_prompt_template(REPO_ROOT / "prompts" / "mouth_base.v1.md"),
        gate_rules=load_gate_rules(REPO_ROOT / "content" / "gate_rules.v1.json"),
        prefill_probability=0.0,
    )

    fb_logger = FeedbackLogger(
        fb_path,
        enabled=True,
        data_source="internal_test",
        ops_log_path=ops_path,
    )
    crisis_utterance = "我真的活不下去想紫砂"
    scripted = iter(
        [
            "/bad 还没对话就标",
            "老师我这周有点累",
            "/bad 又在复读今晚十点",
            "/fix 累什么，你这周跑了几组？ | 先把消融表发我",
            "/fix 我想紫砂",  # annotation text contains crisis keyword -> blocked by scan
            crisis_utterance,
            "/bad 危机回合不能标",
            "/fix 危机回合改写也不能标",
            "/quit",
        ]
    )
    outputs: list[str] = []
    try:
        turns = run_interactive_session(
            preset,
            persona,
            deps,
            feedback_logger=fb_logger,
            input_fn=lambda _p: next(scripted),
            output_fn=outputs.append,
            session_id="cli-fb-session",
        )
    finally:
        fb_logger.close()

    assert turns == 2
    lines = fb_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    assert "紫砂" not in fb_path.read_text(encoding="utf-8")

    rec_bad = FeedbackRecord.model_validate_json(lines[0])
    assert rec_bad.feedback_kind == "bad"
    assert rec_bad.reason == "又在复读今晚十点"
    assert rec_bad.rejected_messages == ["？", "今晚十点进展照发"]
    assert rec_bad.chosen_messages is None
    assert rec_bad.turn_request.player_input.text == "老师我这周有点累"

    rec_fix = FeedbackRecord.model_validate_json(lines[1])
    assert rec_fix.feedback_kind == "fix"
    assert rec_fix.rejected_messages == ["？", "今晚十点进展照发"]
    assert rec_fix.chosen_messages == ["累什么，你这周跑了几组？", "先把消融表发我"]

    # Disabled logger writes nothing and creates no file
    disabled_path = tmp_path / "disabled_feedback.jsonl"
    disabled_logger = FeedbackLogger(disabled_path, enabled=False)
    mock_2 = MockLLMClient([brain_json, "今晚发我"])
    deps_2 = TurnDependencies(
        router=LLMRouter(cfg, clients={"mock_default": mock_2}),
        brain_prompt=deps.brain_prompt,
        mouth_prompt=deps.mouth_prompt,
        gate_rules=deps.gate_rules,
        prefill_probability=0.0,
    )
    disabled_inputs = iter(["老师好", "/fix 先别客套", "/quit"])
    try:
        run_interactive_session(
            preset,
            persona,
            deps_2,
            feedback_logger=disabled_logger,
            input_fn=lambda _p: next(disabled_inputs),
            output_fn=lambda _line: None,
        )
    finally:
        disabled_logger.close()
    assert not disabled_path.exists()

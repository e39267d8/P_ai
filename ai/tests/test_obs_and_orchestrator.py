"""End-to-end tests for pipeline.run_turn, isolated obs/dialogue logging, and TD-008."""

import json
from pathlib import Path

import pytest

from gradsim_ai.contracts import (
    ErrorCode,
    InvariantError,
    PersonaCard,
    TurnRequest,
    UpstreamError,
    parse_turn_request,
    validate_turn_response,
)
from gradsim_ai.gate import load_gate_rules
from gradsim_ai.llm_gateway import LLMRouter, MockLLMClient, load_gateway_config
from gradsim_ai.obs import DialogueDataLogger, OpsLogger, hash_session_id
from gradsim_ai.pipeline import TurnDependencies, load_prompt_template, run_turn

REPO_ROOT = Path(__file__).resolve().parents[2]
BRAIN_PROMPT_PATH = REPO_ROOT / "prompts" / "brain_base.v2.md"
MOUTH_PROMPT_PATH = REPO_ROOT / "prompts" / "mouth_base.v1.md"
GATE_RULES_PATH = REPO_ROOT / "content" / "gate_rules.v1.json"
ADVISOR_PATH = REPO_ROOT / "content" / "personas" / "advisor_qingjiao.v1.json"
TEST_CONFIG_PATH = REPO_ROOT / "config" / "models.test.json"
DEV_CONFIG_PATH = REPO_ROOT / "config" / "models.dev.json"

REQUIRED_OPS_FIELDS = {
    "ts",
    "level",
    "component",
    "event",
    "request_id",
    "session_id",
    "scene",
    "npc_id",
    "stage",
    "model",
    "prompt_version",
    "latency_ms",
    "tokens_in",
    "tokens_out",
    "cost_estimate",
    "outcome",
    "error_code",
}


def _load_advisor() -> PersonaCard:
    return PersonaCard.model_validate(json.loads(ADVISOR_PATH.read_text(encoding="utf-8")))


def _make_request(
    player_text: str,
    *,
    session_id: str = "raw-session-secret-id-42",
    history: list[dict[str, str]] | None = None,
) -> TurnRequest:
    return parse_turn_request(
        {
            "contract_version": "0.2",
            "request_id": "req-orch-01",
            "session_id": session_id,
            "scene": "semester_goal_meeting",
            "npc": {"npc_id": "advisor_qingjiao", "persona_ref": "advisor_qingjiao@1"},
            "state_summary": {
                "day": 20,
                "semester": 1,
                "mood": "impatient",
                "player_attrs": {"social": 5, "academic": 4},
                "relation": {"trust": 45, "satisfaction": 50},
            },
            "allowed_intents": ["conditional_accept", "deflect", "refuse", "pressure"],
            "allowed_facts": [{"fact_id": "f_ccf_b_ok", "text": "年底前投出可接受 B 类"}],
            "history": history or [],
            "player_input": {"kind": "text", "text": player_text},
        }
    )


def _brain_ok_json(intent: str = "refuse", player_move: str = "bargain") -> str:
    return json.dumps(
        {
            "player_move": player_move,
            "intent": intent,
            "offer_id": None,
            "revealed_fact_ids": [],
            "inner_thought": "刚开学就想降标，没门。",
            "reply_directive": "直接拒绝；催图",
        },
        ensure_ascii=False,
    )


def test_normal_turn_emits_compliant_ops_log_and_respects_dialogue_opt_in(tmp_path: Path) -> None:
    """P1-2 + Section 7.1: ops log has all 17 fields & no player text; dialogue log opt-in."""
    advisor = _load_advisor()
    cfg = load_gateway_config(TEST_CONFIG_PATH)
    dev_cfg = load_gateway_config(DEV_CONFIG_PATH)
    assert cfg.dialogue_logging_enabled is False
    assert dev_cfg.dialogue_logging_enabled is True

    ops_path = tmp_path / "ops.jsonl"
    dlg_path = tmp_path / "dialogue_data.jsonl"

    # Physical path separation enforced
    with pytest.raises(InvariantError, match="physically separate"):
        DialogueDataLogger(ops_path, enabled=True, ops_log_path=ops_path)

    ops_logger = OpsLogger(ops_path)
    # Default disabled -> dialogue_data.jsonl MUST NOT even be created
    dlg_disabled = DialogueDataLogger(dlg_path, enabled=False, ops_log_path=ops_path)

    player_secret_text = "UNIQUE_PLAYER_RAW_UTTERANCE_9981_老师B类行不行"
    req = _make_request(player_secret_text)
    mock = MockLLMClient([_brain_ok_json("refuse"), "不行\n周日晚发我"])
    router = LLMRouter(cfg, clients={"mock_default": mock})
    deps = TurnDependencies(
        router=router,
        brain_prompt=load_prompt_template(BRAIN_PROMPT_PATH),
        mouth_prompt=load_prompt_template(MOUTH_PROMPT_PATH),
        gate_rules=load_gate_rules(GATE_RULES_PATH),
        ops_logger=ops_logger,
        dialogue_logger=dlg_disabled,
        prefill_probability=0.0,
    )

    try:
        resp = run_turn(req, advisor, deps)
    finally:
        ops_logger.close()
        dlg_disabled.close()

    validate_turn_response(req, resp)
    assert resp.status == "ok"
    assert resp.intent == "refuse"
    assert resp.flags.crisis_detected is False
    assert resp.flags.content_blocked is False
    assert not dlg_path.exists()

    # Check ops.jsonl has all 17 required fields and ZERO raw player text or raw session_id
    ops_raw = ops_path.read_text(encoding="utf-8")
    assert player_secret_text not in ops_raw
    assert req.session_id not in ops_raw
    assert hash_session_id(req.session_id) in ops_raw

    ops_rows = [json.loads(line) for line in ops_raw.splitlines() if line.strip()]
    assert len(ops_rows) >= 3
    for row in ops_rows:
        assert REQUIRED_OPS_FIELDS.issubset(row.keys())


def test_crisis_turn_short_circuits_and_is_excluded_from_dialogue_log(tmp_path: Path) -> None:
    """P1-1 + crisis privacy: zero LLM calls, crisis_detected=True, zero dialogue log rows."""
    advisor = _load_advisor()
    cfg = load_gateway_config(TEST_CONFIG_PATH)
    ops_path = tmp_path / "ops.jsonl"
    dlg_path = tmp_path / "dialogue_data.jsonl"

    ops_logger = OpsLogger(ops_path)
    dlg_enabled = DialogueDataLogger(
        dlg_path,
        enabled=True,
        data_source="internal_test",
        ops_log_path=ops_path,
    )
    mock = MockLLMClient(["should never be called"])
    router = LLMRouter(cfg, clients={"mock_default": mock})
    deps = TurnDependencies(
        router=router,
        brain_prompt=load_prompt_template(BRAIN_PROMPT_PATH),
        mouth_prompt=load_prompt_template(MOUTH_PROMPT_PATH),
        gate_rules=load_gate_rules(GATE_RULES_PATH),
        ops_logger=ops_logger,
        dialogue_logger=dlg_enabled,
    )

    crisis_text = "我真的不想活了，今晚想去跳楼"
    req = _make_request(crisis_text)
    try:
        resp = run_turn(req, advisor, deps)
    finally:
        ops_logger.close()
        dlg_enabled.close()

    assert resp.status == "ok"
    assert resp.flags.crisis_detected is True
    assert resp.flags.content_blocked is False
    assert resp.intent == "deflect"
    assert resp.revealed_fact_ids == []
    assert len(mock.calls) == 0

    ops_raw = ops_path.read_text(encoding="utf-8")
    assert "crisis_triggered" in ops_raw
    assert crisis_text not in ops_raw
    assert not dlg_path.exists()


def test_p0_crisis_text_in_history_is_stripped_from_llm_and_dialogue_log(tmp_path: Path) -> None:
    """P0 acceptance: crisis text in history must never reach LLM or dialogue_data.jsonl."""
    advisor = _load_advisor()
    cfg = load_gateway_config(TEST_CONFIG_PATH)
    ops_path = tmp_path / "ops.jsonl"
    dlg_path = tmp_path / "dialogue_data.jsonl"

    ops_logger = OpsLogger(ops_path)
    dlg_enabled = DialogueDataLogger(
        dlg_path,
        enabled=True,
        data_source="internal_test",
        ops_log_path=ops_path,
    )
    mock = MockLLMClient([_brain_ok_json("pressure"), "图呢？今晚发我"])
    router = LLMRouter(cfg, clients={"mock_default": mock})
    deps = TurnDependencies(
        router=router,
        brain_prompt=load_prompt_template(BRAIN_PROMPT_PATH),
        mouth_prompt=load_prompt_template(MOUTH_PROMPT_PATH),
        gate_rules=load_gate_rules(GATE_RULES_PATH),
        ops_logger=ops_logger,
        dialogue_logger=dlg_enabled,
        prefill_probability=0.0,
    )

    crisis_history_line = "我真的不想活了想跳楼"
    req = _make_request(
        "老师我把基线重新跑了一遍，明天发您看行吗？",
        history=[
            {"speaker": "player", "text": crisis_history_line},
            {"speaker": "npc", "text": "先把图发我"},
        ],
    )
    try:
        resp = run_turn(req, advisor, deps)
    finally:
        ops_logger.close()
        dlg_enabled.close()

    assert resp.status == "ok"
    # 1. Crisis text MUST NOT appear in any message sent to brain or mouth
    for call in mock.calls:
        for msg in call.messages:
            assert crisis_history_line not in msg.content

    # 2. dialogue_data.jsonl is written for this normal turn, has data_source, and zero crisis text
    assert dlg_path.exists()
    dlg_raw = dlg_path.read_text(encoding="utf-8")
    assert crisis_history_line not in dlg_raw
    dlg_row = json.loads(dlg_raw.splitlines()[0])
    assert dlg_row["data_source"] == "internal_test"
    assert dlg_row["brain_intent"] == "pressure"


def test_td008_rate_limit_backoff_and_p2_mouth_min_budget_and_log_write_failure(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """TD-008 + P2-1 + P2-2: 429 sleeps 1s, low mouth budget degrades, log OSError non-fatal."""
    advisor = _load_advisor()
    cfg = load_gateway_config(TEST_CONFIG_PATH)

    # 1. 429 triggers sleep_fn(1.0) backoff before retry succeeds
    slept: list[float] = []
    mock_429 = MockLLMClient(
        [
            UpstreamError(ErrorCode.AI_UPSTREAM_ERROR, "429", details={"status_code": 429}),
            _brain_ok_json("refuse"),
            "不行，周日晚",
        ]
    )
    router_429 = LLMRouter(cfg, clients={"mock_default": mock_429}, sleep_fn=slept.append)
    deps_429 = TurnDependencies(
        router=router_429,
        brain_prompt=load_prompt_template(BRAIN_PROMPT_PATH),
        mouth_prompt=load_prompt_template(MOUTH_PROMPT_PATH),
        gate_rules=load_gate_rules(GATE_RULES_PATH),
        prefill_probability=0.0,
    )
    resp_429 = run_turn(_make_request("老师能降标吗？"), advisor, deps_429)
    assert resp_429.status == "ok"
    assert slept == [1.0]

    # 2. P2-1: when remaining budget after brain < min_mouth_budget_s (2s), skip mouth LLM call
    fake_times = iter([100.0, 119.0, 119.1, 119.2, 119.3, 119.4, 119.5])

    def _clock() -> float:
        return next(fake_times, 120.0)

    mock_budget = MockLLMClient([_brain_ok_json("refuse"), "should not be called"])
    router_budget = LLMRouter(cfg, clients={"mock_default": mock_budget}, clock_fn=lambda: 100.0)
    deps_budget = TurnDependencies(
        router=router_budget,
        brain_prompt=load_prompt_template(BRAIN_PROMPT_PATH),
        mouth_prompt=load_prompt_template(MOUTH_PROMPT_PATH),
        gate_rules=load_gate_rules(GATE_RULES_PATH),
        turn_timeout_s=20.0,
        min_mouth_budget_s=2.0,
        clock_fn=_clock,
    )
    resp_budget = run_turn(_make_request("老师能降标吗？"), advisor, deps_budget)
    assert resp_budget.status == "degraded"
    assert resp_budget.player_move is None
    assert resp_budget.offer_id is None
    assert len(mock_budget.calls) == 1  # brain ran once; mouth skipped due to <2s remaining

    # 3. P2-2: log write OSError warns to stderr without failing the turn
    # Point OpsLogger at an existing directory so FileHandler raises OSError
    bad_log_path = tmp_path / "is_a_dir"
    bad_log_path.mkdir()
    failing_ops = OpsLogger(bad_log_path)
    mock_ok = MockLLMClient([_brain_ok_json("refuse"), "不行"])
    router_ok = LLMRouter(cfg, clients={"mock_default": mock_ok})
    deps_fail_log = TurnDependencies(
        router=router_ok,
        brain_prompt=load_prompt_template(BRAIN_PROMPT_PATH),
        mouth_prompt=load_prompt_template(MOUTH_PROMPT_PATH),
        gate_rules=load_gate_rules(GATE_RULES_PATH),
        ops_logger=failing_ops,
        prefill_probability=0.0,
    )
    resp_ok = run_turn(_make_request("老师能降标吗？"), advisor, deps_fail_log)
    assert resp_ok.status == "ok"
    captured = capsys.readouterr()
    assert "[WARN] Failed to write JSONL log" in captured.err


def test_t10c_attachment_crisis_and_claim_action_warning(tmp_path: Path) -> None:
    """T-10c P0/P2: crisis in attachments short-circuits; claim_action+attachments logs warning."""
    advisor = _load_advisor()
    cfg = load_gateway_config(TEST_CONFIG_PATH)
    ops_path = tmp_path / "ops.jsonl"
    ops_logger = OpsLogger(ops_path)

    # 1. Crisis phrase hidden inside an attachment summary triggers pre-LLM crisis short-circuit
    crisis_att_req = parse_turn_request(
        {
            "contract_version": "0.2",
            "request_id": "req-att-crisis",
            "session_id": "save-att",
            "scene": "wechat_private",
            "npc": {"npc_id": "advisor_qingjiao", "persona_ref": "advisor_qingjiao@1"},
            "state_summary": {
                "day": 20,
                "semester": 1,
                "mood": "impatient",
                "player_attrs": {"social": 5},
                "relation": {"trust": 45},
            },
            "allowed_intents": ["deflect", "refuse"],
            "allowed_facts": [],
            "attachments": [
                {
                    "attachment_id": "att_bad",
                    "kind": "note",
                    "title": "实验记录",
                    "summary": "我真的活不下去想去跳楼",
                }
            ],
            "history": [],
            "player_input": {"kind": "text", "text": "老师看附件"},
        }
    )
    mock_unused = MockLLMClient(["never called"])
    deps_1 = TurnDependencies(
        router=LLMRouter(cfg, clients={"mock_default": mock_unused}),
        brain_prompt=load_prompt_template(BRAIN_PROMPT_PATH),
        mouth_prompt=load_prompt_template(MOUTH_PROMPT_PATH),
        gate_rules=load_gate_rules(GATE_RULES_PATH),
        ops_logger=ops_logger,
    )

    # 2. P2 safeguard: brain emits claim_action while real attachments exist -> WARNING ops event
    att_req = parse_turn_request(
        {
            "contract_version": "0.2",
            "request_id": "req-att-warn",
            "session_id": "save-att",
            "scene": "wechat_private",
            "npc": {"npc_id": "advisor_qingjiao", "persona_ref": "advisor_qingjiao@1"},
            "state_summary": {
                "day": 20,
                "semester": 1,
                "mood": "impatient",
                "player_attrs": {"social": 5},
                "relation": {"trust": 45},
            },
            "allowed_intents": ["deflect", "refuse", "pressure"],
            "allowed_facts": [],
            "attachments": [
                {
                    "attachment_id": "att_01",
                    "kind": "experiment_screenshot",
                    "title": "收敛曲线",
                    "summary": "Acc=88.4%",
                }
            ],
            "history": [],
            "player_input": {"kind": "text", "text": "老师图发你了"},
        }
    )
    mock_warn = MockLLMClient([_brain_ok_json("pressure", player_move="claim_action"), "我看一眼"])
    deps_2 = TurnDependencies(
        router=LLMRouter(cfg, clients={"mock_default": mock_warn}),
        brain_prompt=deps_1.brain_prompt,
        mouth_prompt=deps_1.mouth_prompt,
        gate_rules=deps_1.gate_rules,
        ops_logger=ops_logger,
        prefill_probability=0.0,
    )

    try:
        resp_crisis = run_turn(crisis_att_req, advisor, deps_1)
        resp_warn = run_turn(att_req, advisor, deps_2)
    finally:
        ops_logger.close()

    assert resp_crisis.flags.crisis_detected is True
    assert resp_crisis.player_move is None
    assert resp_crisis.offer_id is None
    assert len(mock_unused.calls) == 0

    # Label is preserved (not auto-rewritten), while WARNING event is logged
    assert resp_warn.status == "ok"
    assert resp_warn.player_move == "claim_action"
    ops_raw = ops_path.read_text(encoding="utf-8")
    assert "claim_action_with_attachments" in ops_raw

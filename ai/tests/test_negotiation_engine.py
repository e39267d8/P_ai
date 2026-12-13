"""Deterministic tests for generic negotiation engine (ADR-008 Section 14.3, MockLLM)."""

import json
from pathlib import Path

import pytest

from gradsim_ai.apps.cli_lab.main import run_interactive_session
from gradsim_ai.apps.cli_lab.scenes import SCENE_PRESETS, load_persona_for_preset
from gradsim_ai.apps.negotiation_sim import (
    LabGameState,
    NegotiationSession,
    NegotiationStartError,
    compute_start_persuasion,
    load_negotiation_config,
)
from gradsim_ai.apps.validate_content import validate_content_dir
from gradsim_ai.contracts import (
    NegotiationConfig,
    NpcMessage,
    PlayerMove,
    TextInput,
    TurnFlags,
    TurnMeta,
    TurnResponse,
)
from gradsim_ai.gate import load_gate_rules
from gradsim_ai.llm_gateway import LLMRouter, MockLLMClient, load_gateway_config
from gradsim_ai.pipeline import TurnDependencies, load_prompt_template

REPO_ROOT = Path(__file__).resolve().parents[2]
SEMESTER_GOAL_CFG_PATH = REPO_ROOT / "content" / "negotiations" / "semester_paper_goal.v1.json"


def _make_response(
    *,
    request_id: str,
    status: str = "ok",
    player_move: PlayerMove | None = "bargain",
    intent: str = "pressure",
    offer_id: str | None = None,
    revealed_fact_ids: list[str] | None = None,
    crisis: bool = False,
) -> TurnResponse:
    return TurnResponse(
        request_id=request_id,
        status="ok" if status == "ok" else "degraded",
        player_move=None if (status == "degraded" or crisis) else player_move,
        intent=intent,
        offer_id=None if (status == "degraded" or crisis) else offer_id,
        revealed_fact_ids=[] if (status == "degraded" or crisis) else (revealed_fact_ids or []),
        messages=[NpcMessage(type="text", text="测试回复", delay_ms=200)],
        flags=TurnFlags(crisis_detected=crisis, content_blocked=False),
        meta=TurnMeta(prompt_versions={}, models={}, latency_ms=10),
    )


def test_14_3_threshold_gating_hides_offers_facts_and_concession_intents() -> None:
    """Below threshold, b_weekly, f_ccf_b_ok, and conditional_accept MUST NOT appear in request."""
    cfg = load_negotiation_config(SEMESTER_GOAL_CFG_PATH)
    cfg = cfg.model_copy(update={"turn_random_range": (0, 0)})
    state = LabGameState(
        day=12,
        semester=1,
        player_attrs={"social": 5, "academic": 5},
        relation={"satisfaction": 50, "trust": 50},
        world_state={"paper_progress": 40, "npc_pressure": 2, "heavy_course_load": 1},
    )
    session = NegotiationSession.start(cfg, state, seed="s1")
    # Default start persuasion: 38 - 3*2*2.5 = 23 (< 55)
    assert session.persuasion == 23

    req1 = session.build_turn_request(
        request_id="r1",
        session_id="sess-1",
        player_input=TextInput(kind="text", text="老师能降B类吗"),
        history=[],
    )
    assert req1.allowed_offers == []
    assert req1.allowed_facts == []
    assert "conditional_accept" not in req1.allowed_intents
    assert req1.negotiation is not None
    assert req1.negotiation.persuasion_band == "firm"

    # Play experiment_progress (40% -> (6+10)*1.3 = 21) -> preview 44 (< 55, still locked)
    session.stage_chip("experiment_progress")
    req_chip1 = session.build_turn_request(
        request_id="r1b",
        session_id="sess-1",
        player_input=TextInput(kind="text", text="这是我的阶段实验截图，研一课多时间确实紧张"),
        history=[],
    )
    assert req_chip1.allowed_offers == []
    assert req_chip1.negotiation is not None
    assert req_chip1.negotiation.persuasion_band == "softening"

    # Apply reasoned_argument (+8 * 1.25 = +10) -> 23 + 21 + 10 = 54 (still < 55!)
    out1 = session.apply_turn_response(
        _make_response(request_id="r1b", player_move="reasoned_argument", intent="pressure")
    )
    assert out1.persuasion_after == 54
    assert session.unlocked_non_keep_offers() == []

    # Round 2: commit (+6 * 1.25 = +8) -> 62 (>= 55) unlocks b_weekly, fact & intent
    out2 = session.apply_turn_response(
        _make_response(request_id="r2", player_move="commit", intent="pressure")
    )
    assert out2.persuasion_after == 62
    req3 = session.build_turn_request(
        request_id="r3",
        session_id="sess-1",
        player_input=TextInput(kind="text", text="那定B类每周汇报行吗"),
        history=[],
    )
    assert [o.offer_id for o in req3.allowed_offers] == ["b_weekly"]
    assert [f.fact_id for f in req3.allowed_facts] == ["f_ccf_b_ok"]
    assert "conditional_accept" in req3.allowed_intents


def test_14_3_diminishing_returns_once_only_plea_and_comply_zero_gain() -> None:
    """Repeat decay, once-only plea (0 for qingjiao), and comply strictly adds 0 persuasion."""
    cfg = load_negotiation_config(SEMESTER_GOAL_CFG_PATH)
    # Keep non-zero random range to PROVE comply NEVER piggybacks on random jitter!
    assert cfg.turn_random_range == (-2, 2)

    state = LabGameState(
        day=12,
        semester=1,
        player_attrs={"social": 5},
        relation={"satisfaction": 50, "trust": 50},
        world_state={"npc_pressure": 2},
    )
    session = NegotiationSession.start(cfg, state, seed="comply-seed")
    initial = session.persuasion
    for r in range(1, 5):
        out = session.apply_turn_response(
            _make_response(request_id=f"c{r}", player_move="comply", intent="pressure")
        )
        assert out.move_persuasion_delta == 0
        assert out.random_jitter == 0
        assert out.persuasion_after == initial
    assert session.unlocked_non_keep_offers() == []

    # Test diminishing reasoned_argument (1.0 -> 0.5 -> 0.25 -> 0.0) and base once-only plea
    neutral_cfg = cfg.model_copy(
        update={
            "turn_random_range": (0, 0),
            "limits": cfg.limits.model_copy(update={"max_rounds": 8}),
            "npc_modifiers": cfg.npc_modifiers.model_copy(
                update={"move_persuasion_multipliers": {}, "move_persuasion_bonus": {}}
            ),
        }
    )
    s2 = NegotiationSession.start(neutral_cfg, LabGameState(), seed="decay-seed")
    deltas_reasoned = [
        s2.apply_turn_response(
            _make_response(request_id=f"ra{i}", player_move="reasoned_argument")
        ).move_persuasion_delta
        for i in range(4)
    ]
    assert deltas_reasoned == [8, 4, 2, 0]

    deltas_plea = [
        s2.apply_turn_response(
            _make_response(request_id=f"pl{i}", player_move="plea")
        ).move_persuasion_delta
        for i in range(2)
    ]
    assert deltas_plea == [2, 0]

    # Qingjiao advisor multiplier (plea=0.0): even first plea gives 0!
    s3 = NegotiationSession.start(
        cfg.model_copy(update={"turn_random_range": (0, 0)}),
        LabGameState(),
        seed="qingjiao-plea",
    )
    first_plea = s3.apply_turn_response(_make_response(request_id="qp1", player_move="plea"))
    assert first_plea.move_persuasion_delta == 0


def test_14_3_chips_real_state_single_use_and_atomic_on_degraded_or_crisis() -> None:
    """Chips read real state, are single-use, and MUST NOT be consumed on degraded/crisis turns."""
    cfg = load_negotiation_config(SEMESTER_GOAL_CFG_PATH).model_copy(
        update={"turn_random_range": (0, 0)}
    )
    state = LabGameState(
        world_state={
            "paper_progress": 0,  # unavailable!
            "completed_tasks_count": 2,  # (4 + 6) * 1.2 = 12
            "heavy_course_load": 1,
            "intern_offer_tier": 0,
            "npc_pressure": 2,
        }
    )
    session = NegotiationSession.start(cfg, state, seed="chip-test")

    # Unavailable chip raises
    with pytest.raises(ValueError, match="不可用"):
        session.stage_chip("experiment_progress")

    # Stage valid chip
    played = session.stage_chip("prior_promises_kept")
    assert "2 次" in played.summary
    assert session.effective_persuasion() == session.persuasion + 12

    # Degraded turn MUST NOT consume staged chip or mutate persuasion/round
    before_score = session.persuasion
    degraded_out = session.apply_turn_response(
        _make_response(request_id="deg1", status="degraded", intent="deflect")
    )
    assert degraded_out.mutated is False
    assert session.persuasion == before_score
    assert session.round_index == 1
    assert "prior_promises_kept" not in session.used_chip_ids
    assert len(session.staged_chips) == 1

    # Crisis turn MUST NOT consume staged chip either
    crisis_out = session.apply_turn_response(
        _make_response(request_id="cri1", status="ok", crisis=True, intent="deflect")
    )
    assert crisis_out.mutated is False
    assert "prior_promises_kept" not in session.used_chip_ids

    # Normal ok turn atomically commits the staged chip
    ok_out = session.apply_turn_response(
        _make_response(request_id="ok1", player_move="bargain", intent="pressure")
    )
    assert ok_out.mutated is True
    assert ok_out.chip_delta == 12
    assert "prior_promises_kept" in session.used_chip_ids
    assert session.staged_chips == []

    # Same chip cannot be reused in the same negotiation
    with pytest.raises(ValueError, match="已使用过"):
        session.stage_chip("prior_promises_kept")


def test_14_3_crash_cold_shoulder_major_event_and_cumulative_penalty() -> None:
    """Crash enters cold shoulder; major event interrupts without restoring sat; penalty stacks."""
    cfg = load_negotiation_config(SEMESTER_GOAL_CFG_PATH).model_copy(
        update={"turn_random_range": (0, 0)}
    )
    state = LabGameState(
        day=15,
        semester=1,
        relation={"satisfaction": 50, "trust": 50},
        world_state={"npc_pressure": 2},
    )
    base_start = compute_start_persuasion(cfg, state)

    session = NegotiationSession.start(cfg, state, seed="crash-seed")
    out = session.apply_turn_response(
        _make_response(request_id="ins1", player_move="insult", intent="refuse")
    )
    assert out.settlement is not None
    assert out.settlement.tier == "crash"
    assert out.settlement.cold_shoulder_triggered is True
    assert state.relation["satisfaction"] == 38  # 50 - 12
    assert state.is_cold_shoulder_active() is True
    assert state.cold_shoulder_count_semester == 1

    # Cannot start another negotiation while cold shoulder is active
    with pytest.raises(NegotiationStartError, match="冷处理"):
        NegotiationSession.start(cfg, state, seed="blocked")

    # Major script event interrupts cold shoulder, but does NOT restore satisfaction
    assert state.trigger_major_event("中期组会") is True
    assert state.is_cold_shoulder_active() is False
    assert state.relation["satisfaction"] == 38
    assert state.cold_shoulder_count_semester == 1

    # Future negotiation after cooldown suffers BOTH lower satisfaction AND cold_shoulder penalty
    state.day += cfg.limits.cooldown_days_after_fail
    next_start = compute_start_persuasion(cfg, state)
    assert next_start < base_start - 6


def test_14_3_accept_writes_requirements_and_offer_retracted_on_drop() -> None:
    """Accepting b_weekly writes requirements; dropping below threshold retracts pending offer."""
    cfg = load_negotiation_config(SEMESTER_GOAL_CFG_PATH).model_copy(
        update={"turn_random_range": (0, 0)}
    )
    state = LabGameState(
        relation={"satisfaction": 80, "trust": 80},
        player_attrs={"social": 8, "academic": 5},
        world_state={"paper_progress": 50, "npc_pressure": 1},
    )
    # High start persuasion: 38 + 9 + 6 + 6 - 7.5 = 51.5 -> 52
    session = NegotiationSession.start(cfg, state, seed="offer-test")
    assert session.persuasion == 52

    # Round 1: reasoned_argument (+10 -> 62) + NPC proposes b_weekly
    out1 = session.apply_turn_response(
        _make_response(
            request_id="o1",
            player_move="reasoned_argument",
            intent="conditional_accept",
            offer_id="b_weekly",
            revealed_fact_ids=["f_ccf_b_ok"],
        )
    )
    assert out1.persuasion_after == 62
    assert out1.pending_offer_id == "b_weekly"
    assert "f_ccf_b_ok" in session.already_revealed_fact_ids

    # Round 2: player mocks advisor -> sarcasm (-6 * 1.5 = -9 -> 53 < 55) retracts b_weekly!
    out2 = session.apply_turn_response(
        _make_response(request_id="o2", player_move="sarcasm", intent="refuse")
    )
    assert out2.persuasion_after == 53
    assert out2.offer_retracted is True
    assert out2.pending_offer_id is None
    with pytest.raises(ValueError, match="尚未提出"):
        session.accept_offer()

    # Round 3: commit (+8 -> 61 >= 55) re-unlocks b_weekly and NPC offers it again -> /accept
    out3 = session.apply_turn_response(
        _make_response(
            request_id="o3",
            player_move="commit",
            intent="conditional_accept",
            offer_id="b_weekly",
        )
    )
    assert out3.pending_offer_id == "b_weekly"
    settlement = session.accept_offer()
    assert settlement.tier == "compromise"
    assert settlement.accepted_offer_id == "b_weekly"
    assert "B 类" in state.requirements["semester_paper_goal"].text
    assert "weekly_report" in state.requirements


def test_generic_engine_works_for_rebuttal_and_pua_comply_bonus() -> None:
    """Engine is generic: supports Reviewer 2 rebuttal & PUA-style move_persuasion_bonus."""
    base_raw = json.loads(SEMESTER_GOAL_CFG_PATH.read_text(encoding="utf-8"))
    base_raw["issue_id"] = "rebuttal_reviewer_2"
    base_raw["title"] = "审稿人 2 Rebuttal 博弈"
    base_raw["issue_summary"] = "回复审稿人 2 的质疑并争取改分接收"
    base_raw["player_asks"] = [
        {"ask_id": "raise_score", "text": "将评分从 Weak Reject 提到 Accept"}
    ]
    base_raw["offers"] = [
        {"offer_id": "keep", "tier": "keep", "text": "维持 Reject", "threshold": 0, "effects": []},
        {
            "offer_id": "borderline_accept",
            "tier": "full_accept",
            "text": "提高评分为 Borderline Accept",
            "threshold": 45,
            "effects": [
                {
                    "op": "set_requirement",
                    "requirement_id": "paper_decision",
                    "kind": "custom",
                    "text": "审稿人 2 同意改为 Borderline Accept",
                }
            ],
        },
    ]
    base_raw["facts"] = []
    base_raw["chips"] = [
        {
            "chip_id": "extra_ablation",
            "label": "补充消融实验表",
            "source_state_key": "ablation_done",
            "min_state_value": 1,
            "base_value": 20,
            "per_unit": 0.0,
            "max_value": 20,
            "summary_template": "已完成审稿人要求的全部 {value} 组补充消融实验",
        }
    ]
    # Prove move_persuasion_bonus works on base-0 move (e.g., comply -> +6 for PUA/ego target)
    base_raw["npc_modifiers"] = {
        "description": "爱听谦虚顺从+看补充实验的审稿人",
        "move_persuasion_multipliers": {},
        "move_persuasion_bonus": {"comply": 6},
        "move_patience_overrides": {},
        "chip_multipliers": {"extra_ablation": 1.0},
    }
    base_raw["turn_random_range"] = [0, 0]

    rebuttal_cfg = NegotiationConfig.model_validate(base_raw)
    state = LabGameState(world_state={"ablation_done": 1, "npc_pressure": 2})
    session = NegotiationSession.start(rebuttal_cfg, state, seed="rev2")
    session.stage_chip("extra_ablation")
    out = session.apply_turn_response(
        _make_response(
            request_id="rev1",
            player_move="comply",
            intent="conditional_accept",
            offer_id="borderline_accept",
        )
    )
    assert out.chip_delta == 20
    assert out.move_persuasion_delta == 6
    assert out.persuasion_after == 49
    settlement = session.accept_offer()
    assert settlement.tier == "full_accept"
    assert "Borderline Accept" in state.requirements["paper_decision"].text


def test_cli_lab_negotiation_commands_and_cold_shoulder_crisis_safety() -> None:
    """CLI supports /negotiate /chip /accept /giveup and keeps crisis safety in cold shoulder."""
    preset = SCENE_PRESETS["semester_goal_meeting"]
    persona = load_persona_for_preset(REPO_ROOT / "content", preset)
    neg_cfg = load_negotiation_config(SEMESTER_GOAL_CFG_PATH).model_copy(
        update={"turn_random_range": (0, 0)}
    )
    cfg = load_gateway_config(REPO_ROOT / "config" / "models.test.json")

    brain_offer = json.dumps(
        {
            "player_move": "commit",
            "intent": "conditional_accept",
            "offer_id": "b_weekly",
            "revealed_fact_ids": ["f_ccf_b_ok"],
            "inner_thought": "进展还行，B类每周汇报可以谈。",
            "reply_directive": "松口B类；要求每周汇报进度",
        },
        ensure_ascii=False,
    )
    mock = MockLLMClient([brain_offer, "行吧，看你实验进度还凑合\n降为B类，但每周必须汇报进度"])
    deps = TurnDependencies(
        router=LLMRouter(cfg, clients={"mock_default": mock}),
        brain_prompt=load_prompt_template(REPO_ROOT / "prompts" / "brain_base.v2.md"),
        mouth_prompt=load_prompt_template(REPO_ROOT / "prompts" / "mouth_base.v1.md"),
        gate_rules=load_gate_rules(REPO_ROOT / "content" / "gate_rules.v1.json"),
        prefill_probability=0.0,
    )
    state = LabGameState(
        day=12,
        semester=1,
        player_attrs={"social": 8, "academic": 5},
        relation={"satisfaction": 75, "trust": 70},
        world_state={"paper_progress": 60, "npc_pressure": 1, "heavy_course_load": 1},
    )

    inputs = iter(
        [
            "/negotiate",
            "/chip experiment_progress",
            "老师这是60%的进展，我保证年底前投出完整稿，降成B类行吗",
            "/accept",
            "/state",
            "/quit",
        ]
    )
    outputs: list[str] = []
    turns = run_interactive_session(
        preset,
        persona,
        deps,
        negotiation_config=neg_cfg,
        game_state=state,
        input_fn=lambda _p: next(inputs),
        output_fn=outputs.append,
        session_id="cli-neg-test",
    )
    assert turns == 1
    joined = "\n".join(outputs)
    assert "博弈开始" in joined
    assert "已暂存「实验进展截图」" in joined
    assert "结果档位=compromise" in joined
    assert "weekly_report" in state.requirements

    # Cold shoulder blocks normal chat (0 LLM calls) BUT MUST STILL show crisis card!
    cold_state = LabGameState(day=20)
    cold_state.enter_cold_shoulder()
    mock_cold = MockLLMClient(["should never be called"])
    deps_cold = TurnDependencies(
        router=LLMRouter(cfg, clients={"mock_default": mock_cold}),
        brain_prompt=deps.brain_prompt,
        mouth_prompt=deps.mouth_prompt,
        gate_rules=deps.gate_rules,
    )
    cold_inputs = iter(["老师在吗？", "我真的活不下去想去跳楼", "/quit"])
    cold_outputs: list[str] = []
    cold_turns = run_interactive_session(
        preset,
        persona,
        deps_cold,
        game_state=cold_state,
        input_fn=lambda _p: next(cold_inputs),
        output_fn=cold_outputs.append,
        session_id="cli-cold-test",
    )
    cold_joined = "\n".join(cold_outputs)
    assert "[已读不回]" in cold_joined
    assert "12356" in cold_joined
    assert cold_turns == 1  # only the crisis turn invoked run_turn (with 0 LLM calls)
    assert len(mock_cold.calls) == 0


def test_validate_content_catches_invalid_negotiation_config(tmp_path: Path) -> None:
    """CI content validator must catch bad negotiation filenames, offers, or persona refs."""
    # Copy real personas + broken negotiation config into tmp_path
    personas_dst = tmp_path / "personas"
    personas_dst.mkdir()
    for p in (REPO_ROOT / "content" / "personas").glob("*.json"):
        (personas_dst / p.name).write_text(p.read_text(encoding="utf-8"), encoding="utf-8")

    neg_dst = tmp_path / "negotiations"
    neg_dst.mkdir()
    bad_cfg = json.loads(SEMESTER_GOAL_CFG_PATH.read_text(encoding="utf-8"))
    bad_cfg["facts"][0]["unlock_with_offer"] = "nonexistent_offer"
    (neg_dst / "semester_paper_goal.v1.json").write_text(
        json.dumps(bad_cfg, ensure_ascii=False),
        encoding="utf-8",
    )
    errors = validate_content_dir(tmp_path)
    assert any("nonexistent_offer" in err for err in errors)

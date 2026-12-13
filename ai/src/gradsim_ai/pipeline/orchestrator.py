"""End-to-end dialogue turn orchestrator connecting crisis gate, brain, mouth, and obs logs."""

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Final

from gradsim_ai.contracts.errors import BadRequestError, ErrorCode
from gradsim_ai.contracts.gate import GateRulesConfig
from gradsim_ai.contracts.persona import PersonaCard
from gradsim_ai.contracts.turn import (
    ForwardInput,
    NpcMessage,
    TextInput,
    TurnFlags,
    TurnMeta,
    TurnRequest,
    TurnResponse,
    validate_turn_response,
)
from gradsim_ai.gate import (
    check_player_crisis,
    is_crisis_text,
    sanitize_history_for_crisis,
)
from gradsim_ai.llm_gateway.client import RouteCompleter
from gradsim_ai.llm_gateway.types import TokenUsage
from gradsim_ai.obs import (
    DialogueDataLogger,
    DialogueDataRecord,
    LogOutcome,
    LogStage,
    OpsLogger,
    OpsLogRecord,
    hash_session_id,
)
from gradsim_ai.pipeline.brain import (
    BrainDecision,
    _validate_request_against_persona,
    run_brain,
    select_safe_fallback_intent,
)
from gradsim_ai.pipeline.gated_mouth import run_gated_mouth
from gradsim_ai.pipeline.mouth import MouthOutput, _estimate_delay_ms, select_fallback_line
from gradsim_ai.pipeline.prompts import PromptTemplate

DEFAULT_TURN_TIMEOUT_S: Final[float] = 20.0
DEFAULT_MIN_MOUTH_BUDGET_S: Final[float] = 2.0


@dataclass(frozen=True)
class TurnDependencies:
    """Explicit runtime dependencies injected into ``run_turn`` (no global state or env reads)."""

    router: RouteCompleter
    brain_prompt: PromptTemplate
    mouth_prompt: PromptTemplate
    gate_rules: GateRulesConfig
    ops_logger: OpsLogger | None = None
    dialogue_logger: DialogueDataLogger | None = None
    brain_route: str = "brain"
    mouth_route: str = "mouth"
    turn_timeout_s: float = DEFAULT_TURN_TIMEOUT_S
    min_mouth_budget_s: float = DEFAULT_MIN_MOUTH_BUDGET_S
    prefill_probability: float | None = None
    clock_fn: Callable[[], float] = time.monotonic


def _emit_ops(
    ops_logger: OpsLogger | None,
    request: TurnRequest,
    *,
    event: str,
    stage: LogStage,
    model: str,
    prompt_version: str,
    latency_ms: int,
    tokens_in: int,
    tokens_out: int,
    cost_estimate: float,
    outcome: LogOutcome,
    error_code: ErrorCode | None = None,
    level: str = "INFO",
) -> None:
    if ops_logger is None:
        return
    record = OpsLogRecord(
        level="ERROR"
        if level == "ERROR"
        else ("WARNING" if level == "WARNING" else ("DEBUG" if level == "DEBUG" else "INFO")),
        component="pipeline.orchestrator",
        event=event,
        request_id=request.request_id,
        session_id=hash_session_id(request.session_id),
        scene=request.scene,
        npc_id=request.npc.npc_id,
        stage=stage,
        model=model,
        prompt_version=prompt_version,
        latency_ms=max(0, latency_ms),
        tokens_in=max(0, tokens_in),
        tokens_out=max(0, tokens_out),
        cost_estimate=max(0.0, round(cost_estimate, 8)),
        outcome=outcome,
        error_code=error_code,
    )
    ops_logger.log_stage(record)


def _summarize_request_for_dialogue_log(request: TurnRequest) -> str:
    player_input = request.player_input
    if isinstance(player_input, TextInput):
        return player_input.text
    if isinstance(player_input, ForwardInput):
        comment = f" | 附言：{player_input.comment}" if player_input.comment else ""
        return f"[转发:{player_input.item_type}] {player_input.text}{comment}"
    return ""


def _make_budget_exhausted_mouth(
    request: TurnRequest,
    persona: PersonaCard,
    decision: BrainDecision,
    deps: TurnDependencies,
) -> MouthOutput:
    fallback_text = select_fallback_line(
        persona,
        intent=decision.intent,
        content_blocked=decision.content_blocked,
        history=request.history,
        seed_key=request.request_id,
    )
    return MouthOutput(
        status="degraded",
        raw_text=fallback_text,
        messages=[
            NpcMessage(
                type="text",
                text=fallback_text,
                delay_ms=_estimate_delay_ms(fallback_text),
            )
        ],
        attempts=0,
        model=deps.router.model_for_route(deps.mouth_route),
        prompt_version=deps.mouth_prompt.version_ref,
        usage=TokenUsage(),
        cost_estimate=0.0,
        latency_ms=0,
        degrade_reason="mouth_budget_exhausted",
        error_code=ErrorCode.AI_TIMEOUT,
    )


def run_turn(
    request: TurnRequest,
    persona: PersonaCard,
    deps: TurnDependencies,
) -> TurnResponse:
    """Execute a complete dialogue turn with crisis screening, brain, gated mouth, and logging."""
    started = deps.clock_fn()

    # 1. Caller vocabulary & persona_ref validation (caller bugs raise immediately)
    try:
        _validate_request_against_persona(request, persona)
    except BadRequestError:
        _emit_ops(
            deps.ops_logger,
            request,
            event="turn_bad_request",
            stage="orchestrator",
            model="none",
            prompt_version="none",
            latency_ms=int((deps.clock_fn() - started) * 1000),
            tokens_in=0,
            tokens_out=0,
            cost_estimate=0.0,
            outcome="error",
            error_code=ErrorCode.BAD_REQUEST,
            level="ERROR",
        )
        raise

    # 2. Pre-LLM psychological crisis screening (zero LLM calls, zero dialogue training log)
    crisis_result = check_player_crisis(request, deps.gate_rules)
    if crisis_result.matched:
        elapsed_ms = int((deps.clock_fn() - started) * 1000)
        safe_intent = select_safe_fallback_intent(request, persona)
        response = TurnResponse(
            request_id=request.request_id,
            status="ok",
            player_move=None,
            intent=safe_intent,
            offer_id=None,
            revealed_fact_ids=[],
            messages=crisis_result.intervention_messages,
            flags=TurnFlags(crisis_detected=True, content_blocked=False),
            meta=TurnMeta(
                prompt_versions={"crisis": deps.gate_rules.version_ref},
                models={"crisis": "rule_engine"},
                latency_ms=max(0, elapsed_ms),
            ),
        )
        validate_turn_response(request, response)
        _emit_ops(
            deps.ops_logger,
            request,
            event="crisis_triggered",
            stage="crisis",
            model="rule_engine",
            prompt_version=deps.gate_rules.version_ref,
            latency_ms=elapsed_ms,
            tokens_in=0,
            tokens_out=0,
            cost_estimate=0.0,
            outcome="ok",
            level="WARNING",
        )
        # Hard redline: NEVER write crisis turns into dialogue_data.jsonl
        return response

    # 3. Server-side P0 defense: strip any crisis text leaked in prior history before LLM calls
    sanitized_history, removed_crisis_entries = sanitize_history_for_crisis(
        request.history,
        deps.gate_rules,
    )
    sanitized_request = (
        request.model_copy(update={"history": sanitized_history})
        if removed_crisis_entries > 0
        else request
    )
    if removed_crisis_entries > 0:
        _emit_ops(
            deps.ops_logger,
            request,
            event="history_crisis_sanitized",
            stage="crisis",
            model="rule_engine",
            prompt_version=deps.gate_rules.version_ref,
            latency_ms=0,
            tokens_in=0,
            tokens_out=0,
            cost_estimate=0.0,
            outcome="ok",
            level="WARNING",
        )

    deadline = started + deps.turn_timeout_s

    # 4. Brain stage
    brain_decision = run_brain(
        sanitized_request,
        persona,
        deps.router,
        deps.brain_prompt,
        route_name=deps.brain_route,
        deadline_monotonic=deadline,
    )
    _emit_ops(
        deps.ops_logger,
        request,
        event="brain_completed",
        stage="brain",
        model=brain_decision.model,
        prompt_version=brain_decision.prompt_version,
        latency_ms=brain_decision.latency_ms,
        tokens_in=brain_decision.usage.tokens_in,
        tokens_out=brain_decision.usage.tokens_out,
        cost_estimate=brain_decision.cost_estimate,
        outcome="degraded" if brain_decision.status == "degraded" else "ok",
        error_code=brain_decision.error_code,
    )
    # T-10c P2 safeguard: warn in ops log if brain labels claim_action despite real attachments
    if (
        brain_decision.status == "ok"
        and brain_decision.player_move == "claim_action"
        and sanitized_request.attachments
    ):
        _emit_ops(
            deps.ops_logger,
            request,
            event="claim_action_with_attachments",
            stage="brain",
            model=brain_decision.model,
            prompt_version=brain_decision.prompt_version,
            latency_ms=0,
            tokens_in=0,
            tokens_out=0,
            cost_estimate=0.0,
            outcome="ok",
            level="WARNING",
        )

    # 5. Mouth + output gate stage (enforce P2-1 minimum remaining time budget for mouth)
    remaining_for_mouth = deadline - deps.clock_fn()
    if brain_decision.status == "ok" and remaining_for_mouth < deps.min_mouth_budget_s:
        mouth_output = _make_budget_exhausted_mouth(
            sanitized_request, persona, brain_decision, deps
        )
    else:
        mouth_output = run_gated_mouth(
            sanitized_request,
            persona,
            brain_decision,
            deps.router,
            deps.mouth_prompt,
            deps.gate_rules,
            route_name=deps.mouth_route,
            prefill_probability=deps.prefill_probability,
            deadline_monotonic=deadline,
        )

    _emit_ops(
        deps.ops_logger,
        request,
        event="mouth_completed",
        stage="mouth",
        model=mouth_output.model,
        prompt_version=mouth_output.prompt_version,
        latency_ms=mouth_output.latency_ms,
        tokens_in=mouth_output.usage.tokens_in,
        tokens_out=mouth_output.usage.tokens_out,
        cost_estimate=mouth_output.cost_estimate,
        outcome="degraded"
        if mouth_output.status == "degraded"
        else ("retry" if mouth_output.rewritten else "ok"),
        error_code=mouth_output.error_code,
    )

    if mouth_output.gate_hits:
        _emit_ops(
            deps.ops_logger,
            request,
            event="gate_triggered",
            stage="gate",
            model=mouth_output.model,
            prompt_version=deps.gate_rules.version_ref,
            latency_ms=0,
            tokens_in=0,
            tokens_out=0,
            cost_estimate=0.0,
            outcome="degraded" if mouth_output.status == "degraded" else "retry",
            error_code=mouth_output.error_code,
        )

    # 6. Assemble and validate final TurnResponse against contract v0.2
    total_latency_ms = max(
        int((deps.clock_fn() - started) * 1000),
        brain_decision.latency_ms + mouth_output.latency_ms,
    )
    overall_status = (
        "degraded"
        if (brain_decision.status == "degraded" or mouth_output.status == "degraded")
        else "ok"
    )
    content_blocked = brain_decision.content_blocked or mouth_output.content_blocked
    # P0 invariant: degraded turns MUST emit player_move=None, offer_id=None, revealed_fact_ids=[]
    final_player_move = None if overall_status == "degraded" else brain_decision.player_move
    final_offer_id = None if overall_status == "degraded" else brain_decision.offer_id
    revealed_facts = [] if overall_status == "degraded" else brain_decision.revealed_fact_ids

    response = TurnResponse(
        request_id=request.request_id,
        status=overall_status,
        player_move=final_player_move,
        intent=brain_decision.intent,
        offer_id=final_offer_id,
        revealed_fact_ids=revealed_facts,
        messages=mouth_output.messages,
        flags=TurnFlags(crisis_detected=False, content_blocked=content_blocked),
        meta=TurnMeta(
            prompt_versions={
                "brain": brain_decision.prompt_version,
                "mouth": mouth_output.prompt_version,
            },
            models={
                "brain": brain_decision.model,
                "mouth": mouth_output.model,
            },
            latency_ms=total_latency_ms,
        ),
    )
    validate_turn_response(request, response)

    total_tokens_in = brain_decision.usage.tokens_in + mouth_output.usage.tokens_in
    total_tokens_out = brain_decision.usage.tokens_out + mouth_output.usage.tokens_out
    total_cost = brain_decision.cost_estimate + mouth_output.cost_estimate
    final_error = mouth_output.error_code or brain_decision.error_code

    _emit_ops(
        deps.ops_logger,
        request,
        event="turn_complete",
        stage="orchestrator",
        model=f"{brain_decision.model}+{mouth_output.model}",
        prompt_version=f"{brain_decision.prompt_version}+{mouth_output.prompt_version}",
        latency_ms=total_latency_ms,
        tokens_in=total_tokens_in,
        tokens_out=total_tokens_out,
        cost_estimate=total_cost,
        outcome="degraded" if overall_status == "degraded" else "ok",
        error_code=final_error,
    )

    # 7. Isolated dialogue training log (opt-in only + second crisis safety scan before write)
    if deps.dialogue_logger is not None and deps.dialogue_logger.enabled:
        dialogue_record = DialogueDataRecord(
            data_source=deps.dialogue_logger.data_source,
            request_id=request.request_id,
            session_id=hash_session_id(request.session_id),
            scene=request.scene,
            npc_id=request.npc.npc_id,
            persona_ref=persona.persona_ref,
            status=overall_status,
            request_summary=_summarize_request_for_dialogue_log(sanitized_request),
            player_move=final_player_move,
            brain_intent=brain_decision.intent,
            offer_id=final_offer_id,
            revealed_fact_ids=revealed_facts,
            mouth_raw_text=mouth_output.raw_text,
            gate_hits=mouth_output.gate_hits,
            final_messages=[msg.text for msg in response.messages],
            prompt_versions=response.meta.prompt_versions,
            models=response.meta.models,
        )
        if any(is_crisis_text(text, deps.gate_rules) for text in dialogue_record.all_texts()):
            _emit_ops(
                deps.ops_logger,
                request,
                event="dialogue_log_skipped_crisis",
                stage="crisis",
                model="rule_engine",
                prompt_version=deps.gate_rules.version_ref,
                latency_ms=0,
                tokens_in=0,
                tokens_out=0,
                cost_estimate=0.0,
                outcome="ok",
                level="WARNING",
            )
        else:
            deps.dialogue_logger.log_turn(dialogue_record)

    return response

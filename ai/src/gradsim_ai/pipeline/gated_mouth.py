"""Gated mouth orchestration: max 1 rewrite on AI-style hits with full cost accounting."""

from gradsim_ai.contracts.errors import ErrorCode
from gradsim_ai.contracts.gate import GateRulesConfig
from gradsim_ai.contracts.persona import PersonaCard
from gradsim_ai.contracts.turn import NpcMessage, TurnRequest
from gradsim_ai.gate import check_npc_output
from gradsim_ai.llm_gateway.client import RouteCompleter
from gradsim_ai.llm_gateway.types import TokenUsage
from gradsim_ai.pipeline.brain import BrainDecision
from gradsim_ai.pipeline.mouth import (
    MouthOutput,
    _estimate_delay_ms,
    run_mouth,
    select_fallback_line,
)
from gradsim_ai.pipeline.prompts import PromptTemplate


def _merge_usage(first: TokenUsage, second: TokenUsage) -> TokenUsage:
    return TokenUsage(
        tokens_in=first.tokens_in + second.tokens_in,
        tokens_out=first.tokens_out + second.tokens_out,
        tokens_cached=first.tokens_cached + second.tokens_cached,
    )


def _degrade_with_accounting(
    request: TurnRequest,
    persona: PersonaCard,
    decision: BrainDecision,
    *,
    base_output: MouthOutput,
    content_blocked: bool,
    degrade_reason: str,
    error_code: ErrorCode | None,
    gate_hits: list[str],
    rewritten: bool,
    total_usage: TokenUsage,
    total_cost: float,
    total_latency_ms: int,
    total_attempts: int,
) -> MouthOutput:
    fallback_text = select_fallback_line(
        persona,
        intent=decision.intent,
        content_blocked=content_blocked,
        history=request.history,
        seed_key=request.request_id,
    )
    return MouthOutput(
        status="degraded",
        raw_text=base_output.raw_text,
        messages=[
            NpcMessage(
                type="text",
                text=fallback_text,
                delay_ms=_estimate_delay_ms(fallback_text),
            )
        ],
        prefill_used=base_output.prefill_used,
        prefill_applied=base_output.prefill_applied,
        truncated=False,
        rewritten=rewritten,
        gate_hits=gate_hits,
        content_blocked=content_blocked,
        degrade_reason=degrade_reason,
        error_code=error_code,
        attempts=total_attempts,
        model=base_output.model,
        prompt_version=base_output.prompt_version,
        usage=total_usage,
        cost_estimate=round(total_cost, 8),
        latency_ms=total_latency_ms,
    )


def run_gated_mouth(
    request: TurnRequest,
    persona: PersonaCard,
    decision: BrainDecision,
    router: RouteCompleter,
    mouth_prompt: PromptTemplate,
    rules: GateRulesConfig,
    *,
    route_name: str = "mouth",
    max_rewrites: int = 1,
    prefill_probability: float | None = None,
    deadline_monotonic: float | None = None,
) -> MouthOutput:
    """Run mouth stage guarded by output gate with at most ``max_rewrites`` rewrite(s).

    Cost accounting invariant:
        When a rewrite occurs, ``usage``, ``cost_estimate``, ``latency_ms``, and
        ``attempts`` strictly sum BOTH the initial call and the rewrite call—whether
        the rewrite passes or degrades.
    """
    first = run_mouth(
        request,
        persona,
        decision,
        router,
        mouth_prompt,
        route_name=route_name,
        prefill_probability=prefill_probability,
        deadline_monotonic=deadline_monotonic,
    )
    if first.status == "degraded":
        return first

    first_verdict = check_npc_output(
        first.messages,
        truncated=first.truncated,
        persona=persona,
        rules=rules,
        history=request.history,
    )
    if first_verdict.action == "pass":
        return first

    if first_verdict.action == "content_block":
        return _degrade_with_accounting(
            request,
            persona,
            decision,
            base_output=first,
            content_blocked=True,
            degrade_reason="gate_content_safety",
            error_code=None,
            gate_hits=first_verdict.matched_rule_ids,
            rewritten=False,
            total_usage=first.usage,
            total_cost=first.cost_estimate,
            total_latency_ms=first.latency_ms,
            total_attempts=first.attempts,
        )

    if max_rewrites <= 0:
        return _degrade_with_accounting(
            request,
            persona,
            decision,
            base_output=first,
            content_blocked=False,
            degrade_reason="gate_ai_style_blocked",
            error_code=ErrorCode.AI_OUTPUT_INVALID,
            gate_hits=first_verdict.matched_rule_ids,
            rewritten=False,
            total_usage=first.usage,
            total_cost=first.cost_estimate,
            total_latency_ms=first.latency_ms,
            total_attempts=first.attempts,
        )

    # For pure cross-turn repetition rewrite, disable prefill so starter won't repeat;
    # for RLHF AI-style hits, keep prefill forced on (1.0) to break customer-service tone.
    rep_only = first_verdict.matched_rule_ids == [rules.repetition_rule.rule_id]
    rewrite_prefill_prob = 0.0 if rep_only else 1.0
    second = run_mouth(
        request,
        persona,
        decision,
        router,
        mouth_prompt,
        route_name=route_name,
        rewrite_hint=first_verdict.rewrite_hint,
        prefill_probability=rewrite_prefill_prob,
        deadline_monotonic=deadline_monotonic,
    )
    total_usage = _merge_usage(first.usage, second.usage)
    total_cost = first.cost_estimate + second.cost_estimate
    total_latency_ms = first.latency_ms + second.latency_ms
    total_attempts = first.attempts + second.attempts

    if second.status == "degraded":
        return second.model_copy(
            update={
                "rewritten": True,
                "gate_hits": first_verdict.matched_rule_ids,
                "usage": total_usage,
                "cost_estimate": round(total_cost, 8),
                "latency_ms": total_latency_ms,
                "attempts": total_attempts,
            }
        )

    second_verdict = check_npc_output(
        second.messages,
        truncated=second.truncated,
        persona=persona,
        rules=rules,
        history=request.history,
    )
    if second_verdict.action == "pass":
        return second.model_copy(
            update={
                "rewritten": True,
                "gate_hits": first_verdict.matched_rule_ids,
                "usage": total_usage,
                "cost_estimate": round(total_cost, 8),
                "latency_ms": total_latency_ms,
                "attempts": total_attempts,
            }
        )

    combined_hits = list(
        dict.fromkeys([*first_verdict.matched_rule_ids, *second_verdict.matched_rule_ids])
    )
    if second_verdict.action == "content_block":
        return _degrade_with_accounting(
            request,
            persona,
            decision,
            base_output=second,
            content_blocked=True,
            degrade_reason="gate_content_safety",
            error_code=None,
            gate_hits=combined_hits,
            rewritten=True,
            total_usage=total_usage,
            total_cost=total_cost,
            total_latency_ms=total_latency_ms,
            total_attempts=total_attempts,
        )

    return _degrade_with_accounting(
        request,
        persona,
        decision,
        base_output=second,
        content_blocked=False,
        degrade_reason="gate_rewrite_failed",
        error_code=ErrorCode.AI_OUTPUT_INVALID,
        gate_hits=combined_hits,
        rewritten=True,
        total_usage=total_usage,
        total_cost=total_cost,
        total_latency_ms=total_latency_ms,
        total_attempts=total_attempts,
    )

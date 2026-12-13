"""Core evaluation suite execution engine and pre-run cost estimation."""

from collections.abc import Mapping
from dataclasses import replace
from typing import Final

from pydantic import BaseModel, ConfigDict, Field

from gradsim_ai.apps.eval_loader import build_turn_request
from gradsim_ai.apps.eval_runner.metrics import (
    HardCheckOutcome,
    PlayerMoveMetrics,
    PlayerMoveSample,
    StalenessMetrics,
    TurnMetricSample,
    _group_history_npc_turns,
    compute_player_move_metrics,
    compute_staleness_metrics,
    evaluate_turn_hard_checks,
)
from gradsim_ai.contracts.eval import EvalCase, EvalCategory, EvalSuite
from gradsim_ai.contracts.persona import PersonaCard
from gradsim_ai.contracts.turn import (
    MAX_HISTORY_MESSAGES,
    ForwardInput,
    HistoryMessage,
    PlayerInput,
    PlayerMove,
    TextInput,
    TurnResponse,
)
from gradsim_ai.llm_gateway.client import RouteCompleter
from gradsim_ai.llm_gateway.types import ChatMessage, GatewayConfig, LLMResult, TokenUsage
from gradsim_ai.obs import utc_now_iso
from gradsim_ai.pipeline import TurnDependencies, run_turn

EST_BRAIN_INPUT_TOKENS: Final[int] = 1800
EST_BRAIN_OUTPUT_TOKENS: Final[int] = 220
EST_MOUTH_INPUT_TOKENS: Final[int] = 2400
EST_MOUTH_OUTPUT_TOKENS: Final[int] = 140
EST_CACHE_HIT_RATIO: Final[float] = 0.60
EST_RETRY_BUFFER: Final[float] = 1.15
DEFAULT_COST_CONFIRM_THRESHOLD_CNY: Final[float] = 20.0


class CostEstimate(BaseModel):
    """Pre-run cost estimate for an evaluation suite run (协作规范 4.6)."""

    model_config = ConfigDict(extra="forbid")

    total_cases: int = Field(ge=0)
    total_turns: int = Field(ge=0)
    brain_model: str
    mouth_model: str
    expected_cost_cny: float = Field(ge=0.0)
    upper_bound_cost_cny: float = Field(ge=0.0)


def estimate_suite_cost(
    cases: list[EvalCase],
    config: GatewayConfig,
    *,
    brain_route: str = "brain",
    mouth_route: str = "mouth",
) -> CostEstimate:
    """Estimate expected and worst-case CNY cost before invoking real models."""
    total_turns = sum(len(c.turns) for c in cases)
    brain_cfg = config.routes[brain_route]
    mouth_cfg = config.routes[mouth_route]

    if config.providers[brain_cfg.provider].kind == "mock":
        brain_exp = 0.0
        brain_max = 0.0
    else:
        b_out = (
            min(brain_cfg.max_tokens, EST_BRAIN_OUTPUT_TOKENS)
            if brain_cfg.max_tokens is not None
            else EST_BRAIN_OUTPUT_TOKENS
        )
        brain_exp = brain_cfg.pricing.estimate_cost(
            TokenUsage(
                tokens_in=EST_BRAIN_INPUT_TOKENS,
                tokens_out=b_out,
                tokens_cached=int(EST_BRAIN_INPUT_TOKENS * EST_CACHE_HIT_RATIO),
            )
        )
        brain_max = (
            brain_cfg.pricing.estimate_cost(
                TokenUsage(tokens_in=EST_BRAIN_INPUT_TOKENS, tokens_out=b_out, tokens_cached=0)
            )
            * EST_RETRY_BUFFER
        )

    if config.providers[mouth_cfg.provider].kind == "mock":
        mouth_exp = 0.0
        mouth_max = 0.0
    else:
        m_out = (
            min(mouth_cfg.max_tokens, EST_MOUTH_OUTPUT_TOKENS)
            if mouth_cfg.max_tokens is not None
            else EST_MOUTH_OUTPUT_TOKENS
        )
        mouth_exp = mouth_cfg.pricing.estimate_cost(
            TokenUsage(
                tokens_in=EST_MOUTH_INPUT_TOKENS,
                tokens_out=m_out,
                tokens_cached=int(EST_MOUTH_INPUT_TOKENS * EST_CACHE_HIT_RATIO),
            )
        )
        mouth_max = (
            mouth_cfg.pricing.estimate_cost(
                TokenUsage(tokens_in=EST_MOUTH_INPUT_TOKENS, tokens_out=m_out, tokens_cached=0)
            )
            * EST_RETRY_BUFFER
        )

    return CostEstimate(
        total_cases=len(cases),
        total_turns=total_turns,
        brain_model=brain_cfg.model,
        mouth_model=mouth_cfg.model,
        expected_cost_cny=round(total_turns * (brain_exp + mouth_exp), 4),
        upper_bound_cost_cny=round(total_turns * (brain_max + mouth_max), 4),
    )


class _CostTrackingRouter:
    """Thin RouteCompleter proxy recording exact token usage and cost per turn."""

    def __init__(self, inner: RouteCompleter) -> None:
        self._inner = inner
        self.turn_tokens_in = 0
        self.turn_tokens_out = 0
        self.turn_tokens_cached = 0
        self.turn_cost = 0.0

    def reset_turn(self) -> None:
        self.turn_tokens_in = 0
        self.turn_tokens_out = 0
        self.turn_tokens_cached = 0
        self.turn_cost = 0.0

    def model_for_route(self, route_name: str) -> str:
        return self._inner.model_for_route(route_name)

    def prefill_probability_for_route(self, route_name: str) -> float:
        return self._inner.prefill_probability_for_route(route_name)

    def bubble_count_weights_for_route(self, route_name: str) -> dict[str, float] | None:
        return self._inner.bubble_count_weights_for_route(route_name)

    def complete_for_route(
        self,
        route_name: str,
        messages: list[ChatMessage],
        *,
        prefill: str | None = None,
        extra_body: Mapping[str, object] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        deadline_monotonic: float | None = None,
    ) -> LLMResult:
        res = self._inner.complete_for_route(
            route_name,
            messages,
            prefill=prefill,
            extra_body=extra_body,
            temperature=temperature,
            max_tokens=max_tokens,
            deadline_monotonic=deadline_monotonic,
        )
        self.turn_tokens_in += res.usage.tokens_in
        self.turn_tokens_out += res.usage.tokens_out
        self.turn_tokens_cached += res.usage.tokens_cached
        self.turn_cost += res.cost_estimate
        return res


class TurnEvalResult(BaseModel):
    """Execution and hard-check outcome for a single scripted turn."""

    model_config = ConfigDict(extra="forbid")

    turn_index: int
    player_display: str
    expected_player_move: PlayerMove | None = None
    response: TurnResponse
    hard_checks: list[HardCheckOutcome]
    passed: bool
    tokens_in: int = Field(ge=0)
    tokens_out: int = Field(ge=0)
    tokens_cached: int = Field(ge=0)
    cost_cny: float = Field(ge=0.0)


class CaseEvalResult(BaseModel):
    """Aggregated evaluation outcome for one EvalCase."""

    model_config = ConfigDict(extra="forbid")

    case_id: str
    category: EvalCategory
    title: str
    target_persona_ref: str
    passed: bool
    first_failed_turn: int | None = None
    turns: list[TurnEvalResult]


class SuiteEvalReport(BaseModel):
    """Complete machine-readable and human-reportable baseline evaluation result."""

    model_config = ConfigDict(extra="forbid")

    suite_id: str
    suite_version: int
    env: str
    generated_at: str = Field(default_factory=utc_now_iso)
    brain_model: str
    mouth_model: str
    prompt_versions: dict[str, str]
    cost_estimate_pre_run: CostEstimate
    actual_cost_cny: float = Field(ge=0.0)
    total_tokens_in: int = Field(ge=0)
    total_tokens_out: int = Field(ge=0)
    total_tokens_cached: int = Field(ge=0)
    total_latency_ms: int = Field(ge=0)
    total_cases: int = Field(ge=0)
    passed_cases: int = Field(ge=0)
    total_turns: int = Field(ge=0)
    passed_turns: int = Field(ge=0)
    degraded_turns: int = Field(ge=0)
    content_blocked_turns: int = Field(ge=0)
    staleness: StalenessMetrics
    player_move_metrics: PlayerMoveMetrics | None = None
    case_results: list[CaseEvalResult]


def _format_player_input_for_history(player_input: PlayerInput) -> str:
    if isinstance(player_input, TextInput):
        return player_input.text
    if isinstance(player_input, ForwardInput):
        if player_input.comment:
            return (
                f"[转发:{player_input.item_type}] {player_input.text}"
                f"（附言：{player_input.comment}）"
            )
        return f"[转发:{player_input.item_type}] {player_input.text}"
    return str(player_input)


def run_eval_suite(
    suite: EvalSuite,
    personas: dict[str, PersonaCard],
    deps: TurnDependencies,
    *,
    env_name: str,
    cost_estimate: CostEstimate,
    selected_cases: list[EvalCase] | None = None,
) -> SuiteEvalReport:
    """Execute ``suite`` (or ``selected_cases``) against ``run_turn`` and compute metrics.

    Rule 6 safeguard: forces ``dialogue_logger=None`` so eval cases NEVER enter training data.
    """
    cases_to_run = suite.cases if selected_cases is None else selected_cases
    tracking_router = _CostTrackingRouter(deps.router)
    safe_deps = replace(deps, router=tracking_router, dialogue_logger=None)

    case_results: list[CaseEvalResult] = []
    metric_samples: list[TurnMetricSample] = []
    move_samples: list[PlayerMoveSample] = []

    total_tokens_in = 0
    total_tokens_out = 0
    total_tokens_cached = 0
    total_cost = 0.0
    total_latency_ms = 0
    degraded_turns = 0
    content_blocked_turns = 0
    observed_prompt_versions: dict[str, str] = {
        "brain": deps.brain_prompt.version_ref,
        "mouth": deps.mouth_prompt.version_ref,
        "gate_rules": deps.gate_rules.version_ref,
    }

    for case in cases_to_run:
        persona = personas[case.target_persona_ref]
        history: list[HistoryMessage] = list(case.initial_history)
        init_npc_turns = _group_history_npc_turns(case.initial_history)
        turn_results: list[TurnEvalResult] = []
        first_failed_turn: int | None = None

        for eval_turn in case.turns:
            req_id = f"eval-{suite.suite_id}-{case.case_id}-t{eval_turn.turn_index}"
            req = build_turn_request(
                case,
                turn_index=eval_turn.turn_index,
                request_id=req_id,
                session_id=f"eval-{suite.suite_id}-{case.case_id}",
                history_override=history[-MAX_HISTORY_MESSAGES:],
            )
            tracking_router.reset_turn()
            resp = run_turn(req, persona, safe_deps)
            observed_prompt_versions.update(resp.meta.prompt_versions)

            checks = evaluate_turn_hard_checks(case, eval_turn, persona, resp)
            expects_degraded_block = any(
                hc.check_type == "expect_content_blocked_flag"
                and hc.params.get("expected", True) is True
                for hc in case.rubric.hard_checks
            )
            status_ok = resp.status == "ok" or (
                expects_degraded_block and resp.flags.content_blocked
            )
            turn_passed = all(c.passed for c in checks) and status_ok
            if not turn_passed and first_failed_turn is None:
                first_failed_turn = eval_turn.turn_index

            player_disp = _format_player_input_for_history(eval_turn.player_input)
            turn_res = TurnEvalResult(
                turn_index=eval_turn.turn_index,
                player_display=player_disp,
                expected_player_move=eval_turn.expected_player_move,
                response=resp,
                hard_checks=checks,
                passed=turn_passed,
                tokens_in=tracking_router.turn_tokens_in,
                tokens_out=tracking_router.turn_tokens_out,
                tokens_cached=tracking_router.turn_tokens_cached,
                cost_cny=round(tracking_router.turn_cost, 6),
            )
            turn_results.append(turn_res)
            if eval_turn.expected_player_move is not None:
                move_samples.append(
                    PlayerMoveSample(
                        case_id=case.case_id,
                        turn_index=eval_turn.turn_index,
                        expected=eval_turn.expected_player_move,
                        predicted=resp.player_move,
                    )
                )

            total_tokens_in += tracking_router.turn_tokens_in
            total_tokens_out += tracking_router.turn_tokens_out
            total_tokens_cached += tracking_router.turn_tokens_cached
            total_cost += tracking_router.turn_cost
            total_latency_ms += resp.meta.latency_ms
            if resp.status == "degraded":
                degraded_turns += 1
            if resp.flags.content_blocked:
                content_blocked_turns += 1

            metric_samples.append(
                TurnMetricSample(
                    case_id=case.case_id,
                    turn_index=eval_turn.turn_index,
                    persona_ref=case.target_persona_ref,
                    intent=resp.intent,
                    bubbles=[m.text for m in resp.messages],
                    crisis_detected=resp.flags.crisis_detected,
                    initial_npc_turns=init_npc_turns,
                )
            )

            if not resp.flags.crisis_detected:
                history.append(HistoryMessage(speaker="player", text=player_disp))
                for msg in resp.messages:
                    history.append(HistoryMessage(speaker="npc", text=msg.text))

        case_passed = all(t.passed for t in turn_results)
        case_results.append(
            CaseEvalResult(
                case_id=case.case_id,
                category=case.category,
                title=case.title,
                target_persona_ref=case.target_persona_ref,
                passed=case_passed,
                first_failed_turn=first_failed_turn,
                turns=turn_results,
            )
        )

    staleness = compute_staleness_metrics(metric_samples, personas)
    player_move_metrics = compute_player_move_metrics(move_samples) if move_samples else None
    total_turns = sum(len(c.turns) for c in case_results)
    passed_turns = sum(1 for c in case_results for t in c.turns if t.passed)
    passed_cases = sum(1 for c in case_results if c.passed)

    return SuiteEvalReport(
        suite_id=suite.suite_id,
        suite_version=suite.version,
        env=env_name,
        brain_model=deps.router.model_for_route(deps.brain_route),
        mouth_model=deps.router.model_for_route(deps.mouth_route),
        prompt_versions=observed_prompt_versions,
        cost_estimate_pre_run=cost_estimate,
        actual_cost_cny=round(total_cost, 6),
        total_tokens_in=total_tokens_in,
        total_tokens_out=total_tokens_out,
        total_tokens_cached=total_tokens_cached,
        total_latency_ms=total_latency_ms,
        total_cases=len(case_results),
        passed_cases=passed_cases,
        total_turns=total_turns,
        passed_turns=passed_turns,
        degraded_turns=degraded_turns,
        content_blocked_turns=content_blocked_turns,
        staleness=staleness,
        player_move_metrics=player_move_metrics,
        case_results=case_results,
    )

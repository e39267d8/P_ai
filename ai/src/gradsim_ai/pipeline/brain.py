"""NPC brain stage: prompt assembly, relaxed JSON parsing, whitelist check, and safe fallback."""

import json
import re
from typing import Final, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from gradsim_ai.contracts.errors import (
    BadRequestError,
    ErrorCode,
    ModelOutputError,
    ProviderContentBlocked,
    UpstreamError,
)
from gradsim_ai.contracts.persona import PersonaCard
from gradsim_ai.contracts.turn import (
    PLAYER_MOVES,
    ForwardInput,
    PlayerMove,
    TextInput,
    TurnRequest,
)
from gradsim_ai.llm_gateway.client import RouteCompleter
from gradsim_ai.llm_gateway.types import ChatMessage, LLMResult, TokenUsage
from gradsim_ai.pipeline.prompts import PromptTemplate

MAX_INNER_THOUGHT_LEN: Final[int] = 100
MAX_REPLY_DIRECTIVE_LEN: Final[int] = 60

# Ordered neutral/non-concession intents used as safe fallback when persona.fallback_intent
# is absent from allowed_intents. Concession/reveal intents are intentionally excluded.
NEUTRAL_FALLBACK_INTENTS: Final[tuple[str, ...]] = (
    "deflect",
    "practical_advice",
    "refuse",
    "harsh_truth",
    "pressure",
    "redirect_to_negotiation",
)

_JSON_FENCE_RE: Final[re.Pattern[str]] = re.compile(
    r"^\s*```(?:json)?\s*(.*?)\s*```\s*$",
    re.DOTALL | re.IGNORECASE,
)


class BrainRawOutput(BaseModel):
    """Schema for parsing raw LLM brain JSON (contract v0.2).

    Uses ``extra="ignore"`` (NOT ``ContractModel``) so harmless extra keys emitted
    by an LLM do not trigger unnecessary paid regeneration attempts.
    """

    model_config = ConfigDict(extra="ignore")

    player_move: str = Field(min_length=1, max_length=64)
    intent: str = Field(min_length=1, max_length=64)
    offer_id: str | None = None
    revealed_fact_ids: list[str] = Field(default_factory=list)
    inner_thought: str = Field(min_length=1, max_length=MAX_INNER_THOUGHT_LEN)
    reply_directive: str = Field(min_length=1, max_length=MAX_REPLY_DIRECTIVE_LEN)


class BrainDecision(BaseModel):
    """Validated internal output of the brain stage passed to mouth and orchestrator."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok", "degraded"]
    player_move: PlayerMove | None = None
    intent: str = Field(min_length=1, max_length=64)
    offer_id: str | None = None
    revealed_fact_ids: list[str] = Field(default_factory=list)
    inner_thought: str
    reply_directive: str
    content_blocked: bool = False
    degrade_reason: str | None = None
    error_code: ErrorCode | None = None
    attempts: int = Field(ge=1)
    model: str = Field(min_length=1)
    prompt_version: str = Field(min_length=1)
    usage: TokenUsage = Field(default_factory=TokenUsage)
    cost_estimate: float = Field(default=0.0, ge=0.0)
    latency_ms: int = Field(default=0, ge=0)


def _validate_request_against_persona(request: TurnRequest, persona: PersonaCard) -> None:
    """Enforce caller-side vocabulary invariants before invoking any LLM (TD-009, TD-010)."""
    if request.npc.persona_ref != persona.persona_ref:
        raise BadRequestError(
            f"Request persona_ref {request.npc.persona_ref!r} does not match "
            f"loaded persona {persona.persona_ref!r}"
        )

    unknown_intents = sorted(set(request.allowed_intents) - set(persona.intents))
    if unknown_intents:
        raise BadRequestError(
            f"Request allowed_intents {unknown_intents} not declared in persona "
            f"{persona.persona_ref!r}"
        )

    if request.state_summary.mood not in persona.moods:
        raise BadRequestError(
            f"Request state_summary.mood {request.state_summary.mood!r} not declared in "
            f"persona {persona.persona_ref!r}"
        )


def select_safe_fallback_intent(request: TurnRequest, persona: PersonaCard) -> str:
    """Select a neutral, non-concession intent within ``request.allowed_intents``.

    Prevents players from deliberately triggering content-moderation degradation to
    force a concession intent that happens to sit at ``allowed_intents[0]``.
    """
    if persona.fallback_intent in request.allowed_intents:
        return persona.fallback_intent
    allowed_set = set(request.allowed_intents)
    for neutral_intent in NEUTRAL_FALLBACK_INTENTS:
        if neutral_intent in allowed_set:
            return neutral_intent
    return request.allowed_intents[0]


def _build_system_prompt(persona: PersonaCard, prompt_template: PromptTemplate) -> str:
    """Place stable rules and persona fields in the system prefix to maximize prefix caching."""
    sections = [
        prompt_template.content,
        "## 角色人设",
        f"- 姓名：{persona.display_name}（{persona.role} / {persona.archetype}）",
        f"- 背景：{persona.background}",
        "- 核心动机：" + "；".join(persona.core_motivations),
        "- 软肋痛点：" + "；".join(persona.vulnerabilities),
        "- 禁区红线：" + "；".join(persona.taboos),
        "- 立场规则：" + "；".join(persona.stance_rules),
    ]
    return "\n".join(sections)


def _format_player_input(request: TurnRequest) -> str:
    player_input = request.player_input
    if isinstance(player_input, TextInput):
        return f"玩家发言：{player_input.text}"
    if isinstance(player_input, ForwardInput):
        parts = [
            f"玩家转发了一条 {player_input.item_type}（id={player_input.item_id}）：",
            f"内容：{player_input.text}",
        ]
        if player_input.subtext_tags:
            parts.append("潜台词标签：" + ", ".join(player_input.subtext_tags))
        if player_input.comment:
            parts.append(f"玩家附言：{player_input.comment}")
        return "\n".join(parts)
    raise BadRequestError(f"Unsupported player_input type: {type(player_input).__name__}")


def _build_user_context(request: TurnRequest) -> str:
    state = request.state_summary
    facts_block = (
        "\n".join(f"  - {fact.fact_id}: {fact.text}" for fact in request.allowed_facts)
        if request.allowed_facts
        else "  （无允许透露的新事实，revealed_fact_ids 必须为空数组 []）"
    )
    history_block = (
        "\n".join(
            f"  - {'玩家' if item.speaker == 'player' else 'NPC'}: {item.text}"
            for item in request.history
        )
        if request.history
        else "  （本场景首轮对话）"
    )
    intents_json = json.dumps(request.allowed_intents, ensure_ascii=False)
    lines = [
        f"场景：{request.scene}",
        f"对话模式：{request.mode}",
        f"时间：第 {state.semester} 学期 第 {state.day} 天",
        f"NPC 当前情绪：{state.mood}",
        f"玩家属性：{json.dumps(state.player_attrs, ensure_ascii=False)}",
        f"双方关系：{json.dumps(state.relation, ensure_ascii=False)}",
        f"本轮允许意图（allowed_intents）：{intents_json}",
        "本轮允许透露事实（allowed_facts）：",
        facts_block,
    ]
    if request.already_revealed_fact_ids:
        lines.append(
            "前序回合已透露事实（already_revealed_fact_ids，勿当作新消息复读）："
            + json.dumps(request.already_revealed_fact_ids, ensure_ascii=False)
        )
    if request.mode == "negotiation" and request.negotiation is not None:
        neg = request.negotiation
        lines.extend(
            [
                "## 当前博弈局势（negotiation）",
                f"- 议题（{neg.issue_id}）：{neg.issue_summary}",
                f"- 玩家诉求（{neg.player_ask_id}）：{neg.player_ask_text}",
                f"- 当前松动档位（persuasion_band）：{neg.persuasion_band}",
                f"- 回合进度：第 {neg.round_index} / {neg.max_rounds} 轮",
            ]
        )
        if neg.played_chips:
            lines.append("- 本回合玩家打出的筹码（结构化真实状态）：")
            for chip in neg.played_chips:
                lines.append(f"  - [{chip.chip_id}] {chip.label}：{chip.summary}")
        if neg.prior_chip_labels:
            lines.append("- 本场已打出过的筹码：" + "、".join(neg.prior_chip_labels))
        if request.allowed_offers:
            lines.append("- 本轮允许提出的已解锁方案（allowed_offers）：")
            for offer in request.allowed_offers:
                lines.append(f"  - {offer.offer_id}: {offer.text}")
        else:
            lines.append(
                "- 本轮允许提出的已解锁方案（allowed_offers）：（无，offer_id 必须为 null）"
            )
    else:
        lines.append(
            "本轮模式为日常聊天（chat），offer_id 必须为 null，严禁许下改变硬性要求的承诺。"
        )

    if request.npc_context is not None:
        ctx = request.npc_context
        ctx_lines: list[str] = []
        if ctx.current_agenda:
            ctx_lines.append(f"- 当前在忙的事（current_agenda）：{ctx.current_agenda}")
        if ctx.patience_band:
            ctx_lines.append(f"- 当前耐心档位（patience_band）：{ctx.patience_band}")
        if ctx.energy_band:
            ctx_lines.append(f"- 当前精力档位（energy_band）：{ctx.energy_band}")
        if ctx.core_memories:
            ctx_lines.append("- 核心记忆：" + "；".join(ctx.core_memories))
        if ctx.retrieved_memories:
            ctx_lines.append("- 相关事件记忆：" + "；".join(ctx.retrieved_memories))
        if ctx.reflections:
            ctx_lines.append("- 对玩家的近期总体印象：" + "；".join(ctx.reflections))
        if ctx.self_canon:
            ctx_lines.append("- 角色此前自述设定（避免前后矛盾）：" + "；".join(ctx.self_canon))
        if ctx.bible_topic_chunks:
            ctx_lines.append("- 当前话题相关背景片段：")
            for chunk in ctx.bible_topic_chunks:
                ctx_lines.append(f"  - [{chunk.topic}] {chunk.content}")
        if ctx_lines:
            lines.append("## NPC 动态上下文")
            lines.extend(ctx_lines)

    if request.attachments:
        lines.append("## 本轮玩家提交的结构化附件（attachments）")
        for att in request.attachments:
            lines.append(f"  - [{att.kind}] {att.title}：{att.summary}")
    else:
        lines.append("本轮玩家提交的结构化附件（attachments）：（无）")

    lines.extend(
        [
            "近期对话历史：",
            history_block,
            "本轮玩家输入：",
            _format_player_input(request),
        ]
    )
    return "\n".join(lines)


def extract_json_object(raw_text: str) -> dict[str, object]:
    """Extract a JSON object from raw model text, stripping optional Markdown code fences."""
    cleaned = raw_text.strip()
    fence_match = _JSON_FENCE_RE.match(cleaned)
    if fence_match is not None:
        cleaned = fence_match.group(1).strip()

    try:
        parsed: object = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ModelOutputError(f"Brain output is not valid JSON: {exc.msg}") from exc

    if not isinstance(parsed, dict):
        raise ModelOutputError(f"Brain output must be a JSON object, got {type(parsed).__name__}")
    return parsed


def parse_and_validate_brain_output(
    raw_text: str,
    request: TurnRequest,
) -> BrainRawOutput:
    """Parse raw brain JSON and enforce player_move, intent, offer_id, and fact whitelists."""
    data = extract_json_object(raw_text)
    try:
        parsed = BrainRawOutput.model_validate(data)
    except ValidationError as exc:
        first_err = exc.errors(include_url=False)[0]
        loc = ".".join(str(p) for p in first_err["loc"]) or "<root>"
        raise ModelOutputError(
            f"Brain JSON failed schema validation at {loc}: {first_err['msg']}"
        ) from exc

    if parsed.player_move not in PLAYER_MOVES:
        raise ModelOutputError(
            f"player_move {parsed.player_move!r} is not in allowed enum {list(PLAYER_MOVES)}"
        )

    if parsed.intent not in request.allowed_intents:
        raise ModelOutputError(
            f"Intent {parsed.intent!r} is not in allowed_intents {request.allowed_intents}"
        )

    normalized_offer = parsed.offer_id.strip() if isinstance(parsed.offer_id, str) else None
    if not normalized_offer or normalized_offer.lower() == "null":
        normalized_offer = None

    if normalized_offer is not None:
        if request.mode != "negotiation":
            raise ModelOutputError(
                f"offer_id {normalized_offer!r} is forbidden when mode={request.mode!r}; "
                "must be null"
            )
        allowed_offer_ids = [offer.offer_id for offer in request.allowed_offers]
        if normalized_offer not in allowed_offer_ids:
            raise ModelOutputError(
                f"offer_id {normalized_offer!r} is not in allowed_offers {allowed_offer_ids}"
            )

    allowed_fact_ids = {fact.fact_id for fact in request.allowed_facts}
    leaked_facts = [fid for fid in parsed.revealed_fact_ids if fid not in allowed_fact_ids]
    if leaked_facts:
        raise ModelOutputError(
            f"Disallowed fact_id(s) {leaked_facts} not in allowed_facts {sorted(allowed_fact_ids)}"
        )

    deduped_facts = list(dict.fromkeys(parsed.revealed_fact_ids))
    updates: dict[str, object] = {}
    if deduped_facts != parsed.revealed_fact_ids:
        updates["revealed_fact_ids"] = deduped_facts
    if normalized_offer != parsed.offer_id:
        updates["offer_id"] = normalized_offer
    return parsed.model_copy(update=updates) if updates else parsed


def _merge_usage(acc: TokenUsage, delta: TokenUsage) -> TokenUsage:
    return TokenUsage(
        tokens_in=acc.tokens_in + delta.tokens_in,
        tokens_out=acc.tokens_out + delta.tokens_out,
        tokens_cached=acc.tokens_cached + delta.tokens_cached,
    )


def _make_degraded_decision(
    request: TurnRequest,
    persona: PersonaCard,
    *,
    prompt_version: str,
    model: str,
    attempts: int,
    usage: TokenUsage,
    cost_estimate: float,
    latency_ms: int,
    degrade_reason: str,
    error_code: ErrorCode | None = None,
    content_blocked: bool = False,
) -> BrainDecision:
    fallback_intent = select_safe_fallback_intent(request, persona)
    return BrainDecision(
        status="degraded",
        player_move=None,
        intent=fallback_intent,
        offer_id=None,
        revealed_fact_ids=[],
        inner_thought="状态异常，先按保守方式回应。",
        reply_directive="按兜底台词回应；不让步；不透露事实",
        content_blocked=content_blocked,
        degrade_reason=degrade_reason,
        error_code=error_code,
        attempts=attempts,
        model=model,
        prompt_version=prompt_version,
        usage=usage,
        cost_estimate=round(cost_estimate, 8),
        latency_ms=latency_ms,
    )


def run_brain(
    request: TurnRequest,
    persona: PersonaCard,
    router: RouteCompleter,
    prompt_template: PromptTemplate,
    *,
    route_name: str = "brain",
    max_repair_attempts: int = 1,
    deadline_monotonic: float | None = None,
) -> BrainDecision:
    """Execute the NPC brain decision step with 1 repair retry and safe degradation.

    Raises:
        BadRequestError: If request persona_ref, allowed_intents, or mood violate persona schema.
        ProviderConfigError: Propagated directly so auth/balance issues are never masked.
    """
    _validate_request_against_persona(request, persona)

    base_messages = [
        ChatMessage(role="system", content=_build_system_prompt(persona, prompt_template)),
        ChatMessage(role="user", content=_build_user_context(request)),
    ]
    messages = list(base_messages)

    fallback_model = router.model_for_route(route_name)

    total_usage = TokenUsage()
    total_cost = 0.0
    total_latency_ms = 0
    last_model = fallback_model

    for attempt in range(1, max_repair_attempts + 2):
        try:
            llm_result: LLMResult = router.complete_for_route(
                route_name,
                messages,
                deadline_monotonic=deadline_monotonic,
            )
        except ProviderContentBlocked:
            return _make_degraded_decision(
                request,
                persona,
                prompt_version=prompt_template.version_ref,
                model=last_model,
                attempts=attempt,
                usage=total_usage,
                cost_estimate=total_cost,
                latency_ms=total_latency_ms,
                degrade_reason="provider_content_blocked",
                error_code=None,
                content_blocked=True,
            )
        except UpstreamError as exc:
            return _make_degraded_decision(
                request,
                persona,
                prompt_version=prompt_template.version_ref,
                model=last_model,
                attempts=attempt,
                usage=total_usage,
                cost_estimate=total_cost,
                latency_ms=total_latency_ms,
                degrade_reason=exc.code.value.lower(),
                error_code=exc.code,
                content_blocked=False,
            )

        last_model = llm_result.model
        total_usage = _merge_usage(total_usage, llm_result.usage)
        total_cost += llm_result.cost_estimate
        total_latency_ms += llm_result.latency_ms

        try:
            parsed = parse_and_validate_brain_output(llm_result.text, request)
        except ModelOutputError as exc:
            if attempt <= max_repair_attempts:
                messages = [
                    *base_messages,
                    ChatMessage(role="assistant", content=llm_result.text[:400] or "{}"),
                    ChatMessage(
                        role="user",
                        content=(
                            f"上一条 JSON 输出不合规：{exc.message}。"
                            "请严格按要求重新输出唯一一个合法 JSON 对象，"
                            "player_move 必须是 14 项枚举之一，"
                            "intent 必须在 allowed_intents 内，"
                            "offer_id 仅在 mode=negotiation 且命中 allowed_offers "
                            "时填写否则为 null，"
                            "revealed_fact_ids 必须在 allowed_facts 内，"
                            "reply_directive 不超过 60 字且用分号关键词。"
                        ),
                    ),
                ]
                continue
            return _make_degraded_decision(
                request,
                persona,
                prompt_version=prompt_template.version_ref,
                model=last_model,
                attempts=attempt,
                usage=total_usage,
                cost_estimate=total_cost,
                latency_ms=total_latency_ms,
                degrade_reason="ai_output_invalid",
                error_code=ErrorCode.AI_OUTPUT_INVALID,
                content_blocked=False,
            )

        return BrainDecision(
            status="ok",
            player_move=cast(PlayerMove, parsed.player_move),
            intent=parsed.intent,
            offer_id=parsed.offer_id,
            revealed_fact_ids=parsed.revealed_fact_ids,
            inner_thought=parsed.inner_thought,
            reply_directive=parsed.reply_directive,
            content_blocked=False,
            degrade_reason=None,
            error_code=None,
            attempts=attempt,
            model=last_model,
            prompt_version=prompt_template.version_ref,
            usage=total_usage,
            cost_estimate=round(total_cost, 8),
            latency_ms=total_latency_ms,
        )

    # Unreachable due to loop return, kept for exhaustive typing.
    return _make_degraded_decision(
        request,
        persona,
        prompt_version=prompt_template.version_ref,
        model=last_model,
        attempts=max_repair_attempts + 1,
        usage=total_usage,
        cost_estimate=total_cost,
        latency_ms=total_latency_ms,
        degrade_reason="ai_output_invalid",
        error_code=ErrorCode.AI_OUTPUT_INVALID,
    )

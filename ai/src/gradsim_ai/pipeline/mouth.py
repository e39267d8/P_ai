"""NPC mouth stage: prefix-cache-friendly prompt, anti-repetition prefill, and bubble splitting."""

import hashlib
import json
import re
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field

from gradsim_ai.contracts.errors import (
    BadRequestError,
    ErrorCode,
    ProviderContentBlocked,
    UpstreamError,
)
from gradsim_ai.contracts.persona import PersonaCard, SpeechConstraints
from gradsim_ai.contracts.turn import (
    ForwardInput,
    HistoryMessage,
    NpcMessage,
    TextInput,
    TurnRequest,
)
from gradsim_ai.llm_gateway.client import RouteCompleter
from gradsim_ai.llm_gateway.types import ChatMessage, LLMResult, TokenUsage
from gradsim_ai.pipeline.brain import BrainDecision
from gradsim_ai.pipeline.prompts import PromptTemplate

RECENT_NPC_TURN_WINDOW: Final[int] = 3
DEFAULT_MAX_REF_EXAMPLES: Final[int] = 3
SPECIAL_MARKER_DELAY_MS: Final[int] = 400
BASE_TYPING_DELAY_MS: Final[int] = 300
MS_PER_CHAR: Final[int] = 45
MAX_TYPING_DELAY_MS: Final[int] = 2500

_SENTENCE_END_PUNCT: Final[str] = "。！？!?；;"
_SPLIT_PUNCT: Final[str] = "。！？!?；;，,"
_SPECIAL_MARKER_RE: Final[re.Pattern[str]] = re.compile(r"^\[(?:表情:[^\]]+|已读不回)\]$")


class MouthOutput(BaseModel):
    """Normalized output of the mouth stage passed to T-08 gate and T-09 orchestrator."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok", "degraded"]
    raw_text: str
    messages: list[NpcMessage] = Field(min_length=1)
    target_bubble_count: int | None = None
    prefill_used: str | None = None
    prefill_applied: bool = False
    truncated: bool = False
    rewritten: bool = False
    gate_hits: list[str] = Field(default_factory=list)
    content_blocked: bool = False
    degrade_reason: str | None = None
    error_code: ErrorCode | None = None
    attempts: int = Field(ge=0)
    model: str = Field(min_length=1)
    prompt_version: str = Field(min_length=1)
    usage: TokenUsage = Field(default_factory=TokenUsage)
    cost_estimate: float = Field(default=0.0, ge=0.0)
    latency_ms: int = Field(default=0, ge=0)


def _hash_u64(seed: str) -> int:
    digest = hashlib.sha256(seed.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False)


def _hash_unit_float(seed: str) -> float:
    return _hash_u64(seed) / float(1 << 64)


def _recent_npc_turns(
    history: list[HistoryMessage],
    *,
    max_turns: int = RECENT_NPC_TURN_WINDOW,
) -> list[list[str]]:
    """Group consecutive NPC bubbles into turns and return the latest ``max_turns`` turns."""
    turns: list[list[str]] = []
    current: list[str] = []
    for msg in history:
        if msg.speaker == "npc":
            current.append(msg.text)
        elif current:
            turns.append(current)
            current = []
    if current:
        turns.append(current)
    return turns[-max_turns:]


def _recent_npc_texts(
    history: list[HistoryMessage],
    *,
    max_turns: int = RECENT_NPC_TURN_WINDOW,
) -> list[str]:
    return [text for turn in _recent_npc_turns(history, max_turns=max_turns) for text in turn]


def _estimate_delay_ms(text: str) -> int:
    if _SPECIAL_MARKER_RE.match(text):
        return SPECIAL_MARKER_DELAY_MS
    return min(MAX_TYPING_DELAY_MS, BASE_TYPING_DELAY_MS + len(text) * MS_PER_CHAR)


def build_mouth_system_prompt(persona: PersonaCard, prompt_template: PromptTemplate) -> str:
    """Build a stable system prompt containing ALL persona sample dialogues for prefix caching.

    Invariant (T-07 P1):
        Depends ONLY on ``persona`` and ``prompt_template`` so the system prompt is
        byte-for-byte identical across intents, moods, and turns for the same persona.
    """
    constraints = persona.speech_constraints
    forbidden = "、".join(constraints.forbidden_phrases) if constraints.forbidden_phrases else "无"
    example_lines: list[str] = []
    for idx, sample in enumerate(persona.sample_dialogues, start=1):
        meta_parts: list[str] = []
        if sample.intent:
            meta_parts.append(f"intent={sample.intent}")
        if sample.mood:
            meta_parts.append(f"mood={sample.mood}")
        meta = f"（{', '.join(meta_parts)}）" if meta_parts else ""
        bubbles_joined = "\n  ".join(sample.bubbles)
        example_lines.append(f"例 {idx}{meta} 场景：{sample.situation}\n  {bubbles_joined}")

    sections = [
        prompt_template.content,
        "## 角色表达风格",
        f"- 姓名：{persona.display_name}（{persona.role}）",
        "- 语气标签：" + "、".join(persona.tone_tags),
        "- 口癖（调味料：每轮最多用 1 个，最近用过的不要再用）：" + "、".join(persona.catchphrases),
        (
            f"- 气泡硬约束：最多 {constraints.max_bubbles} 条气泡，"
            f"每条最多 {constraints.max_chars_per_bubble} 字"
        ),
        f"- 严禁使用短语：{forbidden}",
        "## 全部参考示例台词",
        "\n".join(example_lines),
    ]
    return "\n".join(sections)


def select_reference_example_indices(
    persona: PersonaCard,
    *,
    intent: str,
    mood: str,
    max_examples: int = DEFAULT_MAX_REF_EXAMPLES,
) -> list[int]:
    """Deterministically pick 1-based example indices matching current intent and mood."""
    scored: list[tuple[int, int, int]] = []
    for idx, sample in enumerate(persona.sample_dialogues, start=1):
        if sample.intent == intent and sample.mood == mood:
            tier = 0
        elif sample.intent == intent:
            tier = 1
        elif sample.mood == mood:
            tier = 2
        else:
            tier = 3
        total_len = sum(len(b) for b in sample.bubbles)
        scored.append((tier, total_len, idx))

    scored.sort()
    return [idx for _, _, idx in scored[:max_examples]]


def select_target_bubble_count(
    request: TurnRequest,
    persona: PersonaCard,
    bubble_count_weights: dict[str, float] | None,
) -> int | None:
    """Deterministically select a per-turn target bubble count (ADR-008 Section 11.2)."""
    max_b = persona.speech_constraints.max_bubbles
    if request.target_bubble_count is not None:
        return max(1, min(max_b, request.target_bubble_count))
    if not bubble_count_weights:
        return None

    entries: list[tuple[int, float]] = []
    for key, weight in sorted(bubble_count_weights.items(), key=lambda kv: int(kv[0])):
        count = int(key)
        if 1 <= count <= max_b and weight > 0.0:
            entries.append((count, weight))
    if not entries:
        return None

    total = sum(w for _, w in entries)
    draw = _hash_unit_float(f"{request.request_id}:bubble_count") * total
    acc = 0.0
    for count, weight in entries:
        acc += weight
        if draw < acc:
            return count
    return entries[-1][0]


def select_prefill_starter(
    persona: PersonaCard,
    *,
    intent: str,
    history: list[HistoryMessage],
    seed_key: str,
    prefill_probability: float,
    target_bubble_count: int | None = None,
) -> str | None:
    """Deterministically choose an anti-repetition prefill starter at configured probability."""
    starters = persona.prefill_starters.get(intent)
    if not starters or prefill_probability <= 0.0:
        return None

    if prefill_probability < 1.0 and _hash_unit_float(f"{seed_key}:prefill_gate") >= (
        prefill_probability
    ):
        return None

    candidates = starters
    # When target is 1 bubble, skip standalone punctuation starters (e.g. "？") that coax newlines
    if target_bubble_count == 1:
        inline_starters = [s for s in starters if len(s.strip("？?！!。，, ")) > 0]
        if inline_starters:
            candidates = inline_starters

    recent = _recent_npc_texts(history)
    fresh = [s for s in candidates if not any(msg.startswith(s.strip()) for msg in recent)]
    pool = fresh if fresh else candidates
    return pool[_hash_u64(f"{seed_key}:prefill_pick") % len(pool)]


def select_fallback_line(
    persona: PersonaCard,
    *,
    intent: str,
    content_blocked: bool,
    history: list[HistoryMessage],
    seed_key: str,
) -> str:
    """Deterministically rotate persona fallback lines while avoiding recent repeats."""
    if content_blocked:
        pool = persona.fallback_lines["content_blocked"]
    elif intent in persona.fallback_lines:
        pool = persona.fallback_lines[intent]
    else:
        pool = persona.fallback_lines["default"]

    recent = _recent_npc_texts(history)
    fresh = [line for line in pool if line not in recent]
    candidates = fresh if fresh else pool
    return candidates[_hash_u64(f"{seed_key}:fallback_pick") % len(candidates)]


def _strip_speaker_prefix(line: str, display_name: str) -> str:
    text = line.strip()
    for sep in ("：", ":"):
        prefix = f"{display_name}{sep}"
        if text.startswith(prefix):
            text = text[len(prefix) :].strip()
    if len(text) >= 2 and text[0] in ('"', "“", "'") and text[-1] in ('"', "”", "'"):
        inner = text[1:-1].strip()
        if inner:
            text = inner
    return text


def _try_split_two(text: str, max_chars: int) -> tuple[str, str] | None:
    """Split an overlong line into two natural pieces near the midpoint if punctuation exists."""
    mid = len(text) // 2
    best_pos: int | None = None
    best_dist = len(text) + 1
    for idx, ch in enumerate(text):
        if ch in _SPLIT_PUNCT and 0 < idx < len(text) - 1:
            left_len = idx + 1
            right_len = len(text) - left_len
            if left_len <= max_chars and right_len <= max_chars:
                dist = abs(idx - mid)
                if dist < best_dist:
                    best_dist = dist
                    best_pos = idx
    if best_pos is None:
        return None
    left = text[: best_pos + 1].strip()
    right = text[best_pos + 1 :].strip()
    if not left or not right:
        return None
    return left, right


def _truncate_bubble(text: str, max_chars: int) -> tuple[str, bool]:
    """Truncate at sentence-end punctuation when possible; otherwise hard-truncate."""
    window = text[:max_chars]
    for idx in range(len(window) - 1, -1, -1):
        if window[idx] in _SENTENCE_END_PUNCT:
            candidate = window[: idx + 1].strip()
            if candidate:
                return candidate, False
    return window.strip(), True


def split_and_constrain_bubbles(
    raw_text: str,
    *,
    display_name: str,
    constraints: SpeechConstraints,
) -> tuple[list[NpcMessage], bool]:
    """Split newline-delimited raw text into contract-valid NpcMessages.

    Overlong bubble handling order (T-07 P2-3):
      1. Split into two bubbles at punctuation if ``max_bubbles`` allows;
      2. Truncate at sentence-end punctuation within ``max_chars_per_bubble``;
      3. Hard-truncate to ``max_chars_per_bubble`` and set ``truncated=True``.
    """
    cleaned_lines: list[str] = []
    for raw_line in raw_text.splitlines():
        line = _strip_speaker_prefix(raw_line, display_name)
        if line:
            cleaned_lines.append(line)

    if not cleaned_lines:
        return [], False

    max_chars = constraints.max_chars_per_bubble
    max_bubbles = constraints.max_bubbles
    final_texts: list[str] = []
    hard_truncated = False

    for idx, line in enumerate(cleaned_lines):
        if len(final_texts) >= max_bubbles:
            break
        if len(line) <= max_chars or _SPECIAL_MARKER_RE.match(line):
            final_texts.append(line)
            continue

        remaining_after = len(cleaned_lines) - idx - 1
        can_expand = len(final_texts) + 2 + min(remaining_after, 0) <= max_bubbles
        split_pair = _try_split_two(line, max_chars) if can_expand else None
        if split_pair is not None and len(final_texts) + 2 <= max_bubbles:
            final_texts.extend(split_pair)
            continue

        shortened, was_hard = _truncate_bubble(line, max_chars)
        if shortened:
            final_texts.append(shortened)
        if was_hard:
            hard_truncated = True

    messages = [
        NpcMessage(type="text", text=text, delay_ms=_estimate_delay_ms(text))
        for text in final_texts[:max_bubbles]
    ]
    return messages, hard_truncated


def _format_player_input(request: TurnRequest) -> str:
    player_input = request.player_input
    if isinstance(player_input, TextInput):
        return f"玩家：{player_input.text}"
    if isinstance(player_input, ForwardInput):
        parts = [
            f"玩家转发了 {player_input.item_type}：{player_input.text}",
        ]
        if player_input.comment:
            parts.append(f"玩家附言：{player_input.comment}")
        return "\n".join(parts)
    raise BadRequestError(f"Unsupported player_input type: {type(player_input).__name__}")


def _build_mouth_user_prompt(
    request: TurnRequest,
    persona: PersonaCard,
    decision: BrainDecision,
    *,
    target_bubble_count: int | None = None,
    rewrite_hint: str | None = None,
) -> str:
    approved_set = set(decision.revealed_fact_ids)
    approved_facts = [fact for fact in request.allowed_facts if fact.fact_id in approved_set]
    facts_block = (
        "\n".join(f"  - {fact.text}" for fact in approved_facts)
        if approved_facts
        else "  （无，严禁自行补充任何未提供事实）"
    )
    ref_indices = select_reference_example_indices(
        persona,
        intent=decision.intent,
        mood=request.state_summary.mood,
    )
    ref_label = "、".join(f"例 {i}" for i in ref_indices)

    history_block = (
        "\n".join(
            f"  - {'玩家' if item.speaker == 'player' else persona.display_name}: {item.text}"
            for item in request.history[-6:]
        )
        if request.history
        else "  （首轮对话）"
    )

    lines = [
        f"当前场景：{request.scene}",
        (
            "对话模式：日常聊天（严禁对论文目标、任务、实习许可等硬性要求许下具体承诺或擅自修改）"
            if request.mode == "chat"
            else "对话模式：博弈谈判"
        ),
        f"NPC 当前情绪：{request.state_summary.mood}",
        f"双方关系：{json.dumps(request.state_summary.relation, ensure_ascii=False)}",
        f"本轮重点参考：{ref_label}",
    ]
    if target_bubble_count is not None:
        if target_bubble_count == 1:
            lines.append("本轮目标气泡条数：1（严格只发 1 条短消息，绝不换行分条，一句话说清即可）")
        else:
            lines.append(
                f"本轮目标气泡条数：{target_bubble_count}"
                f"（严格只发 {target_bubble_count} 行气泡，用换行分隔，绝不多发）"
            )
    lines.extend(
        [
            "## 大脑决策（必须严格遵循）",
            f"- 意图（intent）：{decision.intent}",
            f"- 内心 OS：{decision.inner_thought}",
            f"- 回应要点：{decision.reply_directive}",
            "- 大脑批准透露的事实：",
            facts_block,
        ]
    )
    if request.mode == "negotiation" and request.negotiation is not None:
        if request.negotiation.played_chips:
            lines.append("## 本回合玩家打出的筹码（真实状态，可据此回应）")
            for chip in request.negotiation.played_chips:
                lines.append(f"  - {chip.label}：{chip.summary}")
        if decision.offer_id is not None:
            selected_offers = [o for o in request.allowed_offers if o.offer_id == decision.offer_id]
            if selected_offers:
                lines.extend(
                    [
                        (
                            "## 本轮需表达的方案"
                            "（须如实传达全部条款与条件，严禁擅自加码或漏掉附加条件）"
                        ),
                        f"  - {selected_offers[0].text}",
                    ]
                )
    if request.npc_context is not None:
        ctx = request.npc_context
        npc_lines: list[str] = []
        if ctx.current_agenda:
            npc_lines.append(f"- 当前在忙的事：{ctx.current_agenda}")
        if ctx.patience_band:
            npc_lines.append(f"- 当前耐心档位：{ctx.patience_band}")
        if ctx.energy_band:
            npc_lines.append(f"- 当前精力档位：{ctx.energy_band}")
        if ctx.bible_topic_chunks:
            for chunk in ctx.bible_topic_chunks:
                npc_lines.append(f"- 话题背景[{chunk.topic}]：{chunk.content}")
        if npc_lines:
            lines.append("## 角色当前处境")
            lines.extend(npc_lines)
    if request.attachments:
        lines.append("## 本轮玩家提交的真实附件")
        for att in request.attachments:
            lines.append(f"  - [{att.kind}] {att.title}：{att.summary}")
    lines.extend(
        [
            "## 近期对话",
            history_block,
            "## 本轮玩家输入",
            _format_player_input(request),
        ]
    )
    recent_npc = _recent_npc_texts(request.history)
    if recent_npc:
        lines.extend(
            [
                "## 你最近已经说过的话（避免复读同样的开头、口癖和催促句式）",
                "\n".join(f"  - {text}" for text in recent_npc),
            ]
        )
    if rewrite_hint:
        lines.extend(["## 重写修正要求（务必遵守）", rewrite_hint])
    return "\n".join(lines)


def _make_degraded_mouth_output(
    request: TurnRequest,
    persona: PersonaCard,
    decision: BrainDecision,
    *,
    prompt_version: str,
    model: str,
    attempts: int,
    content_blocked: bool,
    degrade_reason: str,
    error_code: ErrorCode | None,
    usage: TokenUsage | None = None,
    cost_estimate: float = 0.0,
    latency_ms: int = 0,
    raw_text: str = "",
) -> MouthOutput:
    fallback_text = select_fallback_line(
        persona,
        intent=decision.intent,
        content_blocked=content_blocked,
        history=request.history,
        seed_key=request.request_id,
    )
    msg = NpcMessage(
        type="text",
        text=fallback_text,
        delay_ms=_estimate_delay_ms(fallback_text),
    )
    return MouthOutput(
        status="degraded",
        raw_text=raw_text or fallback_text,
        messages=[msg],
        prefill_used=None,
        prefill_applied=False,
        truncated=False,
        content_blocked=content_blocked,
        degrade_reason=degrade_reason,
        error_code=error_code,
        attempts=attempts,
        model=model,
        prompt_version=prompt_version,
        usage=usage or TokenUsage(),
        cost_estimate=round(cost_estimate, 8),
        latency_ms=latency_ms,
    )


def run_mouth(
    request: TurnRequest,
    persona: PersonaCard,
    decision: BrainDecision,
    router: RouteCompleter,
    prompt_template: PromptTemplate,
    *,
    route_name: str = "mouth",
    rewrite_hint: str | None = None,
    prefill_probability: float | None = None,
    deadline_monotonic: float | None = None,
) -> MouthOutput:
    """Render a validated ``BrainDecision`` into persona-authentic WeChat bubbles.

    Short-circuits with zero LLM calls when ``decision.status == "degraded"``.
    Propagates ``ProviderConfigError`` directly without masking ops failures.
    """
    configured_model = router.model_for_route(route_name)

    if decision.status == "degraded":
        return _make_degraded_mouth_output(
            request,
            persona,
            decision,
            prompt_version=prompt_template.version_ref,
            model=configured_model,
            attempts=0,
            content_blocked=decision.content_blocked,
            degrade_reason=decision.degrade_reason or "brain_degraded",
            error_code=decision.error_code,
        )

    target_bubbles = select_target_bubble_count(
        request,
        persona,
        router.bubble_count_weights_for_route(route_name),
    )
    effective_prob = (
        router.prefill_probability_for_route(route_name)
        if prefill_probability is None
        else prefill_probability
    )
    prefill = select_prefill_starter(
        persona,
        intent=decision.intent,
        history=request.history,
        seed_key=request.request_id,
        prefill_probability=effective_prob,
        target_bubble_count=target_bubbles,
    )

    messages = [
        ChatMessage(role="system", content=build_mouth_system_prompt(persona, prompt_template)),
        ChatMessage(
            role="user",
            content=_build_mouth_user_prompt(
                request,
                persona,
                decision,
                target_bubble_count=target_bubbles,
                rewrite_hint=rewrite_hint,
            ),
        ),
    ]

    try:
        llm_result: LLMResult = router.complete_for_route(
            route_name,
            messages,
            prefill=prefill,
            deadline_monotonic=deadline_monotonic,
        )
    except ProviderContentBlocked:
        return _make_degraded_mouth_output(
            request,
            persona,
            decision,
            prompt_version=prompt_template.version_ref,
            model=configured_model,
            attempts=1,
            content_blocked=True,
            degrade_reason="provider_content_blocked",
            error_code=None,
        )
    except UpstreamError as exc:
        return _make_degraded_mouth_output(
            request,
            persona,
            decision,
            prompt_version=prompt_template.version_ref,
            model=configured_model,
            attempts=1,
            content_blocked=False,
            degrade_reason=exc.code.value.lower(),
            error_code=exc.code,
        )

    bubbles, hard_truncated = split_and_constrain_bubbles(
        llm_result.text,
        display_name=persona.display_name,
        constraints=persona.speech_constraints,
    )
    if not bubbles:
        return _make_degraded_mouth_output(
            request,
            persona,
            decision,
            prompt_version=prompt_template.version_ref,
            model=llm_result.model,
            attempts=1,
            content_blocked=False,
            degrade_reason="mouth_empty_output",
            error_code=ErrorCode.AI_OUTPUT_INVALID,
            usage=llm_result.usage,
            cost_estimate=llm_result.cost_estimate,
            latency_ms=llm_result.latency_ms,
            raw_text=llm_result.text,
        )

    return MouthOutput(
        status="ok",
        raw_text=llm_result.text,
        messages=bubbles,
        target_bubble_count=target_bubbles,
        prefill_used=prefill,
        prefill_applied=llm_result.prefill_applied,
        truncated=hard_truncated,
        content_blocked=False,
        degrade_reason=None,
        error_code=None,
        attempts=1,
        model=llm_result.model,
        prompt_version=prompt_template.version_ref,
        usage=llm_result.usage,
        cost_estimate=llm_result.cost_estimate,
        latency_ms=llm_result.latency_ms,
    )

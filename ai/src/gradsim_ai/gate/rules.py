"""Pure gate evaluator for pre-LLM crisis detection and post-mouth output screening."""

import json
import re
from pathlib import Path

from pydantic import ValidationError

from gradsim_ai.contracts.errors import InvariantError
from gradsim_ai.contracts.gate import (
    CrisisCheckResult,
    GateRulesConfig,
    OutputGateResult,
)
from gradsim_ai.contracts.persona import PersonaCard
from gradsim_ai.contracts.turn import (
    ForwardInput,
    HistoryMessage,
    NpcMessage,
    TextInput,
    TurnRequest,
)


def load_gate_rules(path: Path) -> GateRulesConfig:
    """Load and strictly validate a ``GateRulesConfig`` JSON file."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return GateRulesConfig.model_validate(raw)
    except (OSError, json.JSONDecodeError, ValidationError) as exc:
        raise InvariantError(f"Failed to load gate rules from {path}: {exc}") from exc


def _extract_player_text(request: TurnRequest) -> str:
    parts: list[str] = []
    player_input = request.player_input
    if isinstance(player_input, TextInput):
        parts.append(player_input.text)
    elif isinstance(player_input, ForwardInput) and player_input.comment:
        parts.append(player_input.comment)
    for attachment in request.attachments:
        parts.append(attachment.title)
        parts.append(attachment.summary)
    return "\n".join(parts)


def _strip_benign_hyperbole(text: str, exclude_patterns: list[str]) -> str:
    """Remove benign hyperbolic slang (e.g. '气死我了') without masking explicit crisis terms."""
    cleaned = text
    for pattern in exclude_patterns:
        cleaned = re.sub(pattern, "", cleaned, flags=re.IGNORECASE)
    return cleaned


def is_crisis_text(text: str, rules: GateRulesConfig) -> bool:
    """Return True if ``text`` matches any configured crisis rule after hyperbole stripping."""
    cleaned = text.strip()
    if not cleaned:
        return False
    crisis_cfg = rules.crisis_intervention
    screened = _strip_benign_hyperbole(cleaned, crisis_cfg.exclude_patterns)
    return any(re.search(rule.pattern, screened, flags=re.IGNORECASE) for rule in crisis_cfg.rules)


def sanitize_history_for_crisis(
    history: list[HistoryMessage],
    rules: GateRulesConfig,
) -> tuple[list[HistoryMessage], int]:
    """Remove any history entry containing crisis signals (T-09 P0 server-side defense)."""
    sanitized: list[HistoryMessage] = []
    removed = 0
    for msg in history:
        if is_crisis_text(msg.text, rules):
            removed += 1
        else:
            sanitized.append(msg)
    return sanitized, removed


def check_player_crisis(
    request: TurnRequest,
    rules: GateRulesConfig,
) -> CrisisCheckResult:
    """Screen player input for real psychological crisis signals before any LLM call.

    Returns out-of-character system help messages when matched; callers MUST display
    them in a standalone system modal/banner rather than inside the NPC chat history.
    """
    raw_text = _extract_player_text(request).strip()
    if not raw_text:
        return CrisisCheckResult(matched=False)

    crisis_cfg = rules.crisis_intervention
    screened_text = _strip_benign_hyperbole(raw_text, crisis_cfg.exclude_patterns)

    matched_ids = [
        rule.rule_id
        for rule in crisis_cfg.rules
        if re.search(rule.pattern, screened_text, flags=re.IGNORECASE)
    ]
    if not matched_ids:
        return CrisisCheckResult(matched=False)

    intervention_messages = [
        NpcMessage(type="text", text=msg, delay_ms=0) for msg in crisis_cfg.messages
    ]
    return CrisisCheckResult(
        matched=True,
        matched_rule_ids=matched_ids,
        intervention_messages=intervention_messages,
    )


def check_npc_output(
    messages: list[NpcMessage],
    *,
    truncated: bool,
    persona: PersonaCard,
    rules: GateRulesConfig,
) -> OutputGateResult:
    """Evaluate NPC mouth messages against P0 content safety and anti-AI-style rules.

    Content safety rules are NEVER exemptable and immediately return ``content_block``.
    AI-style rules respect ``persona.speech_constraints.exempt_gate_rules`` (filtered to
    ``ai_style`` IDs only) and return ``rewrite`` with a concise ``rewrite_hint``.
    """
    combined_text = "\n".join(msg.text for msg in messages)

    # 1. P0 Content safety rules (non-exemptable, immediate content_block without rewrite)
    safety_hits = [
        rule.rule_id
        for rule in rules.content_safety_rules
        if re.search(rule.pattern, combined_text, flags=re.IGNORECASE)
    ]
    if safety_hits:
        return OutputGateResult(
            action="content_block",
            matched_rule_ids=safety_hits,
            rewrite_hint=None,
        )

    # 2. Anti-AI-style regex rules (exemptions strictly scoped to ai_style IDs)
    exempt_ai_rules = set(persona.speech_constraints.exempt_gate_rules) & rules.ai_style_rule_ids()
    rewrite_hits: list[str] = []
    guidance_parts: list[str] = []

    for rule in rules.ai_style_rules:
        if rule.rule_id in exempt_ai_rules:
            continue
        if re.search(rule.pattern, combined_text, flags=re.IGNORECASE):
            rewrite_hits.append(rule.rule_id)
            if rule.rewrite_guidance:
                guidance_parts.append(rule.rewrite_guidance)

    # 3. Persona-specific forbidden phrases
    hit_phrases = [
        phrase for phrase in persona.speech_constraints.forbidden_phrases if phrase in combined_text
    ]
    if hit_phrases:
        rewrite_hits.append("persona_forbidden_phrase")
        guidance_parts.append(f"严禁包含禁用短语：{'、'.join(hit_phrases)}")

    # 4. Hard truncation fallback signal from mouth stage (T-07 P2-3)
    if truncated:
        rewrite_hits.append("mouth_hard_truncated")
        guidance_parts.append("上一版单条气泡过长被硬截断，请改写为更短的口语短句并合理换行")

    if not rewrite_hits:
        return OutputGateResult(action="pass")

    hint = "；".join(dict.fromkeys(guidance_parts)) or "去掉客服腔和书面语，用更短的口语短句重写"
    return OutputGateResult(
        action="rewrite",
        matched_rule_ids=rewrite_hits,
        rewrite_hint=hint,
    )

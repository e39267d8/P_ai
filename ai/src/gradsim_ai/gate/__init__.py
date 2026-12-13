"""Output gating: pre-LLM crisis screening, P0 content safety, and anti-AI-style rules."""

from gradsim_ai.gate.rules import (
    check_npc_output,
    check_player_crisis,
    find_cross_turn_repeated_spans,
    is_crisis_text,
    load_gate_rules,
    sanitize_history_for_crisis,
)

__all__ = [
    "check_npc_output",
    "check_player_crisis",
    "find_cross_turn_repeated_spans",
    "is_crisis_text",
    "load_gate_rules",
    "sanitize_history_for_crisis",
]

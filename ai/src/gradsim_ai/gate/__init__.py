"""Output gating: pre-LLM crisis screening, P0 content safety, and anti-AI-style rules."""

from gradsim_ai.gate.rules import check_npc_output, check_player_crisis, load_gate_rules

__all__ = [
    "check_npc_output",
    "check_player_crisis",
    "load_gate_rules",
]

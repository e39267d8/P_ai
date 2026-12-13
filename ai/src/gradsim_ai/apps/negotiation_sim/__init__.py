"""M0 client-side generic negotiation engine and lightweight game state (ADR-008)."""

from gradsim_ai.apps.negotiation_sim.engine import (
    ChipEligibility,
    NegotiationSession,
    NegotiationStartError,
    SettlementResult,
    TurnApplyOutcome,
    compute_chip_value,
    compute_patience_band,
    compute_start_persuasion,
    load_negotiation_config,
    resolve_persuasion_band,
)
from gradsim_ai.apps.negotiation_sim.state import LabGameState

__all__ = [
    "ChipEligibility",
    "LabGameState",
    "NegotiationSession",
    "NegotiationStartError",
    "SettlementResult",
    "TurnApplyOutcome",
    "compute_chip_value",
    "compute_patience_band",
    "compute_start_persuasion",
    "load_negotiation_config",
    "resolve_persuasion_band",
]

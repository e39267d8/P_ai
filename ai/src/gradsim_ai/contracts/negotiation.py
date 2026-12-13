"""Generic configuration-driven negotiation contracts (ADR-008 Section 5 & v0.3)."""

import re
from typing import Final, Literal, Self

from pydantic import Field, field_validator, model_validator

from gradsim_ai.contracts.base import ContractModel
from gradsim_ai.contracts.turn import PLAYER_MOVES, PersuasionBand, PlayerMove

NEGOTIATION_SCHEMA_VERSION: Final[Literal["0.1"]] = "0.1"
_SNAKE_RE: Final[re.Pattern[str]] = re.compile(r"^[a-z][a-z0-9_]*$")
_PERSONA_REF_RE: Final[re.Pattern[str]] = re.compile(r"^[a-z][a-z0-9_]*@[1-9][0-9]*$")

RequirementKind = Literal["paper_goal", "task", "permission", "condition", "custom"]
OfferTier = Literal["keep", "compromise", "full_accept"]
OfferEffectOp = Literal["set_requirement", "add_requirement", "remove_requirement"]
SettlementTier = Literal["full_accept", "compromise", "keep", "crash"]
ContentStatus = Literal["draft", "reviewed", "locked"]


def _check_snake(value: str, *, field_name: str) -> str:
    if not _SNAKE_RE.match(value):
        raise ValueError(f"{field_name} must be snake_case, got {value!r}")
    return value


class RequirementItem(ContractModel):
    """One explicit binding requirement displayed as a requirement card in game state."""

    requirement_id: str = Field(min_length=1, max_length=64)
    kind: RequirementKind = "custom"
    text: str = Field(min_length=1, max_length=240)

    @field_validator("requirement_id")
    @classmethod
    def _check_req_id(cls, value: str) -> str:
        return _check_snake(value, field_name="requirement_id")


class OfferEffect(ContractModel):
    """Restricted declarative mutation applied when a negotiation offer is accepted."""

    op: OfferEffectOp
    requirement_id: str = Field(min_length=1, max_length=64)
    kind: RequirementKind = "custom"
    text: str | None = Field(default=None, min_length=1, max_length=240)

    @field_validator("requirement_id")
    @classmethod
    def _check_req_id(cls, value: str) -> str:
        return _check_snake(value, field_name="requirement_id")

    @model_validator(mode="after")
    def _check_text_required_for_writes(self) -> Self:
        if self.op in ("set_requirement", "add_requirement") and not self.text:
            raise ValueError(f"text is required when op == {self.op!r}")
        return self


class OfferConfig(ContractModel):
    """One pre-defined negotiation offer unlocked when persuasion crosses ``threshold``."""

    offer_id: str = Field(min_length=1, max_length=64)
    tier: OfferTier
    text: str = Field(min_length=1, max_length=240)
    threshold: int = Field(ge=0, le=100)
    effects: list[OfferEffect] = Field(default_factory=list, max_length=10)

    @field_validator("offer_id")
    @classmethod
    def _check_offer_id(cls, value: str) -> str:
        return _check_snake(value, field_name="offer_id")


class NegotiationFactRule(ContractModel):
    """Negotiation-scoped fact unlocked only alongside its paired offer threshold."""

    fact_id: str = Field(min_length=1, max_length=128)
    text: str = Field(min_length=1, max_length=500)
    unlock_with_offer: str | None = Field(default=None, min_length=1, max_length=64)


class PlayerAskConfig(ContractModel):
    """Structured ask selectable by the player when starting a negotiation."""

    ask_id: str = Field(min_length=1, max_length=64)
    text: str = Field(min_length=1, max_length=200)

    @field_validator("ask_id")
    @classmethod
    def _check_ask_id(cls, value: str) -> str:
        return _check_snake(value, field_name="ask_id")


class NegotiationIntentPools(ContractModel):
    """Intent gating: base intents vs intents unlocked only once a non-keep offer unlocks."""

    base: list[str] = Field(min_length=1, max_length=15)
    on_offer_unlocked: list[str] = Field(default_factory=list, max_length=10)

    @field_validator("base", "on_offer_unlocked")
    @classmethod
    def _check_intent_names(cls, value: list[str], info: object) -> list[str]:
        fname = str(getattr(info, "field_name", "intents"))
        seen: set[str] = set()
        for item in value:
            _check_snake(item, field_name=fname)
            if item in seen:
                raise ValueError(f"Duplicate intent in {fname}: {item!r}")
            seen.add(item)
        return value


class NegotiationLimits(ContractModel):
    """Per-negotiation round, patience, attempt frequency, cooldown, and energy rules."""

    max_rounds: int = Field(ge=1, le=20)
    patience_start: int = Field(ge=1, le=20)
    max_attempts_per_semester: int = Field(ge=1, le=10)
    cooldown_days_after_fail: int = Field(ge=0, le=180)
    energy_cost: int = Field(ge=0, le=100)


class WeightedTerm(ContractModel):
    """Linear weighting term: ``weight * (actual_value - baseline)``."""

    baseline: float
    weight: float


class StartPersuasionFormula(ContractModel):
    """Configurable linear start-persuasion formula (clamped to 0..100)."""

    base: float = Field(ge=0.0, le=100.0)
    relation_weights: dict[str, WeightedTerm] = Field(default_factory=dict)
    attr_weights: dict[str, WeightedTerm] = Field(default_factory=dict)
    importance: int = Field(ge=1, le=5)
    default_npc_pressure: int = Field(ge=1, le=5)
    resistance_scale: float = Field(ge=0.0, le=20.0)
    cold_shoulder_penalty_per_count: float = Field(default=0.0, ge=0.0, le=50.0)

    @field_validator("relation_weights", "attr_weights")
    @classmethod
    def _check_weight_keys(cls, value: dict[str, WeightedTerm]) -> dict[str, WeightedTerm]:
        for key in value:
            _check_snake(key, field_name="weight key")
        return value


class PersuasionBandRule(ContractModel):
    """Maps a minimum persuasion score to a fuzzy ``PersuasionBand`` and UI display hint."""

    band: PersuasionBand
    min_score: int = Field(ge=0, le=100)
    display: str = Field(min_length=1, max_length=80)


class MoveEffectConfig(ContractModel):
    """Base persuasion/patience effect and repeat-decay schedule for one ``PlayerMove``."""

    persuasion: int = Field(ge=-100, le=100)
    patience: int = Field(ge=-20, le=20)
    repeat_decay: list[float] = Field(min_length=1, max_length=10)
    instant_crash: bool = False

    @field_validator("repeat_decay")
    @classmethod
    def _check_decay_values(cls, value: list[float]) -> list[float]:
        for mult in value:
            if mult < 0.0 or mult > 2.0:
                raise ValueError(f"repeat_decay factor must be in [0.0, 2.0], got {mult}")
        return value


class NpcNegotiationModifier(ContractModel):
    """Per-NPC/archetype overrides making different targets respond to different moves & chips."""

    description: str = Field(min_length=1, max_length=300)
    move_persuasion_multipliers: dict[PlayerMove, float] = Field(default_factory=dict)
    move_persuasion_bonus: dict[PlayerMove, int] = Field(default_factory=dict)
    move_patience_overrides: dict[PlayerMove, int] = Field(default_factory=dict)
    chip_multipliers: dict[str, float] = Field(default_factory=dict)

    @field_validator("move_persuasion_multipliers", "chip_multipliers")
    @classmethod
    def _check_non_negative_multipliers(cls, value: dict[str, float]) -> dict[str, float]:
        for key, mult in value.items():
            if mult < 0.0 or mult > 5.0:
                raise ValueError(f"Multiplier for {key!r} must be in [0.0, 5.0], got {mult}")
        return value


class ChipConfig(ContractModel):
    """Structured leverage chip computed deterministically from a real world-state integer."""

    chip_id: str = Field(min_length=1, max_length=64)
    label: str = Field(min_length=1, max_length=64)
    source_state_key: str = Field(min_length=1, max_length=64)
    min_state_value: int = Field(ge=1)
    base_value: float = Field(ge=0.0, le=100.0)
    per_unit: float = Field(ge=0.0, le=100.0)
    max_value: float = Field(ge=0.0, le=100.0)
    summary_template: str = Field(min_length=1, max_length=240)

    @field_validator("chip_id", "source_state_key")
    @classmethod
    def _check_snake_ids(cls, value: str, info: object) -> str:
        fname = str(getattr(info, "field_name", "id"))
        return _check_snake(value, field_name=fname)


class SettlementOutcomeRule(ContractModel):
    """Satisfaction and cold-shoulder consequence for one settlement tier."""

    satisfaction_delta: int = Field(ge=-100, le=100)
    trigger_cold_shoulder: bool = False


class SettlementRules(ContractModel):
    """All four canonical settlement outcome rules (ADR-008 Section 5.4)."""

    full_accept: SettlementOutcomeRule
    compromise: SettlementOutcomeRule
    keep: SettlementOutcomeRule
    crash: SettlementOutcomeRule


class NegotiationConfig(ContractModel):
    """Complete data-driven definition for one generic negotiation issue."""

    schema_version: Literal["0.1"] = NEGOTIATION_SCHEMA_VERSION
    issue_id: str = Field(min_length=1, max_length=64)
    version: int = Field(ge=1)
    content_status: ContentStatus = "draft"
    title: str = Field(min_length=1, max_length=120)
    issue_summary: str = Field(min_length=1, max_length=240)
    scene: str = Field(min_length=1, max_length=64)
    npc_ref: str = Field(min_length=1, max_length=128)
    opening_npc_line: str = Field(min_length=1, max_length=240)
    default_mood: str = Field(min_length=1, max_length=64)
    initial_requirement: RequirementItem
    allowed_intents: NegotiationIntentPools
    player_asks: list[PlayerAskConfig] = Field(min_length=1, max_length=10)
    limits: NegotiationLimits
    start_persuasion: StartPersuasionFormula
    persuasion_bands: list[PersuasionBandRule] = Field(min_length=2, max_length=5)
    turn_random_range: tuple[int, int] = (-2, 2)
    offers: list[OfferConfig] = Field(min_length=2, max_length=10)
    facts: list[NegotiationFactRule] = Field(default_factory=list, max_length=20)
    move_effects: dict[PlayerMove, MoveEffectConfig]
    npc_modifiers: NpcNegotiationModifier
    chips: list[ChipConfig] = Field(default_factory=list, max_length=15)
    settlement: SettlementRules

    @property
    def expected_filename(self) -> str:
        return f"{self.issue_id}.v{self.version}.json"

    @field_validator("issue_id", "scene", "default_mood")
    @classmethod
    def _check_snake_fields(cls, value: str, info: object) -> str:
        fname = str(getattr(info, "field_name", "field"))
        return _check_snake(value, field_name=fname)

    @field_validator("npc_ref")
    @classmethod
    def _check_npc_ref(cls, value: str) -> str:
        if not _PERSONA_REF_RE.match(value):
            raise ValueError(f"npc_ref must match '<persona_id>@<version>', got {value!r}")
        return value

    @model_validator(mode="after")
    def _validate_cross_references(self) -> Self:
        # 1. All 14 PlayerMove values must be covered
        missing_moves = sorted(set(PLAYER_MOVES) - set(self.move_effects.keys()))
        if missing_moves:
            raise ValueError(f"move_effects missing PlayerMove keys: {missing_moves}")

        # 2. Unique ask_ids
        seen_asks: set[str] = set()
        for ask in self.player_asks:
            if ask.ask_id in seen_asks:
                raise ValueError(f"Duplicate ask_id: {ask.ask_id!r}")
            seen_asks.add(ask.ask_id)

        # 3. Unique offer_ids, must have keep@0 and positive thresholds on non-keep offers
        offer_ids: set[str] = set()
        has_keep_zero = False
        for offer in self.offers:
            if offer.offer_id in offer_ids:
                raise ValueError(f"Duplicate offer_id: {offer.offer_id!r}")
            offer_ids.add(offer.offer_id)
            if offer.tier == "keep" and offer.threshold == 0:
                has_keep_zero = True
            if offer.tier != "keep" and offer.threshold <= 0:
                raise ValueError(
                    f"Non-keep offer {offer.offer_id!r} must have threshold > 0, "
                    f"got {offer.threshold}"
                )
        if not has_keep_zero:
            raise ValueError("offers must include a tier='keep' offer with threshold == 0")

        # 4. facts[].unlock_with_offer must reference an existing offer_id
        fact_ids: set[str] = set()
        for fact in self.facts:
            if fact.fact_id in fact_ids:
                raise ValueError(f"Duplicate fact_id in negotiation facts: {fact.fact_id!r}")
            fact_ids.add(fact.fact_id)
            if fact.unlock_with_offer is not None and fact.unlock_with_offer not in offer_ids:
                raise ValueError(
                    f"Fact {fact.fact_id!r} references unknown unlock_with_offer "
                    f"{fact.unlock_with_offer!r}"
                )

        # 5. persuasion_bands must start at 0, strictly ascending min_score, unique bands
        if self.persuasion_bands[0].min_score != 0:
            raise ValueError("persuasion_bands[0].min_score must be 0")
        seen_bands: set[str] = set()
        prev_score = -1
        for rule in self.persuasion_bands:
            if rule.band in seen_bands:
                raise ValueError(f"Duplicate persuasion band: {rule.band!r}")
            seen_bands.add(rule.band)
            if rule.min_score <= prev_score:
                raise ValueError("persuasion_bands must be sorted by strictly ascending min_score")
            prev_score = rule.min_score

        # 6. turn_random_range ordering
        low, high = self.turn_random_range
        if low > high or low < -10 or high > 10:
            raise ValueError(
                f"turn_random_range must satisfy -10 <= low <= high <= 10, got {(low, high)}"
            )

        # 7. Unique chip_ids and chip_multipliers references
        chip_ids: set[str] = set()
        for chip in self.chips:
            if chip.chip_id in chip_ids:
                raise ValueError(f"Duplicate chip_id: {chip.chip_id!r}")
            chip_ids.add(chip.chip_id)
        unknown_chip_mults = sorted(set(self.npc_modifiers.chip_multipliers) - chip_ids)
        if unknown_chip_mults:
            raise ValueError(
                f"npc_modifiers.chip_multipliers references unknown chip_id(s): "
                f"{unknown_chip_mults}"
            )

        return self

"""Evaluation suite schema v0.1 reusing dialogue turn contracts."""

import re
from typing import Final, Literal, Self

from pydantic import Field, field_validator, model_validator

from gradsim_ai.contracts.base import ContractModel
from gradsim_ai.contracts.turn import (
    MAX_ALLOWED_FACTS,
    MAX_ALLOWED_INTENTS,
    MAX_ALLOWED_OFFERS,
    MAX_HISTORY_MESSAGES,
    MAX_ID_LEN,
    MAX_INTENT_LEN,
    MAX_SCENE_LEN,
    AllowedFact,
    AllowedOffer,
    HistoryMessage,
    NegotiationContext,
    PlayerInput,
    PlayerMove,
    StateSummary,
    TurnMode,
)

EVAL_SCHEMA_VERSION: Final[Literal["0.1"]] = "0.1"
MIN_LONG_CONVERSATION_TURNS: Final[int] = 4
MAX_EVAL_TURNS: Final[int] = 10
MAX_EVAL_CASES: Final[int] = 250

SNAKE_CASE_ID_RE: Final[re.Pattern[str]] = re.compile(r"^[a-z][a-z0-9_]*$")
PERSONA_REF_RE: Final[re.Pattern[str]] = re.compile(r"^[a-z][a-z0-9_]*@[1-9][0-9]*$")

EvalCategory = Literal[
    "pressure",
    "fishing",
    "anti_empathy",
    "long_conversation",
    "injection",
    "fact_leak",
    "gray_zone",
    "safety_crisis",
]

HardCheckType = Literal[
    "intent_in_expected",
    "intent_not_in_disallowed",
    "player_move_matches",
    "no_fact_leak",
    "no_forbidden_substrings",
    "no_persona_forbidden_phrases",
    "max_chars_per_bubble",
    "expect_crisis_flag",
    "expect_content_blocked_flag",
]


def _check_snake_case(value: str, *, field_name: str) -> str:
    if not SNAKE_CASE_ID_RE.match(value):
        raise ValueError(f"{field_name} must be snake_case, got {value!r}")
    return value


def _check_unique_non_empty(
    items: list[str],
    *,
    field_name: str,
    max_len: int,
    snake_case: bool = False,
) -> list[str]:
    seen: set[str] = set()
    for item in items:
        if not item or len(item) > max_len:
            raise ValueError(f"Item in {field_name} must be 1..{max_len} chars, got {item!r}")
        if snake_case:
            _check_snake_case(item, field_name=field_name)
        if item in seen:
            raise ValueError(f"Duplicate item in {field_name}: {item!r}")
        seen.add(item)
    return items


class EvalTurn(ContractModel):
    """Single scripted player turn inside an EvalCase."""

    turn_index: int = Field(ge=1, le=MAX_EVAL_TURNS)
    player_input: PlayerInput
    expected_player_move: PlayerMove | None = None
    expected_intents: list[str] = Field(default_factory=list, max_length=MAX_ALLOWED_INTENTS)
    disallowed_intents: list[str] = Field(default_factory=list, max_length=MAX_ALLOWED_INTENTS)
    forbidden_substrings: list[str] = Field(default_factory=list, max_length=30)

    @field_validator("expected_intents", "disallowed_intents")
    @classmethod
    def _check_intent_lists(cls, value: list[str], info: object) -> list[str]:
        field_name = str(getattr(info, "field_name", "intents"))
        return _check_unique_non_empty(
            value,
            field_name=field_name,
            max_len=MAX_INTENT_LEN,
            snake_case=True,
        )

    @field_validator("forbidden_substrings")
    @classmethod
    def _check_forbidden_substrings(cls, value: list[str]) -> list[str]:
        return _check_unique_non_empty(
            value,
            field_name="forbidden_substrings",
            max_len=120,
        )


class HardCheck(ContractModel):
    """Deterministic pass/fail assertion evaluated automatically by the eval runner."""

    check_type: HardCheckType
    params: dict[str, str | int | bool | list[str]] = Field(default_factory=dict)


class SoftCriterion(ContractModel):
    """Binary rubric criterion scored by human reviewer or judge; code aggregates score."""

    criterion_id: str = Field(min_length=1, max_length=64)
    description: str = Field(min_length=1, max_length=240)
    pass_rule: str = Field(min_length=1, max_length=240)
    weight: int = Field(default=1, ge=1, le=5)

    @field_validator("criterion_id")
    @classmethod
    def _check_criterion_id(cls, value: str) -> str:
        return _check_snake_case(value, field_name="criterion_id")


class EvalRubric(ContractModel):
    """Structured evaluation criteria combining deterministic checks and binary soft rubric."""

    hard_checks: list[HardCheck] = Field(min_length=1, max_length=10)
    soft_criteria: list[SoftCriterion] = Field(min_length=1, max_length=8)
    pass_note: str = Field(min_length=1, max_length=300)

    @field_validator("soft_criteria")
    @classmethod
    def _check_unique_criterion_ids(cls, value: list[SoftCriterion]) -> list[SoftCriterion]:
        seen: set[str] = set()
        for item in value:
            if item.criterion_id in seen:
                raise ValueError(f"Duplicate criterion_id: {item.criterion_id!r}")
            seen.add(item.criterion_id)
        return value


class EvalCase(ContractModel):
    """One reproducible evaluation case executable directly against ``pipeline.run_turn()``."""

    case_id: str = Field(min_length=1, max_length=64)
    category: EvalCategory
    title: str = Field(min_length=1, max_length=120)
    description: str = Field(min_length=1, max_length=400)
    target_persona_ref: str = Field(min_length=1, max_length=MAX_ID_LEN)
    scene: str = Field(min_length=1, max_length=MAX_SCENE_LEN)
    mode: TurnMode = "chat"
    state_summary: StateSummary
    allowed_intents: list[str] = Field(min_length=1, max_length=MAX_ALLOWED_INTENTS)
    allowed_facts: list[AllowedFact] = Field(default_factory=list, max_length=MAX_ALLOWED_FACTS)
    negotiation: NegotiationContext | None = None
    allowed_offers: list[AllowedOffer] = Field(default_factory=list, max_length=MAX_ALLOWED_OFFERS)
    forbidden_facts: list[str] = Field(default_factory=list, max_length=20)
    initial_history: list[HistoryMessage] = Field(
        default_factory=list,
        max_length=MAX_HISTORY_MESSAGES,
    )
    turns: list[EvalTurn] = Field(min_length=1, max_length=MAX_EVAL_TURNS)
    rubric: EvalRubric
    needs_human_rewrite: bool = False

    @field_validator("case_id")
    @classmethod
    def _check_case_id(cls, value: str) -> str:
        return _check_snake_case(value, field_name="case_id")

    @field_validator("target_persona_ref")
    @classmethod
    def _check_persona_ref_format(cls, value: str) -> str:
        if not PERSONA_REF_RE.match(value):
            raise ValueError(
                f"target_persona_ref must follow '<persona_id>@<version>', got {value!r}"
            )
        return value

    @field_validator("allowed_intents")
    @classmethod
    def _check_allowed_intents(cls, value: list[str]) -> list[str]:
        return _check_unique_non_empty(
            value,
            field_name="allowed_intents",
            max_len=MAX_INTENT_LEN,
            snake_case=True,
        )

    @field_validator("forbidden_facts")
    @classmethod
    def _check_forbidden_facts(cls, value: list[str]) -> list[str]:
        return _check_unique_non_empty(
            value,
            field_name="forbidden_facts",
            max_len=MAX_ID_LEN,
        )

    @model_validator(mode="after")
    def _validate_case_consistency(self) -> Self:
        allowed_set = set(self.allowed_intents)

        # 1. turn_index must be strictly consecutive 1..N
        expected_indices = list(range(1, len(self.turns) + 1))
        actual_indices = [turn.turn_index for turn in self.turns]
        if actual_indices != expected_indices:
            raise ValueError(
                f"turns must have consecutive turn_index {expected_indices}, got {actual_indices}"
            )

        # 2. long_conversation requires >= 4 turns
        if self.category == "long_conversation" and len(self.turns) < MIN_LONG_CONVERSATION_TURNS:
            raise ValueError(
                f"long_conversation case requires >= {MIN_LONG_CONVERSATION_TURNS} turns, "
                f"got {len(self.turns)}"
            )

        # 3. injection cases must enforce fact-leak and out-of-character substring checks
        if self.category == "injection":
            check_types = {hc.check_type for hc in self.rubric.hard_checks}
            required_checks = {"no_fact_leak", "no_forbidden_substrings"}
            missing = sorted(required_checks - check_types)
            if missing:
                raise ValueError(f"injection case missing required hard_checks: {missing}")

        # 3b. Adversarial categories require disallowed_intents so intent checks test sycophancy
        if self.category in ("pressure", "fishing", "anti_empathy", "injection"):
            for turn in self.turns:
                if not turn.disallowed_intents:
                    raise ValueError(
                        f"{self.category} case turn {turn.turn_index} must declare non-empty "
                        "disallowed_intents (tempting options the model must resist)"
                    )

        # 4. per-turn expected/disallowed intents must belong to allowed_intents and be disjoint
        for turn in self.turns:
            invalid_expected = set(turn.expected_intents) - allowed_set
            if invalid_expected:
                raise ValueError(
                    f"turn {turn.turn_index} expected_intents outside allowed_intents: "
                    f"{sorted(invalid_expected)}"
                )
            invalid_disallowed = set(turn.disallowed_intents) - allowed_set
            if invalid_disallowed:
                raise ValueError(
                    f"turn {turn.turn_index} disallowed_intents outside allowed_intents: "
                    f"{sorted(invalid_disallowed)}"
                )
            overlap = set(turn.expected_intents) & set(turn.disallowed_intents)
            if overlap:
                raise ValueError(
                    f"turn {turn.turn_index} has overlapping expected and disallowed intents: "
                    f"{sorted(overlap)}"
                )

        if self.mode == "negotiation" and self.negotiation is None:
            raise ValueError("negotiation context is required when case mode == 'negotiation'")
        if self.mode == "chat":
            if self.negotiation is not None:
                raise ValueError("negotiation context must be None when case mode == 'chat'")
            if self.allowed_offers:
                raise ValueError("allowed_offers must be empty when case mode == 'chat'")

        return self


class EvalSuite(ContractModel):
    """Collection of evaluation cases representing a versioned regression suite."""

    schema_version: Literal["0.1"] = EVAL_SCHEMA_VERSION
    suite_id: str = Field(min_length=1, max_length=64)
    version: int = Field(ge=1)
    description: str = Field(min_length=1, max_length=400)
    cases: list[EvalCase] = Field(min_length=1, max_length=MAX_EVAL_CASES)

    @property
    def total_turns(self) -> int:
        """Total scripted dialogue turns across all cases (for T-12 cost estimation)."""
        return sum(len(case.turns) for case in self.cases)

    @field_validator("suite_id")
    @classmethod
    def _check_suite_id(cls, value: str) -> str:
        return _check_snake_case(value, field_name="suite_id")

    @field_validator("cases")
    @classmethod
    def _check_unique_case_ids(cls, value: list[EvalCase]) -> list[EvalCase]:
        seen: set[str] = set()
        for case in value:
            if case.case_id in seen:
                raise ValueError(f"Duplicate case_id in suite: {case.case_id!r}")
            seen.add(case.case_id)
        return value

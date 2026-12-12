"""Persona card schema v0.1 with unified intent vocabulary validation."""

import re
from typing import Final, Literal, Self

from pydantic import Field, field_validator, model_validator

from gradsim_ai.contracts.base import ContractModel

PERSONA_SCHEMA_VERSION: Final[Literal["0.1"]] = "0.1"
RESERVED_FALLBACK_KEYS: Final[frozenset[str]] = frozenset({"default", "content_blocked"})

SNAKE_CASE_ID_RE: Final[re.Pattern[str]] = re.compile(r"^[a-z][a-z0-9_]*$")

MAX_BACKGROUND_LEN: Final[int] = 400
MAX_RULE_ITEM_LEN: Final[int] = 160
MAX_PHRASE_LEN: Final[int] = 80
MAX_BUBBLE_LEN: Final[int] = 200
MAX_SITUATION_LEN: Final[int] = 120
MAX_MOOD_LEN: Final[int] = 64
MAX_INTENT_LEN: Final[int] = 64
MIN_SAMPLE_DIALOGUES: Final[int] = 10
MAX_SAMPLE_DIALOGUES: Final[int] = 30
MIN_TABOOS: Final[int] = 3
MIN_CATCHPHRASES: Final[int] = 3


def _validate_snake_case(value: str, *, field_name: str) -> str:
    if not SNAKE_CASE_ID_RE.match(value):
        raise ValueError(f"{field_name} must be snake_case, got {value!r}")
    return value


def _validate_string_list(
    items: list[str],
    *,
    field_name: str,
    max_item_len: int,
    unique: bool = False,
    snake_case: bool = False,
) -> list[str]:
    seen: set[str] = set()
    for item in items:
        if not item or len(item) > max_item_len:
            raise ValueError(
                f"Each item in {field_name} must be 1..{max_item_len} chars, got {item!r}"
            )
        if snake_case:
            _validate_snake_case(item, field_name=field_name)
        if unique:
            if item in seen:
                raise ValueError(f"Duplicate item in {field_name}: {item!r}")
            seen.add(item)
    return items


class SpeechConstraints(ContractModel):
    """Per-persona bubble length, burst count, forbidden phrases, and gate exemptions."""

    max_chars_per_bubble: int = Field(ge=10, le=MAX_BUBBLE_LEN)
    max_bubbles: int = Field(ge=1, le=6)
    forbidden_phrases: list[str] = Field(default_factory=list, max_length=30)
    exempt_gate_rules: list[str] = Field(default_factory=list, max_length=20)

    @field_validator("forbidden_phrases")
    @classmethod
    def _check_forbidden_phrases(cls, value: list[str]) -> list[str]:
        return _validate_string_list(
            value,
            field_name="forbidden_phrases",
            max_item_len=MAX_PHRASE_LEN,
            unique=True,
        )

    @field_validator("exempt_gate_rules")
    @classmethod
    def _check_exempt_gate_rules(cls, value: list[str]) -> list[str]:
        return _validate_string_list(
            value,
            field_name="exempt_gate_rules",
            max_item_len=MAX_INTENT_LEN,
            unique=True,
            snake_case=True,
        )


class SampleDialogue(ContractModel):
    """Human-authored few-shot dialogue example for the mouth stage.

    Special inline markers such as ``[表情:微笑]`` and ``[已读不回]`` are allowed
    inside ``bubbles`` and will be mapped to structured message types in T-07.
    """

    situation: str = Field(min_length=1, max_length=MAX_SITUATION_LEN)
    intent: str | None = Field(default=None, min_length=1, max_length=MAX_INTENT_LEN)
    mood: str | None = Field(default=None, min_length=1, max_length=MAX_MOOD_LEN)
    bubbles: list[str] = Field(min_length=1, max_length=5)

    @field_validator("bubbles")
    @classmethod
    def _check_bubbles(cls, value: list[str]) -> list[str]:
        return _validate_string_list(
            value,
            field_name="bubbles",
            max_item_len=MAX_BUBBLE_LEN,
        )


class PersonaCard(ContractModel):
    """Canonical persona definition shared by brain, mouth, fallback, and content validator."""

    schema_version: Literal["0.1"] = PERSONA_SCHEMA_VERSION
    content_status: Literal["draft", "reviewed", "final"] = "draft"
    persona_id: str = Field(min_length=1, max_length=64)
    version: int = Field(ge=1)
    display_name: str = Field(min_length=1, max_length=64)
    role: Literal["advisor", "senior_sister", "peer", "reviewer", "other"]
    archetype: str = Field(min_length=1, max_length=64)

    # Canonical intent and mood vocabularies supported by this persona (P1-1, TD-010)
    intents: list[str] = Field(min_length=1, max_length=20)
    fallback_intent: str = Field(min_length=1, max_length=MAX_INTENT_LEN)
    moods: list[str] = Field(min_length=1, max_length=20)

    # Brain-facing fields (motivations, vulnerabilities, taboos, stance)
    background: str = Field(min_length=1, max_length=MAX_BACKGROUND_LEN)
    core_motivations: list[str] = Field(min_length=1, max_length=6)
    vulnerabilities: list[str] = Field(min_length=1, max_length=6)
    taboos: list[str] = Field(min_length=MIN_TABOOS, max_length=12)
    stance_rules: list[str] = Field(min_length=1, max_length=10)

    # Mouth-facing fields (style, catchphrases, prefill starters, human sample dialogues)
    tone_tags: list[str] = Field(min_length=2, max_length=8)
    catchphrases: list[str] = Field(min_length=MIN_CATCHPHRASES, max_length=15)
    prefill_starters: dict[str, list[str]] = Field(default_factory=dict)
    speech_constraints: SpeechConstraints
    sample_dialogues: list[SampleDialogue] = Field(
        min_length=MIN_SAMPLE_DIALOGUES,
        max_length=MAX_SAMPLE_DIALOGUES,
    )

    # Fallback lines (MUST include 'default' and 'content_blocked'; crisis path stays separate)
    fallback_lines: dict[str, list[str]]

    @property
    def persona_ref(self) -> str:
        """Canonical reference matching ``TurnRequest.npc.persona_ref``."""
        return f"{self.persona_id}@{self.version}"

    @property
    def expected_filename(self) -> str:
        """Canonical JSON filename under ``content/personas/``."""
        return f"{self.persona_id}.v{self.version}.json"

    @field_validator("persona_id", "archetype")
    @classmethod
    def _check_snake_case_ids(cls, value: str, info: object) -> str:
        field_name = str(getattr(info, "field_name", "id"))
        return _validate_snake_case(value, field_name=field_name)

    @field_validator("intents")
    @classmethod
    def _check_intents(cls, value: list[str]) -> list[str]:
        return _validate_string_list(
            value,
            field_name="intents",
            max_item_len=MAX_INTENT_LEN,
            unique=True,
            snake_case=True,
        )

    @field_validator("moods")
    @classmethod
    def _check_moods(cls, value: list[str]) -> list[str]:
        return _validate_string_list(
            value,
            field_name="moods",
            max_item_len=MAX_MOOD_LEN,
            unique=True,
            snake_case=True,
        )

    @field_validator("core_motivations", "vulnerabilities", "taboos", "stance_rules")
    @classmethod
    def _check_rule_lists(cls, value: list[str], info: object) -> list[str]:
        field_name = str(getattr(info, "field_name", "rules"))
        return _validate_string_list(
            value,
            field_name=field_name,
            max_item_len=MAX_RULE_ITEM_LEN,
            unique=True,
        )

    @field_validator("tone_tags", "catchphrases")
    @classmethod
    def _check_phrase_lists(cls, value: list[str], info: object) -> list[str]:
        field_name = str(getattr(info, "field_name", "phrases"))
        return _validate_string_list(
            value,
            field_name=field_name,
            max_item_len=MAX_PHRASE_LEN,
            unique=True,
        )

    @model_validator(mode="after")
    def _validate_intent_references_and_fallbacks(self) -> Self:
        intent_set = set(self.intents)
        mood_set = set(self.moods)

        if self.fallback_intent not in intent_set:
            raise ValueError(f"fallback_intent {self.fallback_intent!r} is not declared in intents")

        # 1. prefill_starters keys must belong to intents and have non-empty starter phrases
        for intent_key, starters in self.prefill_starters.items():
            if intent_key not in intent_set:
                raise ValueError(f"prefill_starters key {intent_key!r} is not declared in intents")
            if not starters:
                raise ValueError(f"prefill_starters[{intent_key!r}] must not be empty")
            _validate_string_list(
                starters,
                field_name=f"prefill_starters[{intent_key!r}]",
                max_item_len=MAX_PHRASE_LEN,
                unique=True,
            )

        # 2. sample_dialogues[].intent and .mood (when present) must belong to vocabularies
        for idx, sample in enumerate(self.sample_dialogues):
            if sample.intent is not None and sample.intent not in intent_set:
                raise ValueError(
                    f"sample_dialogues[{idx}].intent {sample.intent!r} is not declared in intents"
                )
            if sample.mood is not None and sample.mood not in mood_set:
                raise ValueError(
                    f"sample_dialogues[{idx}].mood {sample.mood!r} is not declared in moods"
                )

        # 3. fallback_lines must contain reserved keys, and non-reserved keys must be in intents
        missing_reserved = sorted(RESERVED_FALLBACK_KEYS - set(self.fallback_lines))
        if missing_reserved:
            raise ValueError(f"fallback_lines missing required reserved key(s): {missing_reserved}")
        for fb_key, lines in self.fallback_lines.items():
            if fb_key not in RESERVED_FALLBACK_KEYS and fb_key not in intent_set:
                raise ValueError(
                    f"fallback_lines key {fb_key!r} is neither reserved nor declared in intents"
                )
            if not lines:
                raise ValueError(f"fallback_lines[{fb_key!r}] must not be empty")
            _validate_string_list(
                lines,
                field_name=f"fallback_lines[{fb_key!r}]",
                max_item_len=MAX_BUBBLE_LEN,
                unique=True,
            )

        return self

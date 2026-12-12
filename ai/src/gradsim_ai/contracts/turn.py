"""Dialogue turn contract v0.1 models and boundary validation helpers."""

import re
from typing import Annotated, Final, Literal

from pydantic import Field, ValidationError, field_validator

from gradsim_ai.contracts.base import CONTRACT_VERSION, ContractModel
from gradsim_ai.contracts.errors import BadRequestError, ModelOutputError

MAX_ID_LEN: Final[int] = 128
MAX_SCENE_LEN: Final[int] = 64
MAX_MOOD_LEN: Final[int] = 64
MAX_INTENT_LEN: Final[int] = 64
MAX_HISTORY_MESSAGES: Final[int] = 40
MAX_HISTORY_TEXT_LEN: Final[int] = 1000
MAX_PLAYER_TEXT_LEN: Final[int] = 500
MAX_FORWARD_TEXT_LEN: Final[int] = 2000
MAX_FORWARD_COMMENT_LEN: Final[int] = 500
MAX_ALLOWED_INTENTS: Final[int] = 20
MAX_ALLOWED_FACTS: Final[int] = 50
MAX_FACT_TEXT_LEN: Final[int] = 500
MAX_SUBTEXT_TAGS: Final[int] = 20
MAX_TAG_LEN: Final[int] = 64
MAX_NPC_MESSAGES: Final[int] = 10
MAX_NPC_MESSAGE_TEXT_LEN: Final[int] = 500

SNAKE_CASE_KEY_RE: Final[re.Pattern[str]] = re.compile(r"^[a-z][a-z0-9_]*$")


def _validate_snake_case_keys(mapping: dict[str, int]) -> dict[str, int]:
    for key in mapping:
        if not SNAKE_CASE_KEY_RE.match(key):
            raise ValueError(f"Key {key!r} must be snake_case")
    return mapping


def _validate_non_empty_strings(
    items: list[str],
    *,
    field_name: str,
    max_item_len: int,
    unique: bool = False,
) -> list[str]:
    seen: set[str] = set()
    for item in items:
        if not item or len(item) > max_item_len:
            raise ValueError(
                f"Each entry in {field_name} must be 1..{max_item_len} characters, got {item!r}"
            )
        if unique:
            if item in seen:
                raise ValueError(f"Duplicate entry in {field_name}: {item!r}")
            seen.add(item)
    return items


class NpcRef(ContractModel):
    """Identifies the target NPC and persona version for a turn."""

    npc_id: str = Field(min_length=1, max_length=MAX_ID_LEN)
    persona_ref: str = Field(min_length=1, max_length=MAX_ID_LEN)


class StateSummary(ContractModel):
    """Minimal structured slice of game state supplied by the caller."""

    day: int = Field(ge=1)
    semester: int = Field(ge=1)
    mood: str = Field(min_length=1, max_length=MAX_MOOD_LEN)
    player_attrs: dict[str, int] = Field(default_factory=dict)
    relation: dict[str, int] = Field(default_factory=dict)

    @field_validator("player_attrs", "relation")
    @classmethod
    def _check_snake_case_keys(cls, value: dict[str, int]) -> dict[str, int]:
        return _validate_snake_case_keys(value)


class AllowedFact(ContractModel):
    """Single fact entry the NPC is allowed to reveal in this turn."""

    fact_id: str = Field(min_length=1, max_length=MAX_ID_LEN)
    text: str = Field(min_length=1, max_length=MAX_FACT_TEXT_LEN)


class HistoryMessage(ContractModel):
    """One prior turn message included in conversation context."""

    speaker: Literal["player", "npc"]
    text: str = Field(min_length=1, max_length=MAX_HISTORY_TEXT_LEN)


class TextInput(ContractModel):
    """Direct text utterance typed by the player."""

    kind: Literal["text"]
    text: str = Field(min_length=1, max_length=MAX_PLAYER_TEXT_LEN)


class ForwardInput(ContractModel):
    """Game item forwarded by the player (e.g. to senior sister for interpretation)."""

    kind: Literal["forward"]
    item_type: Literal["chat", "email", "paper", "experiment"]
    item_id: str = Field(min_length=1, max_length=MAX_ID_LEN)
    text: str = Field(min_length=1, max_length=MAX_FORWARD_TEXT_LEN)
    subtext_tags: list[str] = Field(default_factory=list, max_length=MAX_SUBTEXT_TAGS)
    comment: str | None = Field(default=None, min_length=1, max_length=MAX_FORWARD_COMMENT_LEN)

    @field_validator("subtext_tags")
    @classmethod
    def _check_subtext_tags(cls, value: list[str]) -> list[str]:
        return _validate_non_empty_strings(
            value,
            field_name="subtext_tags",
            max_item_len=MAX_TAG_LEN,
            unique=True,
        )


PlayerInput = Annotated[TextInput | ForwardInput, Field(discriminator="kind")]


class TurnRequest(ContractModel):
    """Dialogue turn request payload (contract v0.1)."""

    contract_version: Literal["0.1"] = CONTRACT_VERSION
    request_id: str = Field(min_length=1, max_length=MAX_ID_LEN)
    session_id: str = Field(min_length=1, max_length=MAX_ID_LEN)
    scene: str = Field(min_length=1, max_length=MAX_SCENE_LEN)
    npc: NpcRef
    state_summary: StateSummary
    allowed_intents: list[str] = Field(min_length=1, max_length=MAX_ALLOWED_INTENTS)
    allowed_facts: list[AllowedFact] = Field(default_factory=list, max_length=MAX_ALLOWED_FACTS)
    history: list[HistoryMessage] = Field(default_factory=list, max_length=MAX_HISTORY_MESSAGES)
    player_input: PlayerInput

    @field_validator("allowed_intents")
    @classmethod
    def _check_allowed_intents(cls, value: list[str]) -> list[str]:
        return _validate_non_empty_strings(
            value,
            field_name="allowed_intents",
            max_item_len=MAX_INTENT_LEN,
            unique=True,
        )

    @field_validator("allowed_facts")
    @classmethod
    def _check_unique_fact_ids(cls, value: list[AllowedFact]) -> list[AllowedFact]:
        seen: set[str] = set()
        for fact in value:
            if fact.fact_id in seen:
                raise ValueError(f"Duplicate fact_id in allowed_facts: {fact.fact_id!r}")
            seen.add(fact.fact_id)
        return value


class NpcMessage(ContractModel):
    """One chat bubble returned by the NPC."""

    type: Literal["text"] = "text"
    text: str = Field(min_length=1, max_length=MAX_NPC_MESSAGE_TEXT_LEN)
    delay_ms: int = Field(ge=0)


class TurnFlags(ContractModel):
    """Non-error safety and crisis flags returned alongside a valid turn response."""

    crisis_detected: bool = False
    content_blocked: bool = False


class TurnMeta(ContractModel):
    """Observability metadata attached to each turn response."""

    prompt_versions: dict[str, str]
    models: dict[str, str]
    latency_ms: int = Field(ge=0)


class TurnResponse(ContractModel):
    """Dialogue turn response payload (contract v0.1).

    State-mutation invariants:
        When ``status == "degraded"`` OR ``flags.crisis_detected is True``, the caller
        MUST NOT apply any game state or numeric mutation associated with ``intent``.
        When ``flags.crisis_detected is True``, the caller MUST display ``messages`` in
        a standalone system card and MUST NOT append that turn's player input or system
        messages to subsequent ``history``.
    """

    contract_version: Literal["0.1"] = CONTRACT_VERSION
    request_id: str = Field(min_length=1, max_length=MAX_ID_LEN)
    status: Literal["ok", "degraded"]
    intent: str = Field(min_length=1, max_length=MAX_INTENT_LEN)
    revealed_fact_ids: list[str] = Field(default_factory=list, max_length=MAX_ALLOWED_FACTS)
    messages: list[NpcMessage] = Field(min_length=1, max_length=MAX_NPC_MESSAGES)
    flags: TurnFlags = Field(default_factory=TurnFlags)
    meta: TurnMeta

    @field_validator("revealed_fact_ids")
    @classmethod
    def _check_revealed_fact_ids(cls, value: list[str]) -> list[str]:
        return _validate_non_empty_strings(
            value,
            field_name="revealed_fact_ids",
            max_item_len=MAX_ID_LEN,
            unique=True,
        )


def parse_turn_request(payload: object) -> TurnRequest:
    """Validate raw request payload into a TurnRequest.

    Raises:
        BadRequestError: If schema validation or boundary constraints fail.
    """
    try:
        return TurnRequest.model_validate(payload)
    except ValidationError as exc:
        raise BadRequestError(
            "TurnRequest failed schema validation",
            details={"errors": exc.errors(include_url=False)},
        ) from exc


def validate_turn_response(request: TurnRequest, response: TurnResponse) -> None:
    """Verify response consistency against the caller's request whitelists.

    Raises:
        ModelOutputError: If ``request_id`` mismatches, ``intent`` is outside
            ``allowed_intents``, or ``revealed_fact_ids`` leaks facts outside
            ``allowed_facts``.
    """
    if response.request_id != request.request_id:
        raise ModelOutputError(
            f"Response request_id {response.request_id!r} does not match "
            f"request {request.request_id!r}"
        )

    if response.intent not in request.allowed_intents:
        raise ModelOutputError(
            f"Intent {response.intent!r} is not in allowed_intents",
            details={"intent": response.intent, "allowed_intents": request.allowed_intents},
        )

    allowed_fact_ids = {fact.fact_id for fact in request.allowed_facts}
    leaked_fact_ids = [fid for fid in response.revealed_fact_ids if fid not in allowed_fact_ids]
    if leaked_fact_ids:
        raise ModelOutputError(
            f"Response revealed disallowed fact(s): {leaked_fact_ids}",
            details={"leaked_fact_ids": leaked_fact_ids},
        )

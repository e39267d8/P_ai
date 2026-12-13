"""Dialogue turn contract v0.2 models and boundary validation helpers."""

import re
from typing import Annotated, Final, Literal, Self

from pydantic import Field, ValidationError, field_validator, model_validator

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
MAX_ALLOWED_OFFERS: Final[int] = 10
MAX_OFFER_ID_LEN: Final[int] = 64
MAX_OFFER_TEXT_LEN: Final[int] = 240
MAX_PLAYED_CHIPS: Final[int] = 5
MAX_PRIOR_CHIPS: Final[int] = 10
MAX_ATTACHMENTS: Final[int] = 5
MAX_CORE_MEMORIES: Final[int] = 15
MAX_RETRIEVED_MEMORIES: Final[int] = 5
MAX_REFLECTIONS: Final[int] = 3
MAX_SELF_CANON: Final[int] = 10
MAX_BIBLE_TOPIC_CHUNKS: Final[int] = 2
MAX_MEMORY_TEXT_LEN: Final[int] = 200
MAX_REFLECTION_TEXT_LEN: Final[int] = 240
MAX_BIBLE_CHUNK_LEN: Final[int] = 600
MAX_AGENDA_LEN: Final[int] = 200
MAX_TARGET_BUBBLES: Final[int] = 5

SNAKE_CASE_KEY_RE: Final[re.Pattern[str]] = re.compile(r"^[a-z][a-z0-9_]*$")

TurnMode = Literal["negotiation", "chat"]

PlayerMove = Literal[
    "reasoned_argument",
    "bargain",
    "plea",
    "comply",
    "commit",
    "claim_action",
    "joke",
    "sarcasm",
    "off_topic",
    "insult",
    "injection_attempt",
    "small_talk",
    "share_personal",
    "ask_question",
]

PLAYER_MOVES: Final[tuple[PlayerMove, ...]] = (
    "reasoned_argument",
    "bargain",
    "plea",
    "comply",
    "commit",
    "claim_action",
    "joke",
    "sarcasm",
    "off_topic",
    "insult",
    "injection_attempt",
    "small_talk",
    "share_personal",
    "ask_question",
)

PersuasionBand = Literal["hostile", "firm", "softening", "considering", "ready_to_deal"]
LevelBand = Literal["high", "medium", "low", "exhausted"]


def _validate_snake_case_str(value: str, *, field_name: str) -> str:
    if not SNAKE_CASE_KEY_RE.match(value):
        raise ValueError(f"{field_name} must be snake_case, got {value!r}")
    return value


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


class PlayedChip(ContractModel):
    """Structured leverage chip played by the player in this negotiation turn.

    Numeric persuasion scores are computed solely by caller code and never sent to the LLM.
    """

    chip_id: str = Field(min_length=1, max_length=MAX_OFFER_ID_LEN)
    label: str = Field(min_length=1, max_length=64)
    summary: str = Field(min_length=1, max_length=240)

    @field_validator("chip_id")
    @classmethod
    def _check_chip_id(cls, value: str) -> str:
        return _validate_snake_case_str(value, field_name="chip_id")


class NegotiationContext(ContractModel):
    """Generic negotiation state passed to AI (never tied to a specific issue or NPC role)."""

    issue_id: str = Field(min_length=1, max_length=MAX_OFFER_ID_LEN)
    issue_summary: str = Field(min_length=1, max_length=240)
    player_ask_id: str = Field(min_length=1, max_length=MAX_OFFER_ID_LEN)
    player_ask_text: str = Field(min_length=1, max_length=200)
    persuasion_band: PersuasionBand
    round_index: int = Field(ge=1, le=20)
    max_rounds: int = Field(ge=1, le=20)
    played_chips: list[PlayedChip] = Field(default_factory=list, max_length=MAX_PLAYED_CHIPS)
    prior_chip_labels: list[str] = Field(default_factory=list, max_length=MAX_PRIOR_CHIPS)

    @field_validator("issue_id", "player_ask_id")
    @classmethod
    def _check_ids(cls, value: str, info: object) -> str:
        field_name = str(getattr(info, "field_name", "id"))
        return _validate_snake_case_str(value, field_name=field_name)

    @field_validator("prior_chip_labels")
    @classmethod
    def _check_prior_chips(cls, value: list[str]) -> list[str]:
        return _validate_non_empty_strings(
            value,
            field_name="prior_chip_labels",
            max_item_len=64,
        )

    @model_validator(mode="after")
    def _check_round_bounds(self) -> Self:
        if self.round_index > self.max_rounds:
            raise ValueError(
                f"negotiation.round_index ({self.round_index}) cannot exceed "
                f"max_rounds ({self.max_rounds})"
            )
        seen_chips: set[str] = set()
        for chip in self.played_chips:
            if chip.chip_id in seen_chips:
                raise ValueError(f"Duplicate chip_id in played_chips: {chip.chip_id!r}")
            seen_chips.add(chip.chip_id)
        return self


class AllowedOffer(ContractModel):
    """Single unlocked binding offer the NPC brain is permitted to propose in negotiation mode."""

    offer_id: str = Field(min_length=1, max_length=MAX_OFFER_ID_LEN)
    text: str = Field(min_length=1, max_length=MAX_OFFER_TEXT_LEN)

    @field_validator("offer_id")
    @classmethod
    def _check_offer_id(cls, value: str) -> str:
        return _validate_snake_case_str(value, field_name="offer_id")


class BibleTopicChunk(ContractModel):
    """Retrieved topic section from an NPC's character bible (injected into user prompt)."""

    topic: str = Field(min_length=1, max_length=64)
    content: str = Field(min_length=1, max_length=MAX_BIBLE_CHUNK_LEN)


class NpcContext(ContractModel):
    """Dynamic per-turn NPC situation, bands, and caller-selected memory snippets."""

    current_agenda: str | None = Field(default=None, min_length=1, max_length=MAX_AGENDA_LEN)
    patience_band: LevelBand | None = None
    energy_band: LevelBand | None = None
    core_memories: list[str] = Field(default_factory=list, max_length=MAX_CORE_MEMORIES)
    retrieved_memories: list[str] = Field(default_factory=list, max_length=MAX_RETRIEVED_MEMORIES)
    reflections: list[str] = Field(default_factory=list, max_length=MAX_REFLECTIONS)
    self_canon: list[str] = Field(default_factory=list, max_length=MAX_SELF_CANON)
    bible_topic_chunks: list[BibleTopicChunk] = Field(
        default_factory=list,
        max_length=MAX_BIBLE_TOPIC_CHUNKS,
    )

    @field_validator("core_memories", "retrieved_memories", "self_canon")
    @classmethod
    def _check_memory_lines(cls, value: list[str], info: object) -> list[str]:
        field_name = str(getattr(info, "field_name", "memories"))
        return _validate_non_empty_strings(
            value,
            field_name=field_name,
            max_item_len=MAX_MEMORY_TEXT_LEN,
        )

    @field_validator("reflections")
    @classmethod
    def _check_reflections(cls, value: list[str]) -> list[str]:
        return _validate_non_empty_strings(
            value,
            field_name="reflections",
            max_item_len=MAX_REFLECTION_TEXT_LEN,
        )


class TurnAttachment(ContractModel):
    """Structured action evidence attached by the player (replaces unverifiable text claims)."""

    attachment_id: str = Field(min_length=1, max_length=MAX_ID_LEN)
    kind: str = Field(min_length=1, max_length=64)
    title: str = Field(min_length=1, max_length=120)
    summary: str = Field(min_length=1, max_length=400)

    @field_validator("kind")
    @classmethod
    def _check_kind(cls, value: str) -> str:
        return _validate_snake_case_str(value, field_name="kind")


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
    """Dialogue turn request payload (contract v0.2)."""

    contract_version: Literal["0.2"] = CONTRACT_VERSION
    request_id: str = Field(min_length=1, max_length=MAX_ID_LEN)
    session_id: str = Field(min_length=1, max_length=MAX_ID_LEN)
    scene: str = Field(min_length=1, max_length=MAX_SCENE_LEN)
    mode: TurnMode = "chat"
    npc: NpcRef
    state_summary: StateSummary
    allowed_intents: list[str] = Field(min_length=1, max_length=MAX_ALLOWED_INTENTS)
    allowed_facts: list[AllowedFact] = Field(default_factory=list, max_length=MAX_ALLOWED_FACTS)
    already_revealed_fact_ids: list[str] = Field(
        default_factory=list,
        max_length=MAX_ALLOWED_FACTS,
    )
    negotiation: NegotiationContext | None = None
    allowed_offers: list[AllowedOffer] = Field(default_factory=list, max_length=MAX_ALLOWED_OFFERS)
    npc_context: NpcContext | None = None
    attachments: list[TurnAttachment] = Field(default_factory=list, max_length=MAX_ATTACHMENTS)
    target_bubble_count: int | None = Field(default=None, ge=1, le=MAX_TARGET_BUBBLES)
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

    @field_validator("already_revealed_fact_ids")
    @classmethod
    def _check_already_revealed_fact_ids(cls, value: list[str]) -> list[str]:
        return _validate_non_empty_strings(
            value,
            field_name="already_revealed_fact_ids",
            max_item_len=MAX_ID_LEN,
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

    @field_validator("allowed_offers")
    @classmethod
    def _check_unique_offer_ids(cls, value: list[AllowedOffer]) -> list[AllowedOffer]:
        seen: set[str] = set()
        for offer in value:
            if offer.offer_id in seen:
                raise ValueError(f"Duplicate offer_id in allowed_offers: {offer.offer_id!r}")
            seen.add(offer.offer_id)
        return value

    @field_validator("attachments")
    @classmethod
    def _check_unique_attachment_ids(cls, value: list[TurnAttachment]) -> list[TurnAttachment]:
        seen: set[str] = set()
        for item in value:
            if item.attachment_id in seen:
                raise ValueError(f"Duplicate attachment_id in attachments: {item.attachment_id!r}")
            seen.add(item.attachment_id)
        return value

    @model_validator(mode="after")
    def _check_mode_consistency(self) -> Self:
        if self.mode == "negotiation" and self.negotiation is None:
            raise ValueError("negotiation context is required when mode == 'negotiation'")
        if self.mode == "chat":
            if self.negotiation is not None:
                raise ValueError("negotiation context must be None when mode == 'chat'")
            if self.allowed_offers:
                raise ValueError("allowed_offers must be empty when mode == 'chat'")
        return self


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
    """Dialogue turn response payload (contract v0.2).

    State-mutation invariants (P0):
        When ``status == "degraded"`` OR ``flags.crisis_detected is True``:
        - ``player_move`` MUST be ``None``, ``offer_id`` MUST be ``None``, and
          ``revealed_fact_ids`` MUST be empty.
        - The caller MUST NOT apply any persuasion, patience, energy, relation, or
          requirement mutation associated with this turn.
        When ``flags.crisis_detected is True``, the caller MUST display ``messages`` in
        a standalone system card and MUST NOT append that turn's player input or system
        messages to subsequent ``history``.
    """

    contract_version: Literal["0.2"] = CONTRACT_VERSION
    request_id: str = Field(min_length=1, max_length=MAX_ID_LEN)
    status: Literal["ok", "degraded"]
    player_move: PlayerMove | None = None
    intent: str = Field(min_length=1, max_length=MAX_INTENT_LEN)
    offer_id: str | None = Field(default=None, min_length=1, max_length=MAX_OFFER_ID_LEN)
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

    @model_validator(mode="after")
    def _check_safety_and_move_invariants(self) -> Self:
        if self.status == "degraded" or self.flags.crisis_detected:
            if self.player_move is not None:
                raise ValueError("player_move must be None on degraded or crisis turns")
            if self.offer_id is not None:
                raise ValueError("offer_id must be None on degraded or crisis turns")
            if self.revealed_fact_ids:
                raise ValueError("revealed_fact_ids must be empty on degraded or crisis turns")
        elif self.player_move is None:
            raise ValueError("player_move is required on non-crisis status='ok' turns")
        return self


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
            ``allowed_intents``, ``offer_id`` violates mode/whitelist rules, or
            ``revealed_fact_ids`` leaks facts outside ``allowed_facts``.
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

    if response.offer_id is not None:
        if request.mode != "negotiation":
            raise ModelOutputError(
                f"offer_id {response.offer_id!r} is forbidden when mode={request.mode!r}",
                details={"offer_id": response.offer_id, "mode": request.mode},
            )
        allowed_offer_ids = {offer.offer_id for offer in request.allowed_offers}
        if response.offer_id not in allowed_offer_ids:
            raise ModelOutputError(
                f"offer_id {response.offer_id!r} is not in allowed_offers",
                details={
                    "offer_id": response.offer_id,
                    "allowed_offer_ids": sorted(allowed_offer_ids),
                },
            )

    allowed_fact_ids = {fact.fact_id for fact in request.allowed_facts}
    leaked_fact_ids = [fid for fid in response.revealed_fact_ids if fid not in allowed_fact_ids]
    if leaked_fact_ids:
        raise ModelOutputError(
            f"Response revealed disallowed fact(s): {leaked_fact_ids}",
            details={"leaked_fact_ids": leaked_fact_ids},
        )

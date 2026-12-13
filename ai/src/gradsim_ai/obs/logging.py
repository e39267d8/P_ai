"""Structured JSON Lines operational logging and isolated dialogue data logging.

Based strictly on Python's standard ``logging`` library (zero external dependencies).
Operational logs and dialogue training data logs use physically separated loggers and files.
"""

import hashlib
import logging
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from gradsim_ai.contracts.errors import ErrorCode, InvariantError
from gradsim_ai.contracts.turn import ForwardInput, TextInput, TurnRequest

LogStage = Literal["crisis", "brain", "mouth", "gate", "orchestrator"]
LogOutcome = Literal["ok", "retry", "degraded", "error"]
FeedbackKind = Literal["bad", "fix"]


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(UTC).isoformat()


def hash_session_id(session_id: str) -> str:
    """Hash ``session_id`` with SHA-256 (first 16 hex chars) for operational logs.

    Note (TD-016): upgrade to server-secret HMAC in M1 if session IDs become enumerable.
    """
    return hashlib.sha256(session_id.encode("utf-8")).hexdigest()[:16]


class OpsLogRecord(BaseModel):
    """Canonical operational log record enforcing all 17 baseline required fields (Section 7.1).

    Structurally omits ``player_text``, full prompts, and ``api_key`` (``extra="forbid"``)
    so sensitive content cannot accidentally enter operational logs.
    """

    model_config = ConfigDict(extra="forbid")

    ts: str = Field(default_factory=utc_now_iso)
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    component: str = Field(min_length=1)
    event: str = Field(min_length=1)
    request_id: str = Field(min_length=1)
    session_id: str = Field(min_length=1)
    scene: str = Field(min_length=1)
    npc_id: str = Field(min_length=1)
    stage: LogStage
    model: str
    prompt_version: str
    latency_ms: int = Field(ge=0)
    tokens_in: int = Field(ge=0)
    tokens_out: int = Field(ge=0)
    cost_estimate: float = Field(ge=0.0)
    outcome: LogOutcome
    error_code: ErrorCode | None = None


class DialogueDataRecord(BaseModel):
    """Isolated dialogue record for future mouth fine-tuning (Section 7.2).

    Crisis turns MUST NEVER be written to this log.
    """

    model_config = ConfigDict(extra="forbid")

    ts: str = Field(default_factory=utc_now_iso)
    data_source: str = Field(min_length=1, max_length=64)
    request_id: str = Field(min_length=1)
    session_id: str = Field(min_length=1)
    scene: str = Field(min_length=1)
    npc_id: str = Field(min_length=1)
    persona_ref: str = Field(min_length=1)
    status: Literal["ok", "degraded"]
    request_summary: str
    player_move: str | None = None
    brain_intent: str
    offer_id: str | None = None
    revealed_fact_ids: list[str] = Field(default_factory=list)
    mouth_raw_text: str
    gate_hits: list[str] = Field(default_factory=list)
    final_messages: list[str] = Field(default_factory=list)
    prompt_versions: dict[str, str] = Field(default_factory=dict)
    models: dict[str, str] = Field(default_factory=dict)

    def all_texts(self) -> list[str]:
        """Return every free-text field so the orchestrator can scan for crisis leaks."""
        return [self.request_summary, self.mouth_raw_text, *self.final_messages]


class _JsonLineFileWriter:
    """Standard-library logging-backed JSONL file writer with non-fatal write degradation."""

    def __init__(self, logger_name: str, log_path: Path) -> None:
        self._path = log_path
        self._logger = logging.getLogger(logger_name)
        self._logger.setLevel(logging.INFO)
        self._logger.propagate = False
        self._handler: logging.FileHandler | None = None

    def _ensure_handler(self) -> logging.FileHandler:
        if self._handler is None:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            handler = logging.FileHandler(self._path, mode="a", encoding="utf-8")
            handler.setFormatter(logging.Formatter("%(message)s"))
            self._logger.addHandler(handler)
            self._handler = handler
        return self._handler

    def write_line(self, json_line: str) -> None:
        """Append one JSON line.

        Explicit exception to 'never swallow errors' (T-09 P2-2): disk-full or locked-file
        failures while persisting logs MUST NOT crash an active player turn; we degrade to
        a clear stderr warning and allow the turn response to be delivered.
        """
        try:
            self._ensure_handler()
            self._logger.info(json_line)
        except OSError as exc:
            print(
                f"[WARN] Failed to write JSONL log to {self._path}: {exc}",
                file=sys.stderr,
            )

    def close(self) -> None:
        if self._handler is not None:
            self._logger.removeHandler(self._handler)
            self._handler.close()
            self._handler = None


class OpsLogger:
    """Dedicated operational JSONL logger (never logs player raw text or secrets)."""

    def __init__(self, log_path: Path) -> None:
        self._path = log_path.resolve()
        logger_name = f"gradsim_ai.obs.ops.{id(self)}"
        self._writer = _JsonLineFileWriter(logger_name, self._path)

    @property
    def path(self) -> Path:
        return self._path

    def log_stage(self, record: OpsLogRecord) -> None:
        self._writer.write_line(record.model_dump_json())

    def close(self) -> None:
        self._writer.close()


class DialogueDataLogger:
    """Dedicated dialogue training data logger (disabled by default; physically isolated)."""

    def __init__(
        self,
        log_path: Path,
        *,
        enabled: bool = False,
        data_source: str = "internal_test",
        ops_log_path: Path | None = None,
    ) -> None:
        resolved = log_path.resolve()
        if ops_log_path is not None and resolved == ops_log_path.resolve():
            raise InvariantError(
                f"DialogueDataLogger path {resolved} must be physically separate from OpsLogger"
            )
        self._path = resolved
        self._enabled = enabled
        self._data_source = data_source
        logger_name = f"gradsim_ai.obs.dialogue.{id(self)}"
        self._writer = _JsonLineFileWriter(logger_name, self._path)

    @property
    def path(self) -> Path:
        return self._path

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def data_source(self) -> str:
        return self._data_source

    def log_turn(self, record: DialogueDataRecord) -> None:
        if not self._enabled:
            return
        self._writer.write_line(record.model_dump_json())

    def close(self) -> None:
        self._writer.close()


class FeedbackRecord(BaseModel):
    """Human feedback / preference record from CLI lab (/bad and /fix, ADR-008 Section 13).

    Crisis turns and any crisis-matching text MUST NEVER be written to this log.
    """

    model_config = ConfigDict(extra="forbid")

    ts: str = Field(default_factory=utc_now_iso)
    data_source: str = Field(min_length=1, max_length=64)
    feedback_kind: FeedbackKind
    request_id: str = Field(min_length=1)
    session_id: str = Field(min_length=1)
    scene: str = Field(min_length=1)
    npc_id: str = Field(min_length=1)
    persona_ref: str = Field(min_length=1)
    turn_request: TurnRequest
    response_status: Literal["ok", "degraded"]
    player_move: str | None = None
    brain_intent: str = Field(min_length=1)
    offer_id: str | None = None
    revealed_fact_ids: list[str] = Field(default_factory=list)
    rejected_messages: list[str] = Field(min_length=1)
    chosen_messages: list[str] | None = None
    reason: str | None = None
    prompt_versions: dict[str, str] = Field(default_factory=dict)
    models: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_kind_fields(self) -> "FeedbackRecord":
        if self.feedback_kind == "fix" and not self.chosen_messages:
            raise ValueError("chosen_messages must be non-empty when feedback_kind == 'fix'")
        if self.feedback_kind == "bad" and self.chosen_messages is not None:
            raise ValueError("chosen_messages must be None when feedback_kind == 'bad'")
        return self

    def all_texts(self) -> list[str]:
        """Return every free-text field (including turn_request & annotations) for crisis checks."""
        texts: list[str] = [msg.text for msg in self.turn_request.history]
        player_in = self.turn_request.player_input
        if isinstance(player_in, TextInput):
            texts.append(player_in.text)
        elif isinstance(player_in, ForwardInput):
            texts.append(player_in.text)
            if player_in.comment:
                texts.append(player_in.comment)
        texts.extend(fact.text for fact in self.turn_request.allowed_facts)
        for att in self.turn_request.attachments:
            texts.append(att.title)
            texts.append(att.summary)
        texts.extend(self.rejected_messages)
        if self.chosen_messages:
            texts.extend(self.chosen_messages)
        if self.reason:
            texts.append(self.reason)
        return texts


class FeedbackLogger:
    """Dedicated human preference/bad-sample logger (disabled by default; physically isolated)."""

    def __init__(
        self,
        log_path: Path,
        *,
        enabled: bool = False,
        data_source: str = "internal_test",
        ops_log_path: Path | None = None,
    ) -> None:
        resolved = log_path.resolve()
        if ops_log_path is not None and resolved == ops_log_path.resolve():
            raise InvariantError(
                f"FeedbackLogger path {resolved} must be physically separate from OpsLogger"
            )
        self._path = resolved
        self._enabled = enabled
        self._data_source = data_source
        logger_name = f"gradsim_ai.obs.feedback.{id(self)}"
        self._writer = _JsonLineFileWriter(logger_name, self._path)

    @property
    def path(self) -> Path:
        return self._path

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def data_source(self) -> str:
        return self._data_source

    def log_feedback(self, record: FeedbackRecord) -> None:
        if not self._enabled:
            return
        self._writer.write_line(record.model_dump_json())

    def close(self) -> None:
        self._writer.close()

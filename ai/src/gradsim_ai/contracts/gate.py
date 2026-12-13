"""Gate rules configuration schemas and evaluation result contracts."""

import re
from typing import Final, Literal, Self

from pydantic import Field, field_validator, model_validator

from gradsim_ai.contracts.base import ContractModel
from gradsim_ai.contracts.turn import NpcMessage

GATE_SCHEMA_VERSION: Final[Literal["0.1"]] = "0.1"
_SNAKE_CASE_RE: Final[re.Pattern[str]] = re.compile(r"^[a-z][a-z0-9_]*$")

RuleCategory = Literal["ai_style", "content_safety", "crisis"]
OutputGateAction = Literal["pass", "rewrite", "content_block"]


def _validate_regex(pattern: str) -> str:
    try:
        re.compile(pattern)
    except re.error as exc:
        raise ValueError(f"Invalid regex pattern {pattern!r}: {exc}") from exc
    return pattern


class RegexRule(ContractModel):
    """Single compiled-verified regular expression rule."""

    rule_id: str = Field(min_length=1, max_length=64)
    category: RuleCategory
    pattern: str = Field(min_length=1, max_length=300)
    description: str = Field(min_length=1, max_length=200)
    rewrite_guidance: str | None = Field(default=None, min_length=1, max_length=160)

    @field_validator("rule_id")
    @classmethod
    def _check_rule_id(cls, value: str) -> str:
        if not _SNAKE_CASE_RE.match(value):
            raise ValueError(f"rule_id must be snake_case, got {value!r}")
        return value

    @field_validator("pattern")
    @classmethod
    def _check_pattern(cls, value: str) -> str:
        return _validate_regex(value)


class CrisisInterventionConfig(ContractModel):
    """Crisis detection rules and out-of-character system help messages.

    Callers MUST render ``messages`` in a standalone system modal/banner rather than
    inside the NPC chat window, and MUST NOT append them to conversation history.
    """

    rules: list[RegexRule] = Field(min_length=1, max_length=30)
    exclude_patterns: list[str] = Field(default_factory=list, max_length=30)
    messages: list[str] = Field(min_length=1, max_length=4)

    @field_validator("exclude_patterns")
    @classmethod
    def _check_exclude_patterns(cls, value: list[str]) -> list[str]:
        for pat in value:
            _validate_regex(pat)
        return value

    @field_validator("messages")
    @classmethod
    def _check_messages(cls, value: list[str]) -> list[str]:
        for msg in value:
            if not msg.strip() or len(msg) > 400:
                raise ValueError("Each crisis intervention message must be 1..400 characters")
        return value

    @model_validator(mode="after")
    def _check_rule_categories(self) -> Self:
        for rule in self.rules:
            if rule.category != "crisis":
                raise ValueError(
                    f"crisis_intervention rule {rule.rule_id!r} must have category='crisis'"
                )
        return self


class RepetitionGateConfig(ContractModel):
    """Cross-turn NPC phrase repetition gate rule (ADR-008 Section 11.3)."""

    enabled: bool = True
    rule_id: str = Field(default="cross_turn_repeat_span", min_length=1, max_length=64)
    min_span_len: int = Field(default=6, ge=3, le=30)
    lookback_npc_turns: int = Field(default=2, ge=1, le=10)

    @field_validator("rule_id")
    @classmethod
    def _check_rep_rule_id(cls, value: str) -> str:
        if not _SNAKE_CASE_RE.match(value):
            raise ValueError(f"repetition_rule.rule_id must be snake_case, got {value!r}")
        return value


class GateRulesConfig(ContractModel):
    """Top-level gate rules loaded from ``content/gate_rules.v1.json``."""

    schema_version: Literal["0.1"] = GATE_SCHEMA_VERSION
    version: int = Field(default=1, ge=1)
    content_status: Literal["draft", "reviewed", "final"] = "draft"
    crisis_intervention: CrisisInterventionConfig
    content_safety_rules: list[RegexRule] = Field(min_length=1, max_length=30)
    ai_style_rules: list[RegexRule] = Field(min_length=1, max_length=50)
    repetition_rule: RepetitionGateConfig = Field(default_factory=RepetitionGateConfig)

    @model_validator(mode="after")
    def _validate_categories_and_unique_ids(self) -> Self:
        for rule in self.content_safety_rules:
            if rule.category != "content_safety":
                raise ValueError(
                    f"content_safety_rules entry {rule.rule_id!r} must have "
                    "category='content_safety'"
                )
        for rule in self.ai_style_rules:
            if rule.category != "ai_style":
                raise ValueError(
                    f"ai_style_rules entry {rule.rule_id!r} must have category='ai_style'"
                )

        seen: set[str] = set()
        for rule in (
            *self.crisis_intervention.rules,
            *self.content_safety_rules,
            *self.ai_style_rules,
        ):
            if rule.rule_id in seen:
                raise ValueError(f"Duplicate gate rule_id: {rule.rule_id!r}")
            seen.add(rule.rule_id)
        if self.repetition_rule.rule_id in seen:
            raise ValueError(
                f"Duplicate gate rule_id with repetition_rule: {self.repetition_rule.rule_id!r}"
            )
        return self

    @property
    def version_ref(self) -> str:
        """Canonical content version logged in ops and meta (e.g. 'gate_rules@2')."""
        return f"gate_rules@{self.version}"

    def ai_style_rule_ids(self) -> set[str]:
        """Return rule IDs that personas are allowed to exempt."""
        return {*(rule.rule_id for rule in self.ai_style_rules), self.repetition_rule.rule_id}

    def non_exemptable_rule_ids(self) -> set[str]:
        """Return P0 safety and crisis rule IDs that can NEVER be exempted."""
        return {
            rule.rule_id for rule in (*self.crisis_intervention.rules, *self.content_safety_rules)
        }


class CrisisCheckResult(ContractModel):
    """Result of pre-LLM player crisis screening."""

    matched: bool
    matched_rule_ids: list[str] = Field(default_factory=list)
    intervention_messages: list[NpcMessage] = Field(default_factory=list)


class OutputGateResult(ContractModel):
    """Result of post-mouth NPC output screening."""

    action: OutputGateAction
    matched_rule_ids: list[str] = Field(default_factory=list)
    rewrite_hint: str | None = None

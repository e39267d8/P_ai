"""Standard error codes, domain exceptions, and error response contract."""

from collections.abc import Mapping
from enum import StrEnum
from types import MappingProxyType
from typing import Final, Literal, Self

from pydantic import Field, model_validator

from gradsim_ai.contracts.base import CONTRACT_VERSION, ContractModel

MAX_ERROR_REQUEST_ID_LEN: Final[int] = 128
MAX_ERROR_MESSAGE_LEN: Final[int] = 500


class ErrorCode(StrEnum):
    """Frozen error codes for the turn contract v0.1."""

    BAD_REQUEST = "BAD_REQUEST"
    AI_TIMEOUT = "AI_TIMEOUT"
    AI_UPSTREAM_ERROR = "AI_UPSTREAM_ERROR"
    AI_OUTPUT_INVALID = "AI_OUTPUT_INVALID"
    QUOTA_EXCEEDED = "QUOTA_EXCEEDED"
    INTERNAL = "INTERNAL"


UpstreamErrorCode = Literal[ErrorCode.AI_TIMEOUT, ErrorCode.AI_UPSTREAM_ERROR]

ERROR_RETRYABLE: Final[Mapping[ErrorCode, bool]] = MappingProxyType(
    {
        ErrorCode.BAD_REQUEST: False,
        ErrorCode.AI_TIMEOUT: True,
        ErrorCode.AI_UPSTREAM_ERROR: True,
        ErrorCode.AI_OUTPUT_INVALID: False,
        ErrorCode.QUOTA_EXCEEDED: False,
        ErrorCode.INTERNAL: False,
    }
)


def is_retryable_error(code: ErrorCode) -> bool:
    """Return whether callers should retry an error with the given code."""
    return ERROR_RETRYABLE[code]


class GradSimError(Exception):
    """Base domain exception with retryability derived strictly from ``code``."""

    def __init__(
        self,
        code: ErrorCode,
        message: str,
        *,
        details: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(message)
        self.code: Final[ErrorCode] = code
        self.message: Final[str] = message
        self.details: Final[dict[str, object] | None] = (
            dict(details) if details is not None else None
        )

    @property
    def retryable(self) -> bool:
        """Derive retryability from the canonical error table."""
        return ERROR_RETRYABLE[self.code]


class BadRequestError(GradSimError):
    """Raised when caller input fails contract schema or boundary validation."""

    def __init__(
        self,
        message: str,
        *,
        details: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(ErrorCode.BAD_REQUEST, message, details=details)


class UpstreamError(GradSimError):
    """Raised when an upstream LLM provider times out, rate-limits, or returns 5xx."""

    def __init__(
        self,
        code: UpstreamErrorCode,
        message: str,
        *,
        details: Mapping[str, object] | None = None,
    ) -> None:
        if code not in (ErrorCode.AI_TIMEOUT, ErrorCode.AI_UPSTREAM_ERROR):
            raise ValueError(
                f"UpstreamError only accepts AI_TIMEOUT or AI_UPSTREAM_ERROR, got {code!r}"
            )
        super().__init__(code, message, details=details)


class ModelOutputError(GradSimError):
    """Raised when model output violates schema, intent list, or fact whitelist."""

    def __init__(
        self,
        message: str,
        *,
        details: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(ErrorCode.AI_OUTPUT_INVALID, message, details=details)


class QuotaExceededError(GradSimError):
    """Raised when a player has exhausted their usage quota (enforced from M1)."""

    def __init__(
        self,
        message: str,
        *,
        details: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(ErrorCode.QUOTA_EXCEEDED, message, details=details)


class InvariantError(GradSimError):
    """Raised when an impossible internal state is reached."""

    def __init__(
        self,
        message: str,
        *,
        details: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(ErrorCode.INTERNAL, message, details=details)


class ProviderConfigError(InvariantError):
    """Raised on upstream 401/403/insufficient balance (ops/config fault, not caller's)."""


class ProviderContentBlocked(Exception):
    """Signal raised when upstream provider blocks a turn due to content moderation.

    Per contract v0.1, content moderation is not an error code; ``pipeline`` catches this
    signal, degrades gracefully, and sets ``flags.content_blocked = True``.
    """

    def __init__(
        self,
        message: str,
        *,
        provider_code: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message: Final[str] = message
        self.provider_code: Final[str | None] = provider_code


class ErrorResponse(ContractModel):
    """Structured error payload returned at the pipeline or service boundary."""

    contract_version: Literal["0.2"] = CONTRACT_VERSION
    request_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=MAX_ERROR_REQUEST_ID_LEN,
    )
    status: Literal["error"] = "error"
    error_code: ErrorCode
    message: str = Field(min_length=1, max_length=MAX_ERROR_MESSAGE_LEN)
    retryable: bool

    @model_validator(mode="after")
    def _validate_retryable_matches_table(self) -> Self:
        expected = ERROR_RETRYABLE[self.error_code]
        if self.retryable is not expected:
            raise ValueError(
                f"retryable for {self.error_code.value} must be {expected}, got {self.retryable}"
            )
        return self

    @classmethod
    def from_error(
        cls,
        error: GradSimError,
        *,
        request_id: str | None = None,
    ) -> "ErrorResponse":
        """Construct a validated ErrorResponse from a GradSimError instance."""
        truncated_msg = error.message[:MAX_ERROR_MESSAGE_LEN] or error.code.value
        return cls(
            request_id=request_id,
            error_code=error.code,
            message=truncated_msg,
            retryable=error.retryable,
        )

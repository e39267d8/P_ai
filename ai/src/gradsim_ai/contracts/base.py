"""Shared base model and version constants for contracts."""

from typing import Final, Literal

from pydantic import BaseModel, ConfigDict

CONTRACT_VERSION: Final[Literal["0.1"]] = "0.1"


class ContractModel(BaseModel):
    """Base model for all cross-boundary contracts.

    Uses ``extra="forbid"`` so misspelled or unexpected fields fail fast.
    Do NOT reuse this base class for raw LLM JSON outputs (see T-02 review notes).
    """

    model_config = ConfigDict(extra="forbid")

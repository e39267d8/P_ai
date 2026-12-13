"""Lightweight M0 game state: explicit requirements, cold shoulder, and chip source metrics."""

from pydantic import BaseModel, ConfigDict, Field

from gradsim_ai.contracts.negotiation import OfferEffect, RequirementItem


class LabGameState(BaseModel):
    """M0 client-side state mirror of M1 sim-core (never held inside stateless pipeline)."""

    model_config = ConfigDict(extra="forbid")

    day: int = Field(default=12, ge=1)
    semester: int = Field(default=1, ge=1)
    energy: int = Field(default=100, ge=0, le=100)
    player_attrs: dict[str, int] = Field(default_factory=lambda: {"social": 5, "academic": 5})
    relation: dict[str, int] = Field(default_factory=lambda: {"satisfaction": 50, "trust": 50})
    world_state: dict[str, int] = Field(
        default_factory=lambda: {
            "paper_progress": 0,
            "completed_tasks_count": 0,
            "heavy_course_load": 1,
            "intern_offer_tier": 0,
            "npc_pressure": 2,
        }
    )
    requirements: dict[str, RequirementItem] = Field(default_factory=dict)
    cold_shoulder_until_day: int | None = None
    cold_shoulder_count_semester: int = Field(default=0, ge=0)
    negotiation_attempts: dict[str, int] = Field(default_factory=dict)
    negotiation_cooldown_until: dict[str, int] = Field(default_factory=dict)

    def ensure_requirement(self, item: RequirementItem) -> None:
        """Seed an initial requirement if not already tracked."""
        if item.requirement_id not in self.requirements:
            self.requirements[item.requirement_id] = item.model_copy(deep=True)

    def is_cold_shoulder_active(self) -> bool:
        """Return True if the NPC is currently ignoring normal chat for the rest of today."""
        return self.cold_shoulder_until_day is not None and self.day <= self.cold_shoulder_until_day

    def enter_cold_shoulder(self) -> None:
        """Trigger same-day cold shoulder and increment semester cumulative penalty counter."""
        self.cold_shoulder_until_day = self.day
        self.cold_shoulder_count_semester += 1

    def trigger_major_event(self, event_name: str) -> bool:
        """Interrupt active cold shoulder for major script events without restoring satisfaction.

        Returns True when an active cold shoulder was interrupted.
        """
        _ = event_name
        was_active = self.is_cold_shoulder_active()
        self.cold_shoulder_until_day = None
        return was_active

    def adjust_satisfaction(self, delta: int) -> int:
        """Apply clamped satisfaction delta in [0, 100] and return the updated value."""
        current = self.relation.get("satisfaction", 50)
        updated = max(0, min(100, current + delta))
        self.relation["satisfaction"] = updated
        return updated

    def apply_offer_effects(self, effects: list[OfferEffect]) -> list[str]:
        """Apply declarative offer effects to explicit requirements and describe mutations."""
        applied: list[str] = []
        for eff in effects:
            if eff.op in ("set_requirement", "add_requirement"):
                assert eff.text is not None
                item = RequirementItem(
                    requirement_id=eff.requirement_id,
                    kind=eff.kind,
                    text=eff.text,
                )
                existed = eff.requirement_id in self.requirements
                self.requirements[eff.requirement_id] = item
                verb = "更新要求" if existed or eff.op == "set_requirement" else "新增要求"
                applied.append(f"{verb} [{eff.requirement_id}]：{eff.text}")
            elif eff.op == "remove_requirement":
                removed = self.requirements.pop(eff.requirement_id, None)
                if removed is not None:
                    applied.append(f"移除要求 [{eff.requirement_id}]：{removed.text}")
        return applied

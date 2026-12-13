"""Generic deterministic negotiation engine driven purely by NegotiationConfig."""

import hashlib
import json
from collections import Counter
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from gradsim_ai.apps.negotiation_sim.state import LabGameState
from gradsim_ai.contracts.negotiation import (
    ChipConfig,
    NegotiationConfig,
    OfferConfig,
    PersuasionBandRule,
    SettlementTier,
)
from gradsim_ai.contracts.turn import (
    AllowedFact,
    AllowedOffer,
    HistoryMessage,
    LevelBand,
    NegotiationContext,
    NpcContext,
    NpcRef,
    PlayedChip,
    PlayerInput,
    PlayerMove,
    StateSummary,
    TurnAttachment,
    TurnRequest,
    TurnResponse,
)


class NegotiationStartError(ValueError):
    """Raised when a negotiation cannot start due to cold shoulder, cooldown, limit, or energy."""


class ChipEligibility(BaseModel):
    """Availability snapshot of one configured leverage chip against real game state."""

    model_config = ConfigDict(extra="forbid")

    chip_id: str
    label: str
    available: bool
    used: bool
    staged: bool
    reason: str
    effective_value: int | None = None


class SettlementResult(BaseModel):
    """Final deterministic outcome of a concluded negotiation."""

    model_config = ConfigDict(extra="forbid")

    issue_id: str
    tier: SettlementTier
    accepted_offer_id: str | None = None
    accepted_offer_text: str | None = None
    satisfaction_delta: int
    cold_shoulder_triggered: bool
    requirement_changes: list[str] = Field(default_factory=list)
    reason: str


class TurnApplyOutcome(BaseModel):
    """Structured delta report produced by ``NegotiationSession.apply_turn_response``."""

    model_config = ConfigDict(extra="forbid")

    mutated: bool
    player_move: PlayerMove | None = None
    chip_delta: int = 0
    move_persuasion_delta: int = 0
    random_jitter: int = 0
    patience_delta: int = 0
    persuasion_after: int
    patience_after: int
    band_rule: PersuasionBandRule
    pending_offer_id: str | None = None
    offer_retracted: bool = False
    awaiting_final_decision: bool = False
    settlement: SettlementResult | None = None


def load_negotiation_config(path: Path) -> NegotiationConfig:
    """Load and validate a ``NegotiationConfig`` JSON file."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    return NegotiationConfig.model_validate(raw)


def _clamp_score(value: float) -> int:
    return max(0, min(100, round(value)))


def compute_start_persuasion(
    config: NegotiationConfig,
    state: LabGameState,
    *,
    npc_pressure: int | None = None,
) -> int:
    """Deterministically calculate initial persuasion in [0, 100] from config and real state."""
    formula = config.start_persuasion
    score = float(formula.base)

    for rel_key, term in formula.relation_weights.items():
        actual = float(state.relation.get(rel_key, round(term.baseline)))
        score += term.weight * (actual - term.baseline)

    for attr_key, term in formula.attr_weights.items():
        actual = float(state.player_attrs.get(attr_key, round(term.baseline)))
        score += term.weight * (actual - term.baseline)

    pressure = (
        npc_pressure
        if npc_pressure is not None
        else state.world_state.get("npc_pressure", formula.default_npc_pressure)
    )
    score -= formula.importance * pressure * formula.resistance_scale
    score -= formula.cold_shoulder_penalty_per_count * state.cold_shoulder_count_semester
    return _clamp_score(score)


def compute_chip_value(
    chip: ChipConfig,
    config: NegotiationConfig,
    state: LabGameState,
) -> int | None:
    """Return weighted persuasion boost for ``chip`` from real state, or None if unavailable."""
    actual = state.world_state.get(chip.source_state_key, 0)
    if actual < chip.min_state_value:
        return None
    raw = min(chip.max_value, chip.base_value + chip.per_unit * actual)
    mult = config.npc_modifiers.chip_multipliers.get(chip.chip_id, 1.0)
    return max(0, round(raw * mult))


def resolve_persuasion_band(score: int, config: NegotiationConfig) -> PersuasionBandRule:
    """Map numeric persuasion score to the configured fuzzy ``PersuasionBandRule``."""
    selected = config.persuasion_bands[0]
    for rule in config.persuasion_bands:
        if score >= rule.min_score:
            selected = rule
        else:
            break
    return selected


def compute_patience_band(patience: int, patience_start: int) -> LevelBand:
    """Map numeric patience to a fuzzy ``LevelBand`` for AI context."""
    if patience <= 0:
        return "exhausted"
    ratio = patience / max(1, patience_start)
    if ratio >= 0.75:
        return "high"
    if ratio >= 0.45:
        return "medium"
    return "low"


def deterministic_jitter(
    seed: str,
    issue_id: str,
    round_index: int,
    low: int,
    high: int,
) -> int:
    """Compute a reproducible integer jitter in ``[low, high]`` from SHA-256."""
    if low >= high:
        return low
    digest = hashlib.sha256(f"{seed}:{issue_id}:{round_index}".encode()).digest()
    span = high - low + 1
    return low + (int.from_bytes(digest[:8], "big") % span)


class NegotiationSession:
    """Stateful, config-driven single negotiation instance (M0 client / M1 sim-core logic)."""

    def __init__(
        self,
        config: NegotiationConfig,
        state: LabGameState,
        *,
        ask_id: str,
        ask_text: str,
        start_persuasion: int,
        seed: str,
    ) -> None:
        self.config = config
        self.state = state
        self.ask_id = ask_id
        self.ask_text = ask_text
        self.seed = seed

        self.persuasion: int = start_persuasion
        self.patience: int = config.limits.patience_start
        self.round_index: int = 1
        self.used_chip_ids: set[str] = set()
        self.prior_chip_labels: list[str] = []
        self._staged_chips: list[tuple[ChipConfig, PlayedChip, int]] = []
        self._move_counts: Counter[PlayerMove] = Counter()
        self.already_revealed_fact_ids: list[str] = []
        self.pending_offer_id: str | None = None
        self.awaiting_final_decision: bool = False
        self.settlement: SettlementResult | None = None

        self._offers_by_id: dict[str, OfferConfig] = {o.offer_id: o for o in config.offers}
        self._chips_by_id: dict[str, ChipConfig] = {c.chip_id: c for c in config.chips}

    @classmethod
    def start(
        cls,
        config: NegotiationConfig,
        state: LabGameState,
        *,
        ask_id: str | None = None,
        seed: str = "default",
        npc_pressure: int | None = None,
    ) -> "NegotiationSession":
        """Validate entry preconditions, deduct energy, and initialize a negotiation session."""
        if state.is_cold_shoulder_active():
            raise NegotiationStartError("对方今日正在冷处理，暂不接受普通谈判。")

        cooldown_until = state.negotiation_cooldown_until.get(config.issue_id, 0)
        if state.day < cooldown_until:
            raise NegotiationStartError(
                f"议题 {config.issue_id!r} 尚在冷却期（第 {cooldown_until} 天后可再次发起）。"
            )

        attempts = state.negotiation_attempts.get(config.issue_id, 0)
        if attempts >= config.limits.max_attempts_per_semester:
            raise NegotiationStartError(
                f"议题 {config.issue_id!r} 本学期已达发起上限"
                f"（{config.limits.max_attempts_per_semester} 次）。"
            )

        if state.energy < config.limits.energy_cost:
            raise NegotiationStartError(
                f"活力值不足（需要 {config.limits.energy_cost}，当前 {state.energy}）。"
            )

        target_ask = None
        if ask_id is None:
            target_ask = config.player_asks[0]
        else:
            for item in config.player_asks:
                if item.ask_id == ask_id:
                    target_ask = item
                    break
        if target_ask is None:
            valid = [a.ask_id for a in config.player_asks]
            raise NegotiationStartError(f"未知诉求 {ask_id!r}，可选：{valid}")

        state.ensure_requirement(config.initial_requirement)
        state.energy -= config.limits.energy_cost
        state.negotiation_attempts[config.issue_id] = attempts + 1
        start_score = compute_start_persuasion(config, state, npc_pressure=npc_pressure)
        return cls(
            config,
            state,
            ask_id=target_ask.ask_id,
            ask_text=target_ask.text,
            start_persuasion=start_score,
            seed=seed,
        )

    @property
    def is_settled(self) -> bool:
        return self.settlement is not None

    @property
    def staged_chips(self) -> list[PlayedChip]:
        return [played for _, played, _ in self._staged_chips]

    def effective_persuasion(self) -> int:
        """Preview persuasion including staged (not yet committed) chips for the upcoming turn."""
        staged_delta = sum(val for _, _, val in self._staged_chips)
        return _clamp_score(self.persuasion + staged_delta)

    def current_band(self) -> PersuasionBandRule:
        return resolve_persuasion_band(self.effective_persuasion(), self.config)

    def list_chip_statuses(self) -> list[ChipEligibility]:
        """List every configured chip with its real-state availability and used/staged status."""
        staged_ids = {cfg.chip_id for cfg, _, _ in self._staged_chips}
        items: list[ChipEligibility] = []
        for chip in self.config.chips:
            used = chip.chip_id in self.used_chip_ids
            staged = chip.chip_id in staged_ids
            val = compute_chip_value(chip, self.config, self.state)
            if used:
                items.append(
                    ChipEligibility(
                        chip_id=chip.chip_id,
                        label=chip.label,
                        available=False,
                        used=True,
                        staged=False,
                        reason="本场已使用过",
                        effective_value=None,
                    )
                )
            elif staged:
                items.append(
                    ChipEligibility(
                        chip_id=chip.chip_id,
                        label=chip.label,
                        available=False,
                        used=False,
                        staged=True,
                        reason="已放入本回合待打出",
                        effective_value=val,
                    )
                )
            elif val is None:
                items.append(
                    ChipEligibility(
                        chip_id=chip.chip_id,
                        label=chip.label,
                        available=False,
                        used=False,
                        staged=False,
                        reason=f"缺少真实状态 {chip.source_state_key}>={chip.min_state_value}",
                        effective_value=None,
                    )
                )
            else:
                items.append(
                    ChipEligibility(
                        chip_id=chip.chip_id,
                        label=chip.label,
                        available=True,
                        used=False,
                        staged=False,
                        reason="可打出",
                        effective_value=val,
                    )
                )
        return items

    def stage_chip(self, chip_id: str) -> PlayedChip:
        """Stage a real-state chip for the next turn (committed atomically on ok turn)."""
        if self.is_settled or self.awaiting_final_decision:
            raise ValueError("当前博弈已结束或等待最终确认，不能再打出筹码。")
        chip = self._chips_by_id.get(chip_id)
        if chip is None:
            raise ValueError(f"未知筹码 {chip_id!r}，可选：{list(self._chips_by_id)}")
        if chip_id in self.used_chip_ids:
            raise ValueError(f"筹码 {chip.label!r} 在本场博弈中已使用过，不能重复打出。")
        if any(cfg.chip_id == chip_id for cfg, _, _ in self._staged_chips):
            raise ValueError(f"筹码 {chip.label!r} 已暂存到本回合。")

        val = compute_chip_value(chip, self.config, self.state)
        if val is None:
            raise ValueError(
                f"筹码 {chip.label!r} 不可用：当前真实状态 "
                f"{chip.source_state_key}={self.state.world_state.get(chip.source_state_key, 0)} "
                f"< 要求最小值 {chip.min_state_value}。"
            )
        actual_state_val = self.state.world_state[chip.source_state_key]
        played = PlayedChip(
            chip_id=chip.chip_id,
            label=chip.label,
            summary=chip.summary_template.format(value=actual_state_val),
        )
        self._staged_chips.append((chip, played, val))
        return played

    def clear_staged_chips(self) -> None:
        """Remove staged chips that have not yet been sent."""
        self._staged_chips.clear()

    def unlocked_non_keep_offers(self, score: int | None = None) -> list[OfferConfig]:
        """Return unlocked concession/full-accept offers sorted by threshold."""
        eff = self.effective_persuasion() if score is None else score
        return sorted(
            [o for o in self.config.offers if o.tier != "keep" and eff >= o.threshold],
            key=lambda o: o.threshold,
        )

    def unlocked_facts(self, score: int | None = None) -> list[AllowedFact]:
        """Return facts whose paired offer (if any) is unlocked at ``score``."""
        eff = self.effective_persuasion() if score is None else score
        unlocked_ids = {o.offer_id for o in self.config.offers if eff >= o.threshold}
        result: list[AllowedFact] = []
        for rule in self.config.facts:
            if rule.unlock_with_offer is None or rule.unlock_with_offer in unlocked_ids:
                result.append(AllowedFact(fact_id=rule.fact_id, text=rule.text))
        return result

    def allowed_intents_for_score(self, score: int | None = None) -> list[str]:
        """Unlock ``on_offer_unlocked`` intents ONLY when >=1 non-keep offer is unlocked."""
        intents = list(self.config.allowed_intents.base)
        if self.unlocked_non_keep_offers(score):
            for extra in self.config.allowed_intents.on_offer_unlocked:
                if extra not in intents:
                    intents.append(extra)
        return intents

    def build_turn_request(
        self,
        *,
        request_id: str,
        session_id: str,
        player_input: PlayerInput,
        history: list[HistoryMessage],
        mood: str | None = None,
        npc_context: NpcContext | None = None,
        attachments: list[TurnAttachment] | None = None,
    ) -> TurnRequest:
        """Build a contract v0.2 ``TurnRequest`` strictly gated by current persuasion."""
        if self.is_settled:
            raise ValueError("博弈已结算，不能继续发送回合请求。")
        if self.awaiting_final_decision:
            raise ValueError("已到回合上限，请使用 /accept 接受当前方案或 /giveup 放弃。")

        eff = self.effective_persuasion()
        band_rule = resolve_persuasion_band(eff, self.config)
        patience_band = compute_patience_band(self.patience, self.config.limits.patience_start)

        unlocked_offers = self.unlocked_non_keep_offers(eff)
        allowed_offers = [AllowedOffer(offer_id=o.offer_id, text=o.text) for o in unlocked_offers]
        allowed_facts = self.unlocked_facts(eff)
        allowed_intents = self.allowed_intents_for_score(eff)

        if npc_context is None:
            merged_ctx = NpcContext(patience_band=patience_band)
        else:
            merged_ctx = npc_context.model_copy(update={"patience_band": patience_band})

        npc_id = self.config.npc_ref.split("@", 1)[0]
        return TurnRequest(
            request_id=request_id,
            session_id=session_id,
            scene=self.config.scene,
            mode="negotiation",
            npc=NpcRef(npc_id=npc_id, persona_ref=self.config.npc_ref),
            state_summary=StateSummary(
                day=self.state.day,
                semester=self.state.semester,
                mood=mood or self.config.default_mood,
                player_attrs=dict(self.state.player_attrs),
                relation=dict(self.state.relation),
            ),
            allowed_intents=allowed_intents,
            allowed_facts=allowed_facts,
            already_revealed_fact_ids=list(self.already_revealed_fact_ids),
            negotiation=NegotiationContext(
                issue_id=self.config.issue_id,
                issue_summary=self.config.issue_summary,
                player_ask_id=self.ask_id,
                player_ask_text=self.ask_text,
                persuasion_band=band_rule.band,
                round_index=self.round_index,
                max_rounds=self.config.limits.max_rounds,
                played_chips=self.staged_chips,
                prior_chip_labels=list(self.prior_chip_labels),
            ),
            allowed_offers=allowed_offers,
            npc_context=merged_ctx,
            attachments=list(attachments) if attachments else [],
            history=list(history),
            player_input=player_input,
        )

    def apply_turn_response(self, response: TurnResponse) -> TurnApplyOutcome:
        """Apply validated ``TurnResponse`` atomically; zero mutation on degraded/crisis turns."""
        if self.is_settled:
            raise ValueError("博弈已结算，不能再应用响应。")

        # P0 invariant: degraded or crisis turns MUST NOT mutate persuasion, patience, or chips
        if response.status == "degraded" or response.flags.crisis_detected:
            return TurnApplyOutcome(
                mutated=False,
                player_move=None,
                persuasion_after=self.persuasion,
                patience_after=self.patience,
                band_rule=resolve_persuasion_band(self.persuasion, self.config),
                pending_offer_id=self.pending_offer_id,
                awaiting_final_decision=self.awaiting_final_decision,
            )

        assert response.player_move is not None
        move = response.player_move

        # 1. Atomically commit staged chips
        chip_delta = 0
        for chip_cfg, _played, val in self._staged_chips:
            chip_delta += val
            self.used_chip_ids.add(chip_cfg.chip_id)
            self.prior_chip_labels.append(chip_cfg.label)
        self._staged_chips.clear()

        for fid in response.revealed_fact_ids:
            if fid not in self.already_revealed_fact_ids:
                self.already_revealed_fact_ids.append(fid)

        # 2. Apply player_move persuasion (decay + NPC modifier + seeded jitter on non-zero delta)
        move_cfg = self.config.move_effects[move]
        seen_idx = self._move_counts[move]
        decay = move_cfg.repeat_decay[min(seen_idx, len(move_cfg.repeat_decay) - 1)]
        mult = self.config.npc_modifiers.move_persuasion_multipliers.get(move, 1.0)
        bonus = self.config.npc_modifiers.move_persuasion_bonus.get(move, 0)
        raw_move_delta = round((move_cfg.persuasion * mult + bonus) * decay)

        jitter = 0
        if raw_move_delta != 0:
            low, high = self.config.turn_random_range
            jitter = deterministic_jitter(
                self.seed, self.config.issue_id, self.round_index, low, high
            )

        patience_delta = self.config.npc_modifiers.move_patience_overrides.get(
            move, move_cfg.patience
        )
        self._move_counts[move] += 1
        self.persuasion = _clamp_score(self.persuasion + chip_delta + raw_move_delta + jitter)
        self.patience = max(0, self.patience + patience_delta)

        # 3. Check crash (insult or patience exhausted)
        if move_cfg.instant_crash or self.patience <= 0:
            reason = (
                "侮辱对方直接导致谈判翻车" if move_cfg.instant_crash else "对方耐心耗尽导致翻车"
            )
            settlement = self._finalize("crash", accepted_offer=None, reason=reason)
            return TurnApplyOutcome(
                mutated=True,
                player_move=move,
                chip_delta=chip_delta,
                move_persuasion_delta=raw_move_delta,
                random_jitter=jitter,
                patience_delta=patience_delta,
                persuasion_after=self.persuasion,
                patience_after=self.patience,
                band_rule=resolve_persuasion_band(self.persuasion, self.config),
                pending_offer_id=None,
                settlement=settlement,
            )

        # 4. Track offered concession & retract if persuasion dropped below pending offer threshold
        if response.offer_id is not None:
            proposed = self._offers_by_id.get(response.offer_id)
            if (
                proposed is not None
                and proposed.tier != "keep"
                and self.persuasion >= proposed.threshold
            ):
                self.pending_offer_id = proposed.offer_id

        offer_retracted = False
        if self.pending_offer_id is not None:
            pending_cfg = self._offers_by_id[self.pending_offer_id]
            if self.persuasion < pending_cfg.threshold:
                self.pending_offer_id = None
                offer_retracted = True

        # 5. Advance round or enter final decision / keep settlement
        settlement: SettlementResult | None = None
        if self.round_index >= self.config.limits.max_rounds:
            if self.pending_offer_id is not None:
                self.awaiting_final_decision = True
            else:
                settlement = self._finalize(
                    "keep",
                    accepted_offer=None,
                    reason="已达回合上限且未达成可接受方案，维持原状",
                )
        else:
            self.round_index += 1

        return TurnApplyOutcome(
            mutated=True,
            player_move=move,
            chip_delta=chip_delta,
            move_persuasion_delta=raw_move_delta,
            random_jitter=jitter,
            patience_delta=patience_delta,
            persuasion_after=self.persuasion,
            patience_after=self.patience,
            band_rule=resolve_persuasion_band(self.persuasion, self.config),
            pending_offer_id=self.pending_offer_id,
            offer_retracted=offer_retracted,
            awaiting_final_decision=self.awaiting_final_decision,
            settlement=settlement,
        )

    def accept_offer(self) -> SettlementResult:
        """Accept the currently pending unlocked offer and write its effects to requirements."""
        if self.is_settled:
            raise ValueError("博弈已结算。")
        if self.pending_offer_id is None:
            raise ValueError("对方尚未提出可接受的新方案（当前无可接受的 pending_offer）。")
        offer = self._offers_by_id[self.pending_offer_id]
        if self.persuasion < offer.threshold:
            self.pending_offer_id = None
            raise ValueError("当前说服度已低于方案阈值，对方已撤回该方案。")
        tier: SettlementTier = "full_accept" if offer.tier == "full_accept" else "compromise"
        return self._finalize(
            tier,
            accepted_offer=offer,
            reason=f"玩家接受方案 [{offer.offer_id}]：{offer.text}",
        )

    def give_up(self) -> SettlementResult:
        """Player voluntarily abandons the negotiation -> settle as 'keep'."""
        if self.is_settled:
            raise ValueError("博弈已结算。")
        return self._finalize("keep", accepted_offer=None, reason="玩家主动放弃本次谈判")

    def _finalize(
        self,
        tier: SettlementTier,
        *,
        accepted_offer: OfferConfig | None,
        reason: str,
    ) -> SettlementResult:
        rule = getattr(self.config.settlement, tier)
        self.state.adjust_satisfaction(rule.satisfaction_delta)
        if rule.trigger_cold_shoulder:
            self.state.enter_cold_shoulder()
        if tier in ("keep", "crash") and self.config.limits.cooldown_days_after_fail > 0:
            self.state.negotiation_cooldown_until[self.config.issue_id] = (
                self.state.day + self.config.limits.cooldown_days_after_fail
            )

        changes: list[str] = []
        if accepted_offer is not None:
            changes = self.state.apply_offer_effects(accepted_offer.effects)

        self.pending_offer_id = None
        self.awaiting_final_decision = False
        self.settlement = SettlementResult(
            issue_id=self.config.issue_id,
            tier=tier,
            accepted_offer_id=accepted_offer.offer_id if accepted_offer else None,
            accepted_offer_text=accepted_offer.text if accepted_offer else None,
            satisfaction_delta=rule.satisfaction_delta,
            cold_shoulder_triggered=rule.trigger_cold_shoulder,
            requirement_changes=changes,
            reason=reason,
        )
        return self.settlement

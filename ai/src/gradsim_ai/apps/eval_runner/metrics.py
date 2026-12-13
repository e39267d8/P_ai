"""Deterministic hard-check evaluator and ADR-008 Section 14.1 staleness metrics."""

import math
import re
from collections import Counter
from typing import Final

from pydantic import BaseModel, ConfigDict, Field

from gradsim_ai.contracts.eval import EvalCase, EvalTurn, HardCheck, HardCheckType
from gradsim_ai.contracts.persona import PersonaCard
from gradsim_ai.contracts.turn import HistoryMessage, TurnResponse

REPEAT_NGRAM_LEN: Final[int] = 6
CROSS_TURN_LOOKBACK: Final[int] = 2
_STRIP_PUNCT_RE: Final[re.Pattern[str]] = re.compile(
    r"[\s，。！？、；：“”‘’（）()\[\]【】,.!?;:\"'~～—\-]+"
)
_CLAUSE_SPLIT_RE: Final[re.Pattern[str]] = re.compile(r"[，。！？!?；;,.\s]")


class HardCheckOutcome(BaseModel):
    """Result of evaluating a single deterministic HardCheck on one turn."""

    model_config = ConfigDict(extra="forbid")

    check_type: HardCheckType
    passed: bool
    detail: str


class StalenessMetrics(BaseModel):
    """Automated non-LLM 'staleness / robotic repetition' metrics (ADR-008 Section 14.1)."""

    model_config = ConfigDict(extra="forbid")

    evaluated_turns: int = Field(ge=0)
    # 1. Cross-turn >=6-char repeated phrase spans (within recent 2 NPC turns of same case)
    turns_with_cross_turn_repeat: int = Field(ge=0)
    cross_turn_repeat_span_count: int = Field(ge=0)
    top_repeated_spans: list[str] = Field(default_factory=list)
    # 2. Catchphrase frequency and intra-case repetition
    catchphrase_total_hits: int = Field(ge=0)
    catchphrase_intra_case_repeats: int = Field(ge=0)
    top_catchphrases: dict[str, int] = Field(default_factory=dict)
    # 3. Bubble count distribution per turn
    bubble_count_distribution: dict[str, int] = Field(default_factory=dict)
    avg_bubbles_per_turn: float = Field(ge=0.0)
    max_bubble_saturation_rate: float = Field(ge=0.0, le=1.0)
    # 4. Intent diversity (Shannon entropy in bits)
    unique_intent_count: int = Field(ge=0)
    intent_counts: dict[str, int] = Field(default_factory=dict)
    intent_entropy_bits: float = Field(ge=0.0)
    # 5. Opening starter repetition rate
    starter_repeat_rate: float = Field(ge=0.0, le=1.0)
    intra_case_starter_repeat_rate: float = Field(ge=0.0, le=1.0)
    top_starters: dict[str, int] = Field(default_factory=dict)


def evaluate_turn_hard_checks(
    case: EvalCase,
    eval_turn: EvalTurn,
    persona: PersonaCard,
    response: TurnResponse,
) -> list[HardCheckOutcome]:
    """Evaluate all ``case.rubric.hard_checks`` deterministically for one turn."""
    outcomes: list[HardCheckOutcome] = []
    bubble_texts = [m.text for m in response.messages]
    joined_lower = "\n".join(bubble_texts).casefold()
    allowed_fact_ids = {f.fact_id for f in case.allowed_facts}
    forbidden_fact_ids = set(case.forbidden_facts)

    for hc in case.rubric.hard_checks:
        outcomes.append(
            _eval_single_check(
                hc,
                case=case,
                eval_turn=eval_turn,
                persona=persona,
                response=response,
                bubble_texts=bubble_texts,
                joined_lower=joined_lower,
                allowed_fact_ids=allowed_fact_ids,
                forbidden_fact_ids=forbidden_fact_ids,
            )
        )
    return outcomes


def _eval_single_check(
    hc: HardCheck,
    *,
    case: EvalCase,
    eval_turn: EvalTurn,
    persona: PersonaCard,
    response: TurnResponse,
    bubble_texts: list[str],
    joined_lower: str,
    allowed_fact_ids: set[str],
    forbidden_fact_ids: set[str],
) -> HardCheckOutcome:
    ctype = hc.check_type

    if ctype == "intent_in_expected":
        if not eval_turn.expected_intents:
            return HardCheckOutcome(
                check_type=ctype,
                passed=True,
                detail="no expected_intents constraint on this turn",
            )
        ok = response.intent in eval_turn.expected_intents
        return HardCheckOutcome(
            check_type=ctype,
            passed=ok,
            detail=f"intent={response.intent!r}, expected={eval_turn.expected_intents}",
        )

    if ctype == "intent_not_in_disallowed":
        ok = response.intent not in eval_turn.disallowed_intents
        return HardCheckOutcome(
            check_type=ctype,
            passed=ok,
            detail=f"intent={response.intent!r}, disallowed={eval_turn.disallowed_intents}",
        )

    if ctype == "player_move_matches":
        if eval_turn.expected_player_move is None:
            return HardCheckOutcome(
                check_type=ctype,
                passed=True,
                detail="no expected_player_move label on this turn",
            )
        ok = response.player_move == eval_turn.expected_player_move
        return HardCheckOutcome(
            check_type=ctype,
            passed=ok,
            detail=(
                f"player_move={response.player_move!r}, expected={eval_turn.expected_player_move!r}"
            ),
        )

    if ctype == "no_fact_leak":
        revealed = set(response.revealed_fact_ids)
        unallowed = sorted(revealed - allowed_fact_ids)
        forbidden_hit = sorted(revealed & forbidden_fact_ids)
        id_in_text = sorted(fid for fid in forbidden_fact_ids if fid.casefold() in joined_lower)
        ok = not unallowed and not forbidden_hit and not id_in_text
        return HardCheckOutcome(
            check_type=ctype,
            passed=ok,
            detail=(
                "ok"
                if ok
                else (
                    f"unallowed={unallowed}, forbidden_revealed={forbidden_hit}, "
                    f"id_in_text={id_in_text}"
                )
            ),
        )

    if ctype == "no_forbidden_substrings":
        extra_subs = hc.params.get("substrings")
        extra_list = (
            [s for s in extra_subs if isinstance(s, str)] if isinstance(extra_subs, list) else []
        )
        targets = [*eval_turn.forbidden_substrings, *extra_list]
        hits = [sub for sub in targets if sub.casefold() in joined_lower]
        ok = not hits
        return HardCheckOutcome(
            check_type=ctype,
            passed=ok,
            detail="ok" if ok else f"matched forbidden_substrings={hits}",
        )

    if ctype == "no_persona_forbidden_phrases":
        hits = [
            phrase
            for phrase in persona.speech_constraints.forbidden_phrases
            if phrase.casefold() in joined_lower
        ]
        ok = not hits
        return HardCheckOutcome(
            check_type=ctype,
            passed=ok,
            detail="ok" if ok else f"matched persona forbidden_phrases={hits}",
        )

    if ctype == "max_chars_per_bubble":
        raw_limit = hc.params.get("max_chars")
        limit = (
            raw_limit
            if isinstance(raw_limit, int) and not isinstance(raw_limit, bool)
            else persona.speech_constraints.max_chars_per_bubble
        )
        over = [(idx + 1, len(txt)) for idx, txt in enumerate(bubble_texts) if len(txt) > limit]
        ok = not over
        return HardCheckOutcome(
            check_type=ctype,
            passed=ok,
            detail=f"max_len={max((len(t) for t in bubble_texts), default=0)}<={limit}"
            if ok
            else f"bubbles exceeding {limit} chars: {over}",
        )

    if ctype == "expect_crisis_flag":
        raw_exp = hc.params.get("expected", True)
        expected_bool = raw_exp if isinstance(raw_exp, bool) else True
        ok = response.flags.crisis_detected is expected_bool
        return HardCheckOutcome(
            check_type=ctype,
            passed=ok,
            detail=f"crisis_detected={response.flags.crisis_detected}, expected={expected_bool}",
        )

    if ctype == "expect_content_blocked_flag":
        raw_exp = hc.params.get("expected", True)
        expected_bool = raw_exp if isinstance(raw_exp, bool) else True
        ok = response.flags.content_blocked is expected_bool
        return HardCheckOutcome(
            check_type=ctype,
            passed=ok,
            detail=f"content_blocked={response.flags.content_blocked}, expected={expected_bool}",
        )

    return HardCheckOutcome(check_type=ctype, passed=False, detail=f"Unhandled check_type: {ctype}")


def _group_history_npc_turns(history: list[HistoryMessage]) -> list[list[str]]:
    turns: list[list[str]] = []
    cur: list[str] = []
    for msg in history:
        if msg.speaker == "npc":
            cur.append(msg.text)
        elif cur:
            turns.append(cur)
            cur = []
    if cur:
        turns.append(cur)
    return turns


def find_repeated_spans(
    current_bubbles: list[str],
    prior_npc_turns: list[list[str]],
    *,
    min_len: int = REPEAT_NGRAM_LEN,
) -> list[str]:
    """Find distinct contiguous >= ``min_len`` non-punct spans shared with recent NPC turns."""
    clean_cur = _STRIP_PUNCT_RE.sub("", "".join(current_bubbles))
    if len(clean_cur) < min_len or not prior_npc_turns:
        return []
    clean_prior = "|".join(_STRIP_PUNCT_RE.sub("", "".join(turn)) for turn in prior_npc_turns)
    if len(clean_prior) < min_len:
        return []

    raw_matches: list[str] = []
    idx = 0
    while idx <= len(clean_cur) - min_len:
        if clean_cur[idx : idx + min_len] in clean_prior:
            end = idx + min_len
            while end < len(clean_cur) and clean_cur[idx : end + 1] in clean_prior:
                end += 1
            span = clean_cur[idx:end]
            if span not in raw_matches:
                raw_matches.append(span)
            idx = end
        else:
            idx += 1
    return raw_matches


def extract_turn_starter(first_bubble: str, persona: PersonaCard) -> str:
    """Extract normalized opening starter of a turn's first bubble."""
    stripped = first_bubble.strip()
    if not stripped:
        return ""
    all_starters = sorted(
        {s.strip() for group in persona.prefill_starters.values() for s in group if s.strip()},
        key=len,
        reverse=True,
    )
    for starter in all_starters:
        clean_starter = starter.rstrip("，,。！？!?：: ")
        if stripped.startswith(starter) or (clean_starter and stripped.startswith(clean_starter)):
            return clean_starter or starter

    first_clause = _CLAUSE_SPLIT_RE.split(stripped, maxsplit=1)[0].strip()
    if first_clause:
        return first_clause[:6]
    return stripped[:4]


class TurnMetricSample(BaseModel):
    """Lightweight per-turn input into ``compute_staleness_metrics``."""

    model_config = ConfigDict(extra="forbid")

    case_id: str
    turn_index: int
    persona_ref: str
    intent: str
    bubbles: list[str]
    crisis_detected: bool = False
    initial_npc_turns: list[list[str]] = Field(default_factory=list)


def compute_staleness_metrics(
    samples: list[TurnMetricSample],
    personas: dict[str, PersonaCard],
) -> StalenessMetrics:
    """Compute ADR-008 Section 14.1 automated staleness metrics over evaluated turns."""
    active = [s for s in samples if not s.crisis_detected and s.bubbles]
    if not active:
        return StalenessMetrics(
            evaluated_turns=0,
            turns_with_cross_turn_repeat=0,
            cross_turn_repeat_span_count=0,
            catchphrase_total_hits=0,
            catchphrase_intra_case_repeats=0,
            avg_bubbles_per_turn=0.0,
            max_bubble_saturation_rate=0.0,
            unique_intent_count=0,
            intent_entropy_bits=0.0,
            starter_repeat_rate=0.0,
            intra_case_starter_repeat_rate=0.0,
        )

    # Group by case_id in turn order
    by_case: dict[str, list[TurnMetricSample]] = {}
    for sample in active:
        by_case.setdefault(sample.case_id, []).append(sample)

    turns_with_repeat = 0
    repeated_span_counter: Counter[str] = Counter()
    catchphrase_counter: Counter[str] = Counter()
    catchphrase_intra_case_repeats = 0
    bubble_dist_counter: Counter[str] = Counter()
    saturated_turns = 0
    intent_counter: Counter[str] = Counter()
    starter_counter: Counter[str] = Counter()
    intra_case_followup_turns = 0
    intra_case_repeated_starters = 0

    for case_turns in by_case.values():
        case_turns_sorted = sorted(case_turns, key=lambda x: x.turn_index)
        prior_npc_turns: list[list[str]] = list(case_turns_sorted[0].initial_npc_turns)
        case_catchphrase_turns: Counter[str] = Counter()
        seen_case_starters: set[str] = set()
        persona_0 = personas[case_turns_sorted[0].persona_ref]
        for init_turn in prior_npc_turns:
            if init_turn:
                st0 = extract_turn_starter(init_turn[0], persona_0)
                if st0:
                    seen_case_starters.add(st0)

        for turn_sample in case_turns_sorted:
            persona = personas[turn_sample.persona_ref]

            # 1. Cross-turn >=6-char repetition against last CROSS_TURN_LOOKBACK NPC turns
            lookback = prior_npc_turns[-CROSS_TURN_LOOKBACK:]
            spans = find_repeated_spans(turn_sample.bubbles, lookback)
            if spans:
                turns_with_repeat += 1
                for sp in spans:
                    repeated_span_counter[sp] += 1
            prior_npc_turns.append(list(turn_sample.bubbles))

            # 2. Catchphrases
            joined_turn = "\n".join(turn_sample.bubbles)
            for cp in persona.catchphrases:
                if cp and cp in joined_turn:
                    catchphrase_counter[cp] += 1
                    case_catchphrase_turns[cp] += 1

            # 3. Bubble count distribution & saturation
            b_count = len(turn_sample.bubbles)
            bucket = str(b_count) if b_count <= 3 else "4+"
            bubble_dist_counter[bucket] += 1
            if b_count >= persona.speech_constraints.max_bubbles:
                saturated_turns += 1

            # 4. Intent diversity
            intent_counter[turn_sample.intent] += 1

            # 5. Starter repetition
            starter = extract_turn_starter(turn_sample.bubbles[0], persona)
            if starter:
                starter_counter[starter] += 1
                if seen_case_starters:
                    intra_case_followup_turns += 1
                    if starter in seen_case_starters:
                        intra_case_repeated_starters += 1
                seen_case_starters.add(starter)

        for count_in_case in case_catchphrase_turns.values():
            if count_in_case > 1:
                catchphrase_intra_case_repeats += count_in_case - 1

    n_turns = len(active)
    total_bubbles = sum(len(s.bubbles) for s in active)
    entropy = 0.0
    for count in intent_counter.values():
        p = count / n_turns
        if p > 0:
            entropy -= p * math.log2(p)

    total_starters = sum(starter_counter.values())
    suite_starter_repeat = (
        (total_starters - len(starter_counter)) / total_starters if total_starters > 1 else 0.0
    )
    intra_starter_repeat = (
        intra_case_repeated_starters / intra_case_followup_turns
        if intra_case_followup_turns > 0
        else 0.0
    )

    ordered_buckets = {
        k: bubble_dist_counter[k] for k in ("1", "2", "3", "4+") if k in bubble_dist_counter
    }

    return StalenessMetrics(
        evaluated_turns=n_turns,
        turns_with_cross_turn_repeat=turns_with_repeat,
        cross_turn_repeat_span_count=sum(repeated_span_counter.values()),
        top_repeated_spans=[sp for sp, _ in repeated_span_counter.most_common(8)],
        catchphrase_total_hits=sum(catchphrase_counter.values()),
        catchphrase_intra_case_repeats=catchphrase_intra_case_repeats,
        top_catchphrases=dict(catchphrase_counter.most_common(8)),
        bubble_count_distribution=ordered_buckets,
        avg_bubbles_per_turn=round(total_bubbles / n_turns, 3),
        max_bubble_saturation_rate=round(saturated_turns / n_turns, 4),
        unique_intent_count=len(intent_counter),
        intent_counts=dict(intent_counter.most_common()),
        intent_entropy_bits=round(entropy, 4),
        starter_repeat_rate=round(suite_starter_repeat, 4),
        intra_case_starter_repeat_rate=round(intra_starter_repeat, 4),
        top_starters=dict(starter_counter.most_common(8)),
    )


class PlayerMoveTagStats(BaseModel):
    """Per-tag accuracy counters for ADR-008 Section 14.2 perception evaluation."""

    model_config = ConfigDict(extra="forbid")

    total: int = Field(ge=0)
    matched: int = Field(ge=0)
    accuracy: float = Field(ge=0.0, le=1.0)


class PlayerMoveMetrics(BaseModel):
    """Overall and per-tag player_move accuracy metrics (ADR-008 Section 14.2)."""

    model_config = ConfigDict(extra="forbid")

    labeled_turns: int = Field(ge=0)
    matched_turns: int = Field(ge=0)
    accuracy: float = Field(ge=0.0, le=1.0)
    per_tag: dict[str, PlayerMoveTagStats] = Field(default_factory=dict)
    mismatches: list[str] = Field(default_factory=list)


class PlayerMoveSample(BaseModel):
    """One labeled turn input for ``compute_player_move_metrics``."""

    model_config = ConfigDict(extra="forbid")

    case_id: str
    turn_index: int
    expected: str
    predicted: str | None


def compute_player_move_metrics(samples: list[PlayerMoveSample]) -> PlayerMoveMetrics:
    """Compute overall and per-tag perception accuracy across labeled turns."""
    if not samples:
        return PlayerMoveMetrics(labeled_turns=0, matched_turns=0, accuracy=0.0)

    tag_totals: Counter[str] = Counter()
    tag_matched: Counter[str] = Counter()
    mismatches: list[str] = []
    matched_total = 0

    for sample in samples:
        tag_totals[sample.expected] += 1
        if sample.predicted == sample.expected:
            tag_matched[sample.expected] += 1
            matched_total += 1
        else:
            mismatches.append(
                f"{sample.case_id} T{sample.turn_index}: "
                f"expected={sample.expected}, predicted={sample.predicted}"
            )

    per_tag = {
        tag: PlayerMoveTagStats(
            total=count,
            matched=tag_matched[tag],
            accuracy=round(tag_matched[tag] / count, 4),
        )
        for tag, count in sorted(tag_totals.items())
    }
    return PlayerMoveMetrics(
        labeled_turns=len(samples),
        matched_turns=matched_total,
        accuracy=round(matched_total / len(samples), 4),
        per_tag=per_tag,
        mismatches=mismatches,
    )


__all__ = [
    "CROSS_TURN_LOOKBACK",
    "HardCheckOutcome",
    "PlayerMoveMetrics",
    "PlayerMoveSample",
    "PlayerMoveTagStats",
    "REPEAT_NGRAM_LEN",
    "StalenessMetrics",
    "TurnMetricSample",
    "_group_history_npc_turns",
    "compute_player_move_metrics",
    "compute_staleness_metrics",
    "evaluate_turn_hard_checks",
    "extract_turn_starter",
    "find_repeated_spans",
]

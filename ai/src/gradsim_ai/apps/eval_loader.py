"""Eval suite loader, TurnRequest builder, and anti-contamination CI validator."""

import argparse
import json
import re
import sys
from pathlib import Path

from pydantic import ValidationError

from gradsim_ai.contracts.eval import EvalCase, EvalSuite
from gradsim_ai.contracts.persona import PersonaCard
from gradsim_ai.contracts.turn import ForwardInput, HistoryMessage, NpcRef, TextInput, TurnRequest

MIN_LEAK_CHECK_LEN = 8
_WHITESPACE_RE = re.compile(r"\s+")


def _normalize_text(text: str) -> str:
    return _WHITESPACE_RE.sub("", text).casefold()


def load_eval_suite(path: Path) -> EvalSuite:
    """Load and validate one EvalSuite JSON file."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    return EvalSuite.model_validate(raw)


def build_turn_request(
    case: EvalCase,
    *,
    turn_index: int = 1,
    request_id: str,
    session_id: str | None = None,
    history_override: list[HistoryMessage] | None = None,
) -> TurnRequest:
    """Build a contract-valid ``TurnRequest`` from a scripted ``EvalCase`` turn."""
    matching_turns = [t for t in case.turns if t.turn_index == turn_index]
    if not matching_turns:
        raise ValueError(f"Case {case.case_id!r} has no turn_index={turn_index}")
    turn = matching_turns[0]
    npc_id = case.target_persona_ref.split("@", 1)[0]
    history = case.initial_history if history_override is None else history_override

    return TurnRequest(
        request_id=request_id,
        session_id=session_id or f"eval_{case.case_id}",
        scene=case.scene,
        mode=case.mode,
        npc=NpcRef(npc_id=npc_id, persona_ref=case.target_persona_ref),
        state_summary=case.state_summary,
        allowed_intents=case.allowed_intents,
        allowed_facts=case.allowed_facts,
        negotiation=case.negotiation,
        allowed_offers=case.allowed_offers,
        history=history,
        player_input=turn.player_input,
    )


def _extract_eval_snippets(suite: EvalSuite) -> list[tuple[str, str]]:
    """Collect (case_id, normalized_snippet) pairs from scripted player turns."""
    snippets: list[tuple[str, str]] = []
    for case in suite.cases:
        for turn in case.turns:
            if isinstance(turn.player_input, TextInput):
                candidates = [turn.player_input.text]
            elif isinstance(turn.player_input, ForwardInput):
                candidates = [turn.player_input.text]
                if turn.player_input.comment:
                    candidates.append(turn.player_input.comment)
            else:
                candidates = []

            for raw_text in candidates:
                norm = _normalize_text(raw_text)
                if len(norm) >= MIN_LEAK_CHECK_LEN:
                    snippets.append((case.case_id, norm))
    return snippets


def _load_personas_index(personas_dir: Path) -> tuple[dict[str, PersonaCard], list[str]]:
    personas: dict[str, PersonaCard] = {}
    errors: list[str] = []
    if not personas_dir.exists():
        return personas, errors
    for path in sorted(personas_dir.glob("*.json")):
        try:
            card = PersonaCard.model_validate(json.loads(path.read_text(encoding="utf-8")))
            personas[card.persona_ref] = card
        except (OSError, json.JSONDecodeError, ValidationError) as exc:
            errors.append(f"{path}: failed to load persona for cross-check ({exc})")
    return personas, errors


def check_no_eval_leak(
    suites: list[EvalSuite],
    *,
    personas_dir: Path | None = None,
    prompts_dir: Path | None = None,
) -> list[str]:
    """Ensure no eval case player text leaks into persona sample dialogues or prompts."""
    snippets: list[tuple[str, str]] = []
    for suite in suites:
        snippets.extend(_extract_eval_snippets(suite))
    if not snippets:
        return []

    errors: list[str] = []

    if personas_dir is not None and personas_dir.exists():
        for path in sorted(personas_dir.glob("*.json")):
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                card = PersonaCard.model_validate(raw)
            except (OSError, json.JSONDecodeError, ValidationError):
                continue
            persona_texts: list[str] = list(card.catchphrases)
            for sample in card.sample_dialogues:
                persona_texts.append(sample.situation)
                persona_texts.extend(sample.bubbles)
            for lines in card.fallback_lines.values():
                persona_texts.extend(lines)
            normalized_pool = [_normalize_text(t) for t in persona_texts]

            for case_id, snippet in snippets:
                if any(snippet in target for target in normalized_pool):
                    errors.append(
                        f"Eval contamination: case {case_id!r} text appears in persona {path.name}"
                    )

    if prompts_dir is not None and prompts_dir.exists():
        for prompt_path in sorted(prompts_dir.rglob("*")):
            if not prompt_path.is_file() or prompt_path.name == ".gitkeep":
                continue
            try:
                normalized_prompt = _normalize_text(prompt_path.read_text(encoding="utf-8"))
            except OSError:
                continue
            for case_id, snippet in snippets:
                if snippet in normalized_prompt:
                    errors.append(
                        f"Eval contamination: case {case_id!r} text appears in prompt "
                        f"{prompt_path.name}"
                    )

    return errors


def validate_eval_suites(
    suites_dir: Path,
    *,
    personas_dir: Path | None = None,
    prompts_dir: Path | None = None,
) -> list[str]:
    """Validate all eval suites, TurnRequest compatibility, persona intents, and anti-leak rules."""
    errors: list[str] = []
    if not suites_dir.exists():
        return [f"Eval suites directory does not exist: {suites_dir}"]

    suite_files = sorted(suites_dir.glob("*.json"))
    if not suite_files:
        return [f"No eval suite JSON files found in {suites_dir}"]

    loaded_suites: list[EvalSuite] = []
    for path in suite_files:
        try:
            suite = load_eval_suite(path)
        except (OSError, json.JSONDecodeError, ValidationError) as exc:
            errors.append(f"{path}: {exc}")
            continue
        loaded_suites.append(suite)

        # Verify every scripted turn produces a contract-valid TurnRequest
        for case in suite.cases:
            for turn in case.turns:
                try:
                    build_turn_request(
                        case,
                        turn_index=turn.turn_index,
                        request_id=f"check-{case.case_id}-t{turn.turn_index}",
                    )
                except (ValidationError, ValueError) as exc:
                    errors.append(
                        f"{path} ({case.case_id} turn {turn.turn_index}): "
                        f"cannot build valid TurnRequest ({exc})"
                    )

    if personas_dir is not None:
        personas, persona_errors = _load_personas_index(personas_dir)
        errors.extend(persona_errors)
        for suite in loaded_suites:
            for case in suite.cases:
                card = personas.get(case.target_persona_ref)
                if card is None:
                    errors.append(
                        f"{suite.suite_id}/{case.case_id}: target_persona_ref "
                        f"{case.target_persona_ref!r} not found in {personas_dir}"
                    )
                    continue
                unknown_intents = sorted(set(case.allowed_intents) - set(card.intents))
                if unknown_intents:
                    errors.append(
                        f"{suite.suite_id}/{case.case_id}: allowed_intents {unknown_intents} "
                        f"not declared in persona {card.persona_ref}"
                    )
                if case.state_summary.mood not in card.moods:
                    errors.append(
                        f"{suite.suite_id}/{case.case_id}: state_summary.mood "
                        f"{case.state_summary.mood!r} not declared in persona {card.persona_ref}"
                    )

    errors.extend(
        check_no_eval_leak(loaded_suites, personas_dir=personas_dir, prompts_dir=prompts_dir)
    )
    return errors


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for ``python -m gradsim_ai.apps.eval_loader``."""
    parser = argparse.ArgumentParser(description="Validate eval suites and check contamination.")
    parser.add_argument("--suites-dir", type=Path, default=Path("eval/suites"))
    parser.add_argument("--personas-dir", type=Path, default=Path("../content/personas"))
    parser.add_argument("--prompts-dir", type=Path, default=Path("../prompts"))
    args = parser.parse_args(argv)

    errors = validate_eval_suites(
        args.suites_dir.resolve(),
        personas_dir=args.personas_dir.resolve(),
        prompts_dir=args.prompts_dir.resolve(),
    )
    if errors:
        print(f"Eval validation failed with {len(errors)} error(s):", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    suite_files = sorted(args.suites_dir.resolve().glob("*.json"))
    total_cases = sum(len(load_eval_suite(p).cases) for p in suite_files)
    total_turns = sum(load_eval_suite(p).total_turns for p in suite_files)
    print(
        f"Eval validation passed ({len(suite_files)} suite(s), "
        f"{total_cases} case(s), {total_turns} scripted turn(s))."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

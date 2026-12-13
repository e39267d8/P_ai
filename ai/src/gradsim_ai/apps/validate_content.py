"""CLI content validator invoked by local check scripts and CI."""

import argparse
import json
import sys
from pathlib import Path

from pydantic import ValidationError

from gradsim_ai.contracts.gate import GateRulesConfig
from gradsim_ai.contracts.negotiation import NegotiationConfig
from gradsim_ai.contracts.persona import PersonaCard


def validate_content_dir(content_dir: Path) -> list[str]:
    """Validate all JSON files under ``content_dir`` and enforce PersonaCard schemas.

    Returns:
        A list of human-readable error strings (empty when everything is valid).
    """
    errors: list[str] = []
    if not content_dir.exists():
        return [f"Content directory does not exist: {content_dir}"]

    # 1. Ensure every JSON file under content/ is syntactically valid UTF-8 JSON.
    for json_path in sorted(content_dir.rglob("*.json")):
        try:
            json.loads(json_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"{json_path}: invalid JSON ({exc})")

    # 2. Validate gate rules config if present.
    gate_rules_path = content_dir / "gate_rules.v1.json"
    gate_rules: GateRulesConfig | None = None
    if gate_rules_path.exists():
        try:
            gate_raw = json.loads(gate_rules_path.read_text(encoding="utf-8"))
            gate_rules = GateRulesConfig.model_validate(gate_raw)
        except (OSError, json.JSONDecodeError):
            pass
        except ValidationError as exc:
            for item in exc.errors(include_url=False):
                loc = ".".join(str(part) for part in item["loc"]) or "<root>"
                errors.append(f"{gate_rules_path}: [{loc}] {item['msg']}")

    # 3. Enforce PersonaCard schema, filename convention, unique persona_ref, and safe exemptions.
    personas_dir = content_dir / "personas"
    seen_refs: dict[str, Path] = {}
    loaded_personas: dict[str, PersonaCard] = {}
    if personas_dir.exists():
        for persona_path in sorted(personas_dir.glob("*.json")):
            try:
                raw = json.loads(persona_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                # Syntax error already recorded above.
                continue

            try:
                card = PersonaCard.model_validate(raw)
            except ValidationError as exc:
                for item in exc.errors(include_url=False):
                    loc = ".".join(str(part) for part in item["loc"]) or "<root>"
                    errors.append(f"{persona_path}: [{loc}] {item['msg']}")
                continue

            if persona_path.name != card.expected_filename:
                errors.append(
                    f"{persona_path}: filename must be {card.expected_filename!r} "
                    f"to match persona_id={card.persona_id!r} and version={card.version}"
                )

            if card.persona_ref in seen_refs:
                errors.append(
                    f"{persona_path}: duplicate persona_ref {card.persona_ref!r} "
                    f"(already defined in {seen_refs[card.persona_ref]})"
                )
            else:
                seen_refs[card.persona_ref] = persona_path
                loaded_personas[card.persona_ref] = card

            if gate_rules is not None and card.speech_constraints.exempt_gate_rules:
                non_exemptable = gate_rules.non_exemptable_rule_ids()
                valid_ai_rules = gate_rules.ai_style_rule_ids()
                for rule_id in card.speech_constraints.exempt_gate_rules:
                    if rule_id in non_exemptable:
                        errors.append(
                            f"{persona_path}: exempt_gate_rules cannot exempt P0 safety/crisis "
                            f"rule {rule_id!r}"
                        )
                    elif rule_id not in valid_ai_rules:
                        errors.append(
                            f"{persona_path}: exempt_gate_rules references unknown ai_style "
                            f"rule {rule_id!r}"
                        )

    # 4. Validate content/negotiations/*.json against NegotiationConfig & target persona
    neg_dir = content_dir / "negotiations"
    seen_issues: dict[tuple[str, int], Path] = {}
    if neg_dir.exists():
        for neg_path in sorted(neg_dir.glob("*.json")):
            try:
                raw = json.loads(neg_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue

            try:
                cfg = NegotiationConfig.model_validate(raw)
            except ValidationError as exc:
                for item in exc.errors(include_url=False):
                    loc = ".".join(str(part) for part in item["loc"]) or "<root>"
                    errors.append(f"{neg_path}: [{loc}] {item['msg']}")
                continue

            if neg_path.name != cfg.expected_filename:
                errors.append(
                    f"{neg_path}: filename must be {cfg.expected_filename!r} "
                    f"to match issue_id={cfg.issue_id!r} and version={cfg.version}"
                )

            issue_key = (cfg.issue_id, cfg.version)
            if issue_key in seen_issues:
                errors.append(
                    f"{neg_path}: duplicate negotiation {issue_key} "
                    f"(already defined in {seen_issues[issue_key]})"
                )
            else:
                seen_issues[issue_key] = neg_path

            target_persona = loaded_personas.get(cfg.npc_ref)
            if target_persona is None:
                errors.append(f"{neg_path}: npc_ref {cfg.npc_ref!r} not found under {personas_dir}")
            else:
                all_neg_intents = [
                    *cfg.allowed_intents.base,
                    *cfg.allowed_intents.on_offer_unlocked,
                ]
                unknown_intents = sorted(set(all_neg_intents) - set(target_persona.intents))
                if unknown_intents:
                    errors.append(
                        f"{neg_path}: allowed_intents {unknown_intents} not declared "
                        f"in persona {target_persona.persona_ref}"
                    )
                if cfg.default_mood not in target_persona.moods:
                    errors.append(
                        f"{neg_path}: default_mood {cfg.default_mood!r} not declared "
                        f"in persona {target_persona.persona_ref}"
                    )

    return errors


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for ``python -m gradsim_ai.apps.validate_content``."""
    parser = argparse.ArgumentParser(description="Validate content/ JSON files against schemas.")
    parser.add_argument(
        "--content-dir",
        type=Path,
        default=Path("../content"),
        help="Path to the repository content/ directory.",
    )
    args = parser.parse_args(argv)
    content_dir = args.content_dir.resolve()

    errors = validate_content_dir(content_dir)
    if errors:
        print(f"Content validation failed with {len(errors)} error(s):", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    personas_dir = content_dir / "personas"
    persona_count = len(list(personas_dir.glob("*.json"))) if personas_dir.exists() else 0
    neg_dir = content_dir / "negotiations"
    neg_count = len(list(neg_dir.glob("*.json"))) if neg_dir.exists() else 0
    print(
        f"Content validation passed ({persona_count} persona card(s), "
        f"{neg_count} negotiation config(s) checked)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

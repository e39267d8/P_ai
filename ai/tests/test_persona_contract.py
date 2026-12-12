"""Tests for PersonaCard schema, unified intent vocabulary, and content validator CLI."""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from gradsim_ai.apps.validate_content import main as validate_cli_main
from gradsim_ai.apps.validate_content import validate_content_dir
from gradsim_ai.contracts.persona import MAX_BACKGROUND_LEN, PersonaCard


def _valid_persona_payload() -> dict[str, object]:
    return {
        "schema_version": "0.1",
        "persona_id": "advisor_qingjiao",
        "version": 1,
        "display_name": "周老师",
        "role": "advisor",
        "archetype": "qingjiao_advisor",
        "intents": [
            "pressure",
            "refuse",
            "conditional_accept",
            "deflect",
            "paint_pie",
            "acknowledge",
        ],
        "fallback_intent": "deflect",
        "moods": ["impatient", "neutral"],
        "background": "某虚构高校计算机学院青椒副教授，面临非升即走考核压力。",
        "core_motivations": ["考核期内拿下顶会与国自然结题"],
        "vulnerabilities": ["极度焦虑学生进度慢拖累自己考核"],
        "taboos": [
            "当众质疑他的学术判断",
            "提出无条件延期",
            "直接提及学术不端字眼",
        ],
        "stance_rules": ["不会轻易接受降低目标级别，除非附加严格截稿条件"],
        "tone_tags": ["急躁", "口语短句"],
        "catchphrases": ["我也是为你好", "这事你自己看着办", "抓紧"],
        "prefill_starters": {
            "pressure": ["不是，", "你认真的？"],
            "conditional_accept": ["B也行，"],
        },
        "speech_constraints": {
            "max_chars_per_bubble": 60,
            "max_bubbles": 3,
            "forbidden_phrases": ["我理解你的感受", "总而言之"],
        },
        "sample_dialogues": [
            {
                "situation": f"示例场景 {i}",
                "intent": ["pressure", "refuse", "conditional_accept", "deflect", "acknowledge"][
                    i % 5
                ],
                "mood": "impatient" if i % 2 == 0 else "neutral",
                "bubbles": ["嗯" if i == 9 else f"测试短句 {i}", "[表情:微笑]"],
            }
            for i in range(10)
        ],
        "fallback_lines": {
            "default": ["先去把基线跑通再说。"],
            "content_blocked": ["这些先别扯，聊论文。"],
            "deflect": ["[已读不回]"],
        },
    }


def test_persona_card_valid_and_derived_properties() -> None:
    card = PersonaCard.model_validate(_valid_persona_payload())
    assert card.persona_ref == "advisor_qingjiao@1"
    assert card.expected_filename == "advisor_qingjiao.v1.json"
    assert len(card.sample_dialogues) == 10
    assert card.sample_dialogues[0].mood == "impatient"


def test_misspelled_intent_fails_schema_and_validator_cli(tmp_path: Path) -> None:
    """P1-1 acceptance: any typo in intent names across persona fields must fail CI."""
    # 1. Misspelled key in prefill_starters
    bad_prefill = _valid_persona_payload()
    bad_prefill["prefill_starters"] = {"accept_conditional": ["行吧"]}
    with pytest.raises(ValidationError, match="prefill_starters"):
        PersonaCard.model_validate(bad_prefill)

    # 2. Misspelled intent in sample_dialogues
    bad_sample = _valid_persona_payload()
    samples = list(bad_sample["sample_dialogues"])  # type: ignore[arg-type]
    samples[0] = {
        "situation": "谈目标",
        "intent": "pressue",  # intentional typo
        "bubbles": ["抓紧。"],
    }
    bad_sample["sample_dialogues"] = samples
    with pytest.raises(ValidationError, match="sample_dialogues"):
        PersonaCard.model_validate(bad_sample)

    # 3. Unknown non-reserved key in fallback_lines
    bad_fallback = _valid_persona_payload()
    bad_fallback["fallback_lines"] = {
        "default": ["行。"],
        "content_blocked": ["聊正事。"],
        "unknown_intent": ["嗯。"],
    }
    with pytest.raises(ValidationError, match="fallback_lines"):
        PersonaCard.model_validate(bad_fallback)

    # 4. End-to-end CLI check returns non-zero exit code on typo file
    personas_dir = tmp_path / "personas"
    personas_dir.mkdir(parents=True)
    bad_file = personas_dir / "advisor_qingjiao.v1.json"
    bad_file.write_text(json.dumps(bad_prefill, ensure_ascii=False), encoding="utf-8")

    errors = validate_content_dir(tmp_path)
    assert len(errors) >= 1
    assert "prefill_starters" in errors[0]
    assert validate_cli_main(["--content-dir", str(tmp_path)]) == 1


def test_persona_card_invalid_examples() -> None:
    # Fewer than 10 sample dialogues
    too_few = _valid_persona_payload()
    too_few["sample_dialogues"] = list(too_few["sample_dialogues"])[:9]  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        PersonaCard.model_validate(too_few)

    # Missing reserved fallback key content_blocked
    missing_fb = _valid_persona_payload()
    missing_fb["fallback_lines"] = {"default": ["先干活。"]}
    with pytest.raises(ValidationError, match="content_blocked"):
        PersonaCard.model_validate(missing_fb)

    # Non-snake_case persona_id
    bad_id = _valid_persona_payload()
    bad_id["persona_id"] = "AdvisorQingjiao"
    with pytest.raises(ValidationError, match="snake_case"):
        PersonaCard.model_validate(bad_id)

    # Extra unknown field forbidden
    extra_field = _valid_persona_payload()
    extra_field["secret_bonus"] = 100
    with pytest.raises(ValidationError):
        PersonaCard.model_validate(extra_field)

    # Background exceeds max length
    long_bg = _valid_persona_payload()
    long_bg["background"] = "字" * (MAX_BACKGROUND_LEN + 1)
    with pytest.raises(ValidationError):
        PersonaCard.model_validate(long_bg)


def test_validate_content_dir_checks_filename_and_json_syntax(tmp_path: Path) -> None:
    personas_dir = tmp_path / "personas"
    personas_dir.mkdir(parents=True)

    valid_payload = _valid_persona_payload()
    valid_file = personas_dir / "advisor_qingjiao.v1.json"
    valid_file.write_text(json.dumps(valid_payload, ensure_ascii=False), encoding="utf-8")
    assert validate_content_dir(tmp_path) == []
    assert validate_cli_main(["--content-dir", str(tmp_path)]) == 0

    # Filename version mismatch must fail
    wrong_name = personas_dir / "advisor_qingjiao.v2.json"
    wrong_name.write_text(json.dumps(valid_payload, ensure_ascii=False), encoding="utf-8")
    errors = validate_content_dir(tmp_path)
    assert any("filename must be 'advisor_qingjiao.v1.json'" in err for err in errors)
    wrong_name.unlink()

    # Corrupted JSON outside personas/ must also fail
    broken = tmp_path / "broken.json"
    broken.write_text("{not valid json", encoding="utf-8")
    errors_broken = validate_content_dir(tmp_path)
    assert any("invalid JSON" in err for err in errors_broken)


def test_repo_persona_cards_are_valid_drafts() -> None:
    """Repository v0 persona cards must pass schema, length, and content_status checks."""
    repo_root = Path(__file__).resolve().parents[2]
    content_dir = repo_root / "content"
    assert validate_content_dir(content_dir) == []

    for filename in ("advisor_qingjiao.v1.json", "senior_sister.v1.json"):
        raw = json.loads((content_dir / "personas" / filename).read_text(encoding="utf-8"))
        card = PersonaCard.model_validate(raw)
        assert card.content_status in ("draft", "reviewed", "final")
        for sample in card.sample_dialogues:
            assert len(sample.bubbles) <= card.speech_constraints.max_bubbles
            for bubble in sample.bubbles:
                assert len(bubble) <= card.speech_constraints.max_chars_per_bubble
                for phrase in card.speech_constraints.forbidden_phrases:
                    assert phrase not in bubble

    # Invalid content_status must fail validation
    bad_status = _valid_persona_payload()
    bad_status["content_status"] = "published"
    with pytest.raises(ValidationError):
        PersonaCard.model_validate(bad_status)

    # fallback_intent outside intents must fail
    bad_fb_intent = _valid_persona_payload()
    bad_fb_intent["fallback_intent"] = "nonexistent_intent"
    with pytest.raises(ValidationError, match="fallback_intent"):
        PersonaCard.model_validate(bad_fb_intent)

    # sample_dialogues mood outside moods vocabulary must fail (TD-010)
    bad_mood = _valid_persona_payload()
    samples = list(bad_mood["sample_dialogues"])  # type: ignore[arg-type]
    samples[0] = {**samples[0], "mood": "furious_typo"}
    bad_mood["sample_dialogues"] = samples
    with pytest.raises(ValidationError, match="mood"):
        PersonaCard.model_validate(bad_mood)

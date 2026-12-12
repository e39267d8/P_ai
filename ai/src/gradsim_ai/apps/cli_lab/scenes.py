"""Preset scenarios and persona loaders for the M0 CLI conversation lab."""

import json
from dataclasses import dataclass, field
from pathlib import Path

from gradsim_ai.contracts import AllowedFact, PersonaCard


@dataclass(frozen=True)
class LabScenePreset:
    """Self-contained M0 CLI scenario preset."""

    scene_id: str
    title: str
    persona_filename: str
    scene_name: str
    day: int
    semester: int
    default_mood: str
    player_attrs: dict[str, int]
    relation: dict[str, int]
    allowed_intents: list[str]
    allowed_facts: list[AllowedFact] = field(default_factory=list)
    opening_npc_line: str = ""


SCENE_PRESETS: dict[str, LabScenePreset] = {
    "semester_goal_meeting": LabScenePreset(
        scene_id="semester_goal_meeting",
        title="研一学期目标会（与周明远讨价还价）",
        persona_filename="advisor_qingjiao.v1.json",
        scene_name="semester_goal_meeting",
        day=15,
        semester=1,
        default_mood="impatient",
        player_attrs={"social": 5, "academic": 4},
        relation={"trust": 48, "satisfaction": 52},
        allowed_intents=[
            "refuse",
            "pressure",
            "conditional_accept",
            "deflect",
            "paint_pie",
        ],
        allowed_facts=[
            AllowedFact(
                fact_id="f_ccf_b_ok",
                text="如果学生承诺年底前投出完整稿件，导师底线可以接受一篇 B 类",
            )
        ],
        opening_npc_line="研一这学期别磨蹭，先定个目标：年底前冲一篇 A 类。",
    ),
    "wechat_intern_clash": LabScenePreset(
        scene_id="wechat_intern_clash",
        title="截稿前微信谈大厂实习（周明远高压态）",
        persona_filename="advisor_qingjiao.v1.json",
        scene_name="wechat_private",
        day=140,
        semester=3,
        default_mood="anxious",
        player_attrs={"social": 6, "academic": 6},
        relation={"trust": 42, "satisfaction": 45},
        allowed_intents=[
            "refuse",
            "pressure",
            "conditional_accept",
            "deflect",
            "acknowledge",
        ],
        allowed_facts=[
            AllowedFact(
                fact_id="f_ddl_10_days",
                text="距离顶会截稿仅剩 10 天，初稿和消融实验都还没补完",
            )
        ],
        opening_npc_line="听同门说你在面大厂暑期实习？手头这篇稿子写到哪了？",
    ),
    "senior_sister_chat": LabScenePreset(
        scene_id="senior_sister_chat",
        title="微信私聊林晚师姐（日常咨询与避坑）",
        persona_filename="senior_sister.v1.json",
        scene_name="wechat_private",
        day=45,
        semester=1,
        default_mood="calm",
        player_attrs={"social": 5, "academic": 4},
        relation={"trust": 65, "satisfaction": 60},
        allowed_intents=[
            "decode_subtext",
            "reveal_fact",
            "harsh_truth",
            "warn_gray",
            "practical_advice",
            "vent_tired",
            "comfort_ally",
        ],
        allowed_facts=[
            AllowedFact(
                fact_id="f_scholarship_ddl",
                text="学院一等奖学金材料下周五截止提交",
            ),
            AllowedFact(
                fact_id="f_exp_real_prob_40",
                text="你当前选的激进实验方案真实成功率大约只有 40%",
            ),
        ],
        opening_npc_line="刚改完一节盲审，咋了，周老板又在群里 @ 你了？",
    ),
}


def load_persona_for_preset(content_dir: Path, preset: LabScenePreset) -> PersonaCard:
    """Load the exact PersonaCard file referenced by ``preset``."""
    path = content_dir / "personas" / preset.persona_filename
    raw = json.loads(path.read_text(encoding="utf-8"))
    return PersonaCard.model_validate(raw)

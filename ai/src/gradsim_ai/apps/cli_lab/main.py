"""Interactive M0 CLI conversation lab for testing NPC dialogue end-to-end."""

import argparse
import os
import sys
import uuid
from collections.abc import Callable, Mapping
from pathlib import Path

from gradsim_ai.apps.cli_lab.scenes import (
    SCENE_PRESETS,
    LabScenePreset,
    load_persona_for_preset,
)
from gradsim_ai.contracts import (
    HistoryMessage,
    NpcRef,
    PersonaCard,
    ProviderConfigError,
    StateSummary,
    TextInput,
    TurnRequest,
    TurnResponse,
)
from gradsim_ai.gate import is_crisis_text, load_gate_rules
from gradsim_ai.llm_gateway import (
    LLMRouter,
    collect_required_env_vars,
    load_gateway_config,
)
from gradsim_ai.obs import DialogueDataLogger, FeedbackLogger, FeedbackRecord, OpsLogger
from gradsim_ai.pipeline import TurnDependencies, load_prompt_template, run_turn

MAX_CLI_HISTORY = 30


def load_dotenv_file(dotenv_path: Path) -> dict[str, str]:
    """Minimal standard-library ``.env`` parser (``apps/*`` layer only; never logs values)."""
    loaded: dict[str, str] = {}
    if not dotenv_path.exists():
        return loaded
    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ('"', "'"):
            value = value[1:-1]
        if key:
            loaded[key] = value
    return loaded


def collect_api_keys(
    required_env_vars: list[str],
    *,
    dotenv_path: Path,
    environ: Mapping[str, str] | None = None,
) -> tuple[dict[str, str], list[str]]:
    """Collect required provider API keys from process env first, falling back to ``.env``."""
    env_map = os.environ if environ is None else environ
    dotenv_values = load_dotenv_file(dotenv_path)
    api_keys: dict[str, str] = {}
    missing: list[str] = []
    for var_name in required_env_vars:
        val = env_map.get(var_name) or dotenv_values.get(var_name) or ""
        if val.strip():
            api_keys[var_name] = val.strip()
        else:
            missing.append(var_name)
    return api_keys, missing


def _format_turn_output(
    persona: PersonaCard,
    response: TurnResponse,
) -> list[str]:
    """Render NPC bubbles or standalone system crisis card per contract v0.1."""
    lines: list[str] = []
    if response.flags.crisis_detected:
        lines.append("=" * 56)
        for msg in response.messages:
            lines.append(msg.text)
        lines.append("=" * 56)
        lines.append("[提示] 如你当前安全，可继续输入或输入 /quit 退出（本轮未计入对话历史）。")
        return lines

    for msg in response.messages:
        lines.append(f"[{persona.display_name}] {msg.text}")

    models_desc = "/".join(dict.fromkeys(response.meta.models.values()))
    move_tag = f"move={response.player_move} | " if response.player_move else ""
    offer_tag = f"offer={response.offer_id} | " if response.offer_id else ""
    blocked_tag = " | content_blocked=True" if response.flags.content_blocked else ""
    lines.append(
        f"  [meta] status={response.status} | {move_tag}intent={response.intent} | "
        f"{offer_tag}facts={response.revealed_fact_ids} | latency={response.meta.latency_ms}ms | "
        f"models={models_desc}{blocked_tag}"
    )
    return lines


def _print_help(output_fn: Callable[[str], None], persona: PersonaCard) -> None:
    output_fn("可用命令：")
    output_fn("  /help             显示帮助")
    output_fn("  /mood <情绪>      切换 NPC 情绪，当前可选：" + ", ".join(persona.moods))
    output_fn("  /bad [原因]       将上一轮 NPC 回复标记为坏样本 -> feedback.jsonl")
    output_fn("  /fix <改写台词>   改写上一轮为正样本（多条用 | 分隔）-> feedback.jsonl")
    output_fn("  /history          查看当前对话历史条数")
    output_fn("  /reset            重置当前场景对话历史")
    output_fn("  /quit             退出实验台")


def _parse_fix_bubbles(raw_arg: str) -> list[str]:
    normalized = raw_arg.replace("\\n", "|")
    return [part.strip() for part in normalized.split("|") if part.strip()]


def _handle_feedback_command(
    *,
    kind: str,
    arg: str,
    last_turn: tuple[TurnRequest, TurnResponse] | None,
    persona: PersonaCard,
    deps: TurnDependencies,
    feedback_logger: FeedbackLogger | None,
    output_fn: Callable[[str], None],
) -> None:
    if feedback_logger is None or not feedback_logger.enabled:
        output_fn("[提示] 当前已关闭对话与反馈日志（dialogue_logging_enabled=false），标注未落盘。")
        return
    if last_turn is None:
        output_fn("[提示] 尚未完成可标注的对话回合。")
        return
    last_req, last_resp = last_turn
    if last_resp.flags.crisis_detected:
        output_fn("[提示] 上一轮为危机保护回合，按安全底线不记录标注数据。")
        return

    chosen_bubbles: list[str] | None = None
    reason: str | None = None
    if kind == "fix":
        chosen_bubbles = _parse_fix_bubbles(arg)
        if not chosen_bubbles:
            output_fn("用法：/fix <改写后的台词>（多条气泡可用 | 分隔）")
            return
    else:
        reason = arg.strip() or None

    record = FeedbackRecord(
        data_source=feedback_logger.data_source,
        feedback_kind="fix" if kind == "fix" else "bad",
        request_id=last_req.request_id,
        session_id=last_req.session_id,
        scene=last_req.scene,
        npc_id=persona.persona_id,
        persona_ref=persona.persona_ref,
        turn_request=last_req,
        response_status=last_resp.status,
        player_move=last_resp.player_move,
        brain_intent=last_resp.intent,
        offer_id=last_resp.offer_id,
        revealed_fact_ids=list(last_resp.revealed_fact_ids),
        rejected_messages=[m.text for m in last_resp.messages],
        chosen_messages=chosen_bubbles,
        reason=reason,
        prompt_versions=dict(last_resp.meta.prompt_versions),
        models=dict(last_resp.meta.models),
    )

    # P0 dual-layer crisis defense: scan all turn & annotation texts before persisting
    if any(is_crisis_text(txt, deps.gate_rules) for txt in record.all_texts()):
        output_fn("[提示] 标注或历史内容命中危机保护规则，按安全底线未落盘。")
        return

    feedback_logger.log_feedback(record)
    if kind == "fix" and chosen_bubbles is not None:
        output_fn(
            f"[标注] 已记录偏好改写（正样本 {len(chosen_bubbles)} 条气泡）"
            f" -> {feedback_logger.path.name} (request_id={last_req.request_id})"
        )
    else:
        output_fn(
            f"[标注] 已记录坏样本 -> {feedback_logger.path.name} (request_id={last_req.request_id})"
        )


def run_interactive_session(
    preset: LabScenePreset,
    persona: PersonaCard,
    deps: TurnDependencies,
    *,
    feedback_logger: FeedbackLogger | None = None,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
    session_id: str | None = None,
) -> int:
    """Run an interactive multi-turn CLI dialogue loop and return completed turn count."""
    active_session_id = session_id or f"cli-{uuid.uuid4().hex[:12]}"
    current_mood = preset.default_mood
    history: list[HistoryMessage] = []
    if preset.opening_npc_line:
        history.append(HistoryMessage(speaker="npc", text=preset.opening_npc_line))

    output_fn(f"\n=== 研究生模拟器 CLI 实验台 | {preset.title} ===")
    output_fn(
        f"角色：{persona.display_name} ({persona.persona_ref}) | 初始情绪：{current_mood} | "
        "输入 /help 查看命令，/quit 退出\n"
    )
    if preset.opening_npc_line:
        output_fn(f"[{persona.display_name}] {preset.opening_npc_line}")

    completed_turns = 0
    last_turn: tuple[TurnRequest, TurnResponse] | None = None
    while True:
        try:
            raw_input = input_fn("\n[你] ")
        except (EOFError, KeyboardInterrupt):
            output_fn("\n已退出实验台。")
            break

        text = raw_input.strip()
        if not text:
            continue

        if text == "/quit":
            output_fn("已退出实验台。")
            break
        if text == "/help":
            _print_help(output_fn, persona)
            continue
        if text == "/history":
            output_fn(f"当前对话历史共 {len(history)} 条消息。")
            continue
        if text == "/reset":
            history = (
                [HistoryMessage(speaker="npc", text=preset.opening_npc_line)]
                if preset.opening_npc_line
                else []
            )
            current_mood = preset.default_mood
            last_turn = None
            output_fn("已重置对话历史与情绪。")
            if preset.opening_npc_line:
                output_fn(f"[{persona.display_name}] {preset.opening_npc_line}")
            continue
        if text == "/mood" or text.startswith("/mood "):
            parts = text.split(maxsplit=1)
            if len(parts) < 2 or parts[1].strip() not in persona.moods:
                output_fn(f"无效情绪。可选：{', '.join(persona.moods)}")
            else:
                current_mood = parts[1].strip()
                output_fn(f"已切换 {persona.display_name} 情绪为：{current_mood}")
            continue
        if text == "/bad" or text.startswith("/bad "):
            arg = text[4:].strip()
            _handle_feedback_command(
                kind="bad",
                arg=arg,
                last_turn=last_turn,
                persona=persona,
                deps=deps,
                feedback_logger=feedback_logger,
                output_fn=output_fn,
            )
            continue
        if text == "/fix" or text.startswith("/fix "):
            arg = text[4:].strip()
            _handle_feedback_command(
                kind="fix",
                arg=arg,
                last_turn=last_turn,
                persona=persona,
                deps=deps,
                feedback_logger=feedback_logger,
                output_fn=output_fn,
            )
            continue

        request = TurnRequest(
            request_id=f"cli-{uuid.uuid4().hex[:12]}",
            session_id=active_session_id,
            scene=preset.scene_name,
            npc=NpcRef(npc_id=persona.persona_id, persona_ref=persona.persona_ref),
            state_summary=StateSummary(
                day=preset.day,
                semester=preset.semester,
                mood=current_mood,
                player_attrs=dict(preset.player_attrs),
                relation=dict(preset.relation),
            ),
            allowed_intents=list(preset.allowed_intents),
            allowed_facts=list(preset.allowed_facts),
            history=history[-MAX_CLI_HISTORY:],
            player_input=TextInput(kind="text", text=text),
        )

        response = run_turn(request, persona, deps)
        completed_turns += 1
        last_turn = (request, response)

        for line in _format_turn_output(persona, response):
            output_fn(line)

        # Contract v0.1 P0 rule: NEVER append crisis turn input or system card to history
        if not response.flags.crisis_detected:
            history.append(HistoryMessage(speaker="player", text=text))
            for msg in response.messages:
                history.append(HistoryMessage(speaker="npc", text=msg.text))

    return completed_turns


def _resolve_repo_root() -> Path:
    return Path(__file__).resolve().parents[5]


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint: ``uv run python -m gradsim_ai.apps.cli_lab``."""
    parser = argparse.ArgumentParser(description="GradSim M0 interactive CLI conversation lab.")
    parser.add_argument(
        "--env",
        choices=("dev", "test"),
        default="dev",
        help="Model config env ('dev' uses real API via .env; 'test' uses MockLLM).",
    )
    parser.add_argument(
        "--scene",
        choices=tuple(SCENE_PRESETS.keys()),
        default="semester_goal_meeting",
        help="Preset scenario to play.",
    )
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=None,
        help="Directory for ops.jsonl and dialogue_data.jsonl (default: <repo>/logs).",
    )
    parser.add_argument(
        "--no-dialogue-log",
        action="store_true",
        help="Force-disable dialogue_data.jsonl even when enabled in config.",
    )
    args = parser.parse_args(argv)

    repo_root = _resolve_repo_root()
    config_path = repo_root / "config" / f"models.{args.env}.json"
    gateway_config = load_gateway_config(config_path)

    required_vars = collect_required_env_vars(gateway_config)
    api_keys, missing_vars = collect_api_keys(
        required_vars,
        dotenv_path=repo_root / ".env",
    )
    if missing_vars:
        print(
            "缺少模型 API 密钥环境变量："
            f"{', '.join(missing_vars)}。\n"
            "请复制仓库根目录 .env.example 为 .env 并填入对应密钥后再运行，"
            "或使用 --env test 离线试跑。",
            file=sys.stderr,
        )
        return 1

    try:
        router = LLMRouter(gateway_config, api_keys=api_keys)
    except ProviderConfigError as exc:
        print(f"模型路由初始化失败：{exc.message}", file=sys.stderr)
        return 1

    preset = SCENE_PRESETS[args.scene]
    persona = load_persona_for_preset(repo_root / "content", preset)
    brain_prompt = load_prompt_template(repo_root / "prompts" / "brain_base.v2.md")
    mouth_prompt = load_prompt_template(repo_root / "prompts" / "mouth_base.v1.md")
    gate_rules = load_gate_rules(repo_root / "content" / "gate_rules.v1.json")

    log_dir = (args.log_dir or (repo_root / "logs")).resolve()
    ops_path = log_dir / "ops.jsonl"
    dlg_path = log_dir / "dialogue_data.jsonl"
    fb_path = log_dir / "feedback.jsonl"
    data_log_enabled = gateway_config.dialogue_logging_enabled and not args.no_dialogue_log
    ops_logger = OpsLogger(ops_path)
    dialogue_logger = DialogueDataLogger(
        dlg_path,
        enabled=data_log_enabled,
        data_source=gateway_config.data_source,
        ops_log_path=ops_path,
    )
    feedback_logger = FeedbackLogger(
        fb_path,
        enabled=data_log_enabled,
        data_source=gateway_config.data_source,
        ops_log_path=ops_path,
    )

    deps = TurnDependencies(
        router=router,
        brain_prompt=brain_prompt,
        mouth_prompt=mouth_prompt,
        gate_rules=gate_rules,
        ops_logger=ops_logger,
        dialogue_logger=dialogue_logger,
    )

    try:
        turns = run_interactive_session(
            preset,
            persona,
            deps,
            feedback_logger=feedback_logger,
        )
        print(f"本次共完成 {turns} 轮对话。运维日志：{ops_path}")
        if dialogue_logger.enabled:
            print(f"对话数据日志：{dlg_path}")
            print(f"人工标注日志：{fb_path}")
        return 0
    finally:
        ops_logger.close()
        dialogue_logger.close()
        feedback_logger.close()


if __name__ == "__main__":
    raise SystemExit(main())

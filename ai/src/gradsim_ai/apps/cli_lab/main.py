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
from gradsim_ai.apps.negotiation_sim import (
    LabGameState,
    NegotiationSession,
    NegotiationStartError,
    SettlementResult,
    load_negotiation_config,
)
from gradsim_ai.contracts import (
    HistoryMessage,
    NegotiationConfig,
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
    output_fn("  /help                 显示帮助")
    output_fn("  /mood <情绪>          切换 NPC 情绪，当前可选：" + ", ".join(persona.moods))
    output_fn("  /negotiate [ask_id]   发起通用博弈谈判（默认第一个诉求）")
    output_fn("  /chip [chip_id]       查看可用筹码，或为本回合暂存一张真实筹码")
    output_fn("  /accept               接受对方当前提出的方案并写回显式要求")
    output_fn("  /giveup               放弃当前博弈（按维持原状结算）")
    output_fn("  /state                查看显式要求卡片、关系、筹码状态与冷处理状态")
    output_fn("  /set <键> <整数>      实验台调数（如 /set paper_progress 50）")
    output_fn("  /event <事件名>       模拟重要剧本事件（打断冷处理但不恢复满意度）")
    output_fn("  /bad [原因]           将上一轮 NPC 回复标记为坏样本 -> feedback.jsonl")
    output_fn("  /fix <改写台词>       改写上一轮为正样本（多条用 | 分隔）-> feedback.jsonl")
    output_fn("  /history              查看当前对话历史条数")
    output_fn("  /reset                重置当前场景对话历史与博弈状态")
    output_fn("  /quit                 退出实验台")


def _print_settlement(
    result: SettlementResult,
    state: LabGameState,
    output_fn: Callable[[str], None],
) -> None:
    output_fn(f"\n[博弈结算] 结果档位={result.tier} | {result.reason}")
    output_fn(
        f"  满意度变化：{result.satisfaction_delta:+d} "
        f"（当前满意度={state.relation.get('satisfaction', 50)}）"
    )
    if result.cold_shoulder_triggered:
        output_fn(
            f"  [冷处理] 对方已进入今日冷处理"
            f"（本学期累计 {state.cold_shoulder_count_semester} 次）。"
        )
    if result.requirement_changes:
        output_fn("  显式要求写回：")
        for change in result.requirement_changes:
            output_fn(f"    - {change}")


def _print_state_summary(
    state: LabGameState,
    active_neg: NegotiationSession | None,
    output_fn: Callable[[str], None],
) -> None:
    cold_tag = (
        f"进行中（截至第 {state.cold_shoulder_until_day} 天，"
        f"本学期累计 {state.cold_shoulder_count_semester} 次）"
        if state.is_cold_shoulder_active()
        else f"无（本学期累计 {state.cold_shoulder_count_semester} 次）"
    )
    output_fn(
        f"[状态] 第 {state.semester} 学期第 {state.day} 天 | 活力={state.energy} | "
        f"关系={state.relation} | 属性={state.player_attrs}"
    )
    output_fn(f"  世界状态（筹码来源）：{state.world_state}")
    output_fn(f"  冷处理：{cold_tag}")
    if state.requirements:
        output_fn("  显式要求卡片：")
        for req in state.requirements.values():
            output_fn(f"    - [{req.requirement_id} / {req.kind}] {req.text}")
    else:
        output_fn("  显式要求卡片：（无）")
    if active_neg is not None and not active_neg.is_settled:
        band = active_neg.current_band()
        output_fn(
            f"  [当前博弈] 议题={active_neg.config.issue_id} | "
            f"回合={active_neg.round_index}/{active_neg.config.limits.max_rounds} | "
            f"档位=「{band.display}」（debug 分值={active_neg.effective_persuasion()}，"
            f"耐心={active_neg.patience}） | "
            f"待确认方案={active_neg.pending_offer_id or '无'}"
        )


def _apply_debug_set(arg: str, state: LabGameState, output_fn: Callable[[str], None]) -> None:
    parts = arg.split()
    if len(parts) != 2:
        output_fn("用法：/set <键> <整数>（例：/set paper_progress 50 或 /set satisfaction 75）")
        return
    key, raw_val = parts
    try:
        val = int(raw_val)
    except ValueError:
        output_fn(f"值必须为整数，收到：{raw_val!r}")
        return
    if key == "day" and val >= 1:
        state.day = val
    elif key == "semester" and val >= 1:
        state.semester = val
    elif key == "energy":
        state.energy = max(0, min(100, val))
    elif key in state.relation:
        state.relation[key] = max(0, min(100, val))
    elif key in state.player_attrs:
        state.player_attrs[key] = max(0, val)
    else:
        state.world_state[key] = val
    output_fn(f"[调试] 已设置 {key} = {val}")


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
    negotiation_config: NegotiationConfig | None = None,
    game_state: LabGameState | None = None,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
    session_id: str | None = None,
) -> int:
    """Run an interactive multi-turn CLI dialogue loop and return completed turn count."""
    active_session_id = session_id or f"cli-{uuid.uuid4().hex[:12]}"
    current_mood = preset.default_mood
    state = game_state or LabGameState(
        day=preset.day,
        semester=preset.semester,
        player_attrs=dict(preset.player_attrs),
        relation=dict(preset.relation),
    )
    if negotiation_config is not None:
        state.ensure_requirement(negotiation_config.initial_requirement)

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
    active_neg: NegotiationSession | None = None
    while True:
        if active_neg is not None and not active_neg.is_settled:
            prompt_label = (
                f"\n[你|博弈 R{active_neg.round_index}/{active_neg.config.limits.max_rounds}] "
            )
        else:
            prompt_label = "\n[你] "
        try:
            raw_input = input_fn(prompt_label)
        except (EOFError, KeyboardInterrupt):
            output_fn("\n已退出实验台。")
            break

        text = raw_input.strip()
        if not text:
            continue

        # Strip inline '# ...' comments on control slash commands (keep raw text for /bad & /fix)
        if text.startswith("/") and not (
            text == "/bad" or text.startswith("/bad ") or text == "/fix" or text.startswith("/fix ")
        ):
            text = text.split("#", 1)[0].strip()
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
        if text == "/state":
            _print_state_summary(state, active_neg, output_fn)
            continue
        if text == "/set" or text.startswith("/set "):
            _apply_debug_set(text[4:].strip(), state, output_fn)
            continue
        if text == "/event" or text.startswith("/event "):
            ev_name = text[6:].strip() or "重要剧本事件"
            interrupted = state.trigger_major_event(ev_name)
            if interrupted:
                output_fn(
                    f"[事件] 触发「{ev_name}」：已打断冷处理（已扣除满意度不恢复，"
                    f"当前满意度={state.relation.get('satisfaction', 50)}）。"
                )
            else:
                output_fn(f"[事件] 触发「{ev_name}」（当前无活跃冷处理）。")
            continue
        if text == "/reset":
            history = (
                [HistoryMessage(speaker="npc", text=preset.opening_npc_line)]
                if preset.opening_npc_line
                else []
            )
            current_mood = preset.default_mood
            last_turn = None
            active_neg = None
            output_fn("已重置对话历史、情绪与当前博弈。")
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
        if text == "/negotiate" or text.startswith("/negotiate "):
            if negotiation_config is None:
                output_fn("[提示] 当前场景未加载博弈配置。")
                continue
            if active_neg is not None and not active_neg.is_settled:
                output_fn("[提示] 当前已有进行中的博弈，请先继续或输入 /accept /giveup 结束。")
                continue
            ask_arg = text[10:].strip() or None
            try:
                active_neg = NegotiationSession.start(
                    negotiation_config,
                    state,
                    ask_id=ask_arg,
                    seed=active_session_id,
                )
            except NegotiationStartError as exc:
                output_fn(f"[无法发起博弈] {exc}")
                continue
            band = active_neg.current_band()
            output_fn(
                f"\n=== 博弈开始：{negotiation_config.title} ===\n"
                f"诉求：{active_neg.ask_text} | 回合上限：{negotiation_config.limits.max_rounds} | "
                f"当前态：【{band.display}】"
            )
            statuses = active_neg.list_chip_statuses()
            avail = [f"{s.chip_id}({s.label})" for s in statuses if s.available]
            output_fn(
                "可用筹码："
                + ("、".join(avail) if avail else "（当前无可用真实筹码，可 /chip 查看）")
            )
            continue
        if text == "/chip" or text.startswith("/chip "):
            if active_neg is None or active_neg.is_settled:
                output_fn("[提示] 请先用 /negotiate 发起博弈后再查看或打出筹码。")
                continue
            chip_arg = text[5:].strip()
            if not chip_arg:
                output_fn("本场筹码清单：")
                for st in active_neg.list_chip_statuses():
                    mark = "可用" if st.available else st.reason
                    output_fn(f"  - {st.chip_id}（{st.label}）：{mark}")
                continue
            try:
                played = active_neg.stage_chip(chip_arg)
            except ValueError as exc:
                output_fn(f"[筹码不可用] {exc}")
                continue
            band = active_neg.current_band()
            output_fn(
                f"[筹码] 已暂存「{played.label}」（{played.summary}），"
                f"将在下一条发言时打出；当前预期态：【{band.display}】"
            )
            continue
        if text == "/accept":
            if active_neg is None or active_neg.is_settled:
                output_fn("[提示] 当前没有进行中的博弈。")
                continue
            try:
                settlement = active_neg.accept_offer()
            except ValueError as exc:
                output_fn(f"[无法接受] {exc}")
                continue
            _print_settlement(settlement, state, output_fn)
            active_neg = None
            continue
        if text == "/giveup":
            if active_neg is None or active_neg.is_settled:
                output_fn("[提示] 当前没有进行中的博弈。")
                continue
            settlement = active_neg.give_up()
            _print_settlement(settlement, state, output_fn)
            active_neg = None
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
        if text.startswith("/"):
            cmd_token = text.split(maxsplit=1)[0]
            output_fn(f"[提示] 未知命令 {cmd_token!r}，输入 /help 查看可用命令。")
            continue

        # Cold shoulder during normal chat: intercept without LLM call UNLESS crisis signal!
        if (
            (active_neg is None or active_neg.is_settled)
            and state.is_cold_shoulder_active()
            and not is_crisis_text(text, deps.gate_rules)
        ):
            output_fn(f"[{persona.display_name}] [已读不回]")
            output_fn(
                "  [冷处理] 对方今日不再回复普通消息（可输入 /event 组会 模拟重要事件打断）。"
            )
            continue

        req_id = f"cli-{uuid.uuid4().hex[:12]}"
        if active_neg is not None and not active_neg.is_settled:
            if active_neg.awaiting_final_decision:
                output_fn(
                    "[提示] 已达回合上限，请使用 /accept 接受对方方案 "
                    f"[{active_neg.pending_offer_id}] 或输入 /giveup 放弃。"
                )
                continue
            request = active_neg.build_turn_request(
                request_id=req_id,
                session_id=active_session_id,
                player_input=TextInput(kind="text", text=text),
                history=history[-MAX_CLI_HISTORY:],
                mood=current_mood,
            )
        else:
            request = TurnRequest(
                request_id=req_id,
                session_id=active_session_id,
                scene=preset.scene_name,
                npc=NpcRef(npc_id=persona.persona_id, persona_ref=persona.persona_ref),
                state_summary=StateSummary(
                    day=state.day,
                    semester=state.semester,
                    mood=current_mood,
                    player_attrs=dict(state.player_attrs),
                    relation=dict(state.relation),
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
        if response.intent == "end_chat" and not response.flags.crisis_detected:
            output_fn("  [提示] 对方已主动结束本次对话。")

        if active_neg is not None and not active_neg.is_settled:
            outcome = active_neg.apply_turn_response(response)
            if not outcome.mutated:
                output_fn("  [博弈] 本轮为降级或危机回合，博弈状态与已暂存筹码均未扣减。")
            else:
                output_fn(f"  [博弈态] 【{outcome.band_rule.display}】")
                if outcome.offer_retracted:
                    output_fn("  [博弈] 对方态度转硬，已撤回先前松口的方案。")
                elif outcome.pending_offer_id:
                    offer_txt = next(
                        o.text
                        for o in active_neg.config.offers
                        if o.offer_id == outcome.pending_offer_id
                    )
                    output_fn(
                        f"  [方案] 对方松口提出 [{outcome.pending_offer_id}]：{offer_txt}\n"
                        "  输入 /accept 成交，或继续博弈 / /giveup 放弃。"
                    )
                if outcome.awaiting_final_decision:
                    output_fn("  [博弈] 已达最后回合，请输入 /accept 接受当前方案或 /giveup 放弃。")
                if outcome.settlement is not None:
                    _print_settlement(outcome.settlement, state, output_fn)
                    active_neg = None

        # Contract v0.2 P0 rule: NEVER append crisis turn input or system card to history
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
    parser.add_argument(
        "--negotiation",
        type=Path,
        default=None,
        help="Optional negotiation JSON (defaults to semester_paper_goal.v1.json for advisor).",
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
    mouth_prompt = load_prompt_template(repo_root / "prompts" / "mouth_base.v2.md")
    gate_rules = load_gate_rules(repo_root / "content" / "gate_rules.v1.json")

    negotiation_config: NegotiationConfig | None = None
    if args.negotiation is not None:
        negotiation_config = load_negotiation_config(args.negotiation.resolve())
    else:
        default_neg = repo_root / "content" / "negotiations" / "semester_paper_goal.v1.json"
        if default_neg.exists():
            candidate = load_negotiation_config(default_neg)
            if candidate.npc_ref == persona.persona_ref:
                negotiation_config = candidate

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
            negotiation_config=negotiation_config,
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

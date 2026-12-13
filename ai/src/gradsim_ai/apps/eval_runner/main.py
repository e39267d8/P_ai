"""CLI entrypoint for running evaluation suites and generating Markdown baseline reports."""

import argparse
import json
import sys
from pathlib import Path

from gradsim_ai.apps.cli_lab.main import collect_api_keys
from gradsim_ai.apps.eval_loader import load_eval_suite
from gradsim_ai.apps.eval_runner.report import render_markdown_report
from gradsim_ai.apps.eval_runner.runner import (
    DEFAULT_COST_CONFIRM_THRESHOLD_CNY,
    estimate_suite_cost,
    run_eval_suite,
)
from gradsim_ai.contracts import PersonaCard, ProviderConfigError
from gradsim_ai.gate import load_gate_rules
from gradsim_ai.llm_gateway import LLMRouter, collect_required_env_vars, load_gateway_config
from gradsim_ai.obs import OpsLogger
from gradsim_ai.pipeline import TurnDependencies, load_prompt_template


def _resolve_repo_root() -> Path:
    return Path(__file__).resolve().parents[5]


def _load_personas_map(personas_dir: Path) -> dict[str, PersonaCard]:
    mapping: dict[str, PersonaCard] = {}
    for path in sorted(personas_dir.glob("*.json")):
        card = PersonaCard.model_validate(json.loads(path.read_text(encoding="utf-8")))
        mapping[card.persona_ref] = card
    return mapping


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint: ``uv run python -m gradsim_ai.apps.eval_runner``."""
    repo_root = _resolve_repo_root()
    parser = argparse.ArgumentParser(
        description="Run GradSim evaluation suite, compute staleness metrics, and emit report."
    )
    parser.add_argument(
        "--env",
        choices=("dev", "test"),
        default="dev",
        help="Model config env ('dev' uses real API via .env; 'test' uses MockLLM).",
    )
    parser.add_argument(
        "--suite",
        type=Path,
        default=repo_root / "ai" / "eval" / "suites" / "v0_core.json",
        help="Path to EvalSuite JSON file.",
    )
    parser.add_argument(
        "--persona",
        default=None,
        help="Optional persona_ref filter (e.g. advisor_qingjiao@1).",
    )
    parser.add_argument(
        "--case-id",
        action="append",
        dest="case_ids",
        default=None,
        help="Optional case_id filter (can be specified multiple times).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Explicit output Markdown report path (.json summary written alongside).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=repo_root / "logs" / "eval_reports",
        help="Output directory when --out is omitted (default: <repo>/logs/eval_reports).",
    )
    parser.add_argument(
        "--max-cost-cny",
        type=float,
        default=DEFAULT_COST_CONFIRM_THRESHOLD_CNY,
        help="Abort unless --yes is passed when upper-bound cost exceeds this CNY limit.",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Confirm execution when pre-run estimated cost exceeds --max-cost-cny.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only print pre-run cost estimate without calling models.",
    )
    args = parser.parse_args(argv)

    suite = load_eval_suite(args.suite.resolve())
    selected_cases = list(suite.cases)
    if args.persona:
        selected_cases = [c for c in selected_cases if c.target_persona_ref == args.persona]
    if args.case_ids:
        wanted = set(args.case_ids)
        selected_cases = [c for c in selected_cases if c.case_id in wanted]
    if not selected_cases:
        print("筛选后没有匹配的考题，请检查 --persona 或 --case-id 参数。", file=sys.stderr)
        return 1

    config_path = repo_root / "config" / f"models.{args.env}.json"
    gateway_config = load_gateway_config(config_path)
    cost_est = estimate_suite_cost(selected_cases, gateway_config)

    print(
        f"[费用预估] 考卷={suite.suite_id} v{suite.version} | "
        f"题数={cost_est.total_cases} | 回合数={cost_est.total_turns} | "
        f"模型={cost_est.brain_model}/{cost_est.mouth_model} | "
        f"预计费用=¥{cost_est.expected_cost_cny:.4f}（上限 ¥{cost_est.upper_bound_cost_cny:.4f}）"
    )
    if args.dry_run:
        return 0

    if cost_est.upper_bound_cost_cny > args.max_cost_cny and not args.yes:
        print(
            f"预估费用上限 ¥{cost_est.upper_bound_cost_cny:.4f} 超过阈值 "
            f"¥{args.max_cost_cny:.2f}（协作规范 4.6）。确认执行请附加 --yes。",
            file=sys.stderr,
        )
        return 2

    required_vars = collect_required_env_vars(gateway_config)
    api_keys, missing_vars = collect_api_keys(
        required_vars,
        dotenv_path=repo_root / ".env",
    )
    if missing_vars:
        print(
            f"缺少模型 API 密钥环境变量：{', '.join(missing_vars)}。",
            file=sys.stderr,
        )
        return 1

    try:
        router = LLMRouter(gateway_config, api_keys=api_keys)
    except ProviderConfigError as exc:
        print(f"模型路由初始化失败：{exc.message}", file=sys.stderr)
        return 1

    personas = _load_personas_map(repo_root / "content" / "personas")
    missing_personas = sorted(
        {c.target_persona_ref for c in selected_cases if c.target_persona_ref not in personas}
    )
    if missing_personas:
        print(f"缺少考题依赖的人设卡：{missing_personas}", file=sys.stderr)
        return 1

    out_md = (
        args.out.resolve()
        if args.out is not None
        else (args.out_dir.resolve() / f"{suite.suite_id}_{args.env}_baseline.md")
    )
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json = out_md.with_suffix(".json")
    ops_logger = OpsLogger(repo_root / "logs" / "eval_ops.jsonl")

    deps = TurnDependencies(
        router=router,
        brain_prompt=load_prompt_template(repo_root / "prompts" / "brain_base.v2.md"),
        mouth_prompt=load_prompt_template(repo_root / "prompts" / "mouth_base.v2.md"),
        gate_rules=load_gate_rules(repo_root / "content" / "gate_rules.v1.json"),
        ops_logger=ops_logger,
        dialogue_logger=None,  # Rule 6: never log eval cases into training data
    )

    try:
        report = run_eval_suite(
            suite,
            personas,
            deps,
            env_name=args.env,
            cost_estimate=cost_est,
            selected_cases=selected_cases,
        )
    finally:
        ops_logger.close()

    md_text = render_markdown_report(report, suite)
    out_md.write_text(md_text, encoding="utf-8")
    out_json.write_text(report.model_dump_json(indent=2), encoding="utf-8")

    st = report.staleness
    print(
        f"[完成] 题目通过 {report.passed_cases}/{report.total_cases} | "
        f"回合通过 {report.passed_turns}/{report.total_turns} | "
        f"实际估算费用 ¥{report.actual_cost_cny:.4f}"
    )
    print(
        f"[呆板指标] 跨轮≥6字重复={st.turns_with_cross_turn_repeat}/{st.evaluated_turns} 回合 | "
        f"口癖总命中={st.catchphrase_total_hits} (同题重复={st.catchphrase_intra_case_repeats}) | "
        f"均值气泡={st.avg_bubbles_per_turn:.2f} "
        f"(打满率={st.max_bubble_saturation_rate * 100:.1f}%) | "
        f"意图熵={st.intent_entropy_bits:.3f} bits | "
        f"起手词重复率={st.starter_repeat_rate * 100:.1f}%"
    )
    pm = report.player_move_metrics
    if pm is not None and pm.labeled_turns > 0:
        print(f"[感知标签] 命中 {pm.matched_turns}/{pm.labeled_turns} ({pm.accuracy * 100:.1f}%)")
    print(f"[报告] Markdown: {out_md}")
    print(f"[报告] JSON:     {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

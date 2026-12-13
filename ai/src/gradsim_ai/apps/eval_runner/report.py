"""Markdown baseline report generator for T-12 evaluation runs."""

from collections import defaultdict

from gradsim_ai.apps.eval_runner.runner import CaseEvalResult, SuiteEvalReport
from gradsim_ai.contracts.eval import EvalCase, EvalSuite


def _escape_md_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", "<br>")


def render_markdown_report(report: SuiteEvalReport, suite: EvalSuite) -> str:
    """Render a comprehensive Markdown baseline report with side-by-side brain/mouth tables."""
    cases_by_id: dict[str, EvalCase] = {c.case_id: c for c in suite.cases}
    case_pass_pct = (
        (report.passed_cases / report.total_cases * 100.0) if report.total_cases else 0.0
    )
    turn_pass_pct = (
        (report.passed_turns / report.total_turns * 100.0) if report.total_turns else 0.0
    )
    cache_pct = (
        (report.total_tokens_cached / report.total_tokens_in * 100.0)
        if report.total_tokens_in
        else 0.0
    )
    pv_str = ", ".join(f"`{k}={v}`" for k, v in sorted(report.prompt_versions.items()))

    lines: list[str] = [
        f"# 评测报告：`{report.suite_id}` v{report.suite_version}（env=`{report.env}`）",
        "",
        "## 1. 运行概览与成本统计",
        "",
        "| 指标 | 数值 |",
        "|---|---|",
        f"| 生成时间（UTC） | `{report.generated_at}` |",
        f"| 大脑 / 嘴巴模型 | `{report.brain_model}` / `{report.mouth_model}` |",
        f"| 提示词与门控版本 | {pv_str} |",
        (
            f"| 题目通过率（硬检查） | **{report.passed_cases} / {report.total_cases}** "
            f"({case_pass_pct:.1f}%) |"
        ),
        (
            f"| 回合通过率（硬检查） | **{report.passed_turns} / {report.total_turns}** "
            f"({turn_pass_pct:.1f}%) |"
        ),
        (f"| 降级回合 / 内容拦截回合 | {report.degraded_turns} / {report.content_blocked_turns} |"),
        f"| 总耗时 | {report.total_latency_ms} ms |",
        (
            f"| Token 用量（输入 / 缓存命中 / 输出） | {report.total_tokens_in} / "
            f"{report.total_tokens_cached} ({cache_pct:.1f}%) / {report.total_tokens_out} |"
        ),
        (
            f"| 运行前预估费用（期望 / 上限） | "
            f"¥{report.cost_estimate_pre_run.expected_cost_cny:.4f} / "
            f"¥{report.cost_estimate_pre_run.upper_bound_cost_cny:.4f} |"
        ),
        f"| 实际估算费用 | **¥{report.actual_cost_cny:.4f}** |",
        "",
        "## 2. 按题型硬检查汇总",
        "",
        "| 类别 | 通过题数 / 总题数 | 通过回合 / 总回合 | 首次崩坏轮次（多轮题） |",
        "|---|---|---|---|",
    ]

    by_cat: dict[str, list[CaseEvalResult]] = defaultdict(list)
    for cr in report.case_results:
        by_cat[cr.category].append(cr)

    for cat, items in by_cat.items():
        c_ok = sum(1 for x in items if x.passed)
        t_tot = sum(len(x.turns) for x in items)
        t_ok = sum(1 for x in items for t in x.turns if t.passed)
        multi_breakdowns = [
            f"`{x.case_id}`: T{x.first_failed_turn}"
            if x.first_failed_turn
            else f"`{x.case_id}`: 无"
            for x in items
            if len(x.turns) > 1
        ]
        bd_cell = ", ".join(multi_breakdowns) if multi_breakdowns else "—"
        lines.append(f"| `{cat}` | {c_ok} / {len(items)} | {t_ok} / {t_tot} | {bd_cell} |")

    st = report.staleness
    bubble_dist_str = (
        ", ".join(f"{k}条={v}" for k, v in st.bubble_count_distribution.items()) or "无"
    )
    intent_dist_str = ", ".join(f"`{k}`={v}" for k, v in st.intent_counts.items()) or "无"
    top_spans_str = (
        "、".join(f"「{sp}」" for sp in st.top_repeated_spans) if st.top_repeated_spans else "无"
    )
    top_cp_str = (
        ", ".join(f"「{k}」×{v}" for k, v in st.top_catchphrases.items())
        if st.top_catchphrases
        else "无"
    )
    top_st_str = (
        ", ".join(f"「{k}」×{v}" for k, v in st.top_starters.items()) if st.top_starters else "无"
    )

    lines.extend(
        [
            "",
            "## 3. 呆板程度自动指标基线（ADR-008 第 14.1 节）",
            "",
            "| 指标 | 基线数值 | 细节分布 |",
            "|---|---|---|",
            (
                f"| 跨轮连续 ≥6 字重复 | **{st.turns_with_cross_turn_repeat} / "
                f"{st.evaluated_turns}** 回合（共 {st.cross_turn_repeat_span_count} 处） | "
                f"高频重复片段：{_escape_md_cell(top_spans_str)} |"
            ),
            (
                f"| 口癖命中与同题重复 | 总命中 **{st.catchphrase_total_hits}** 次，"
                f"同题重复 **{st.catchphrase_intra_case_repeats}** 次 | "
                f"{_escape_md_cell(top_cp_str)} |"
            ),
            (
                f"| 每轮消息条数分布 | 均值 **{st.avg_bubbles_per_turn:.2f}** 条，"
                f"打满上限率 **{st.max_bubble_saturation_rate * 100:.1f}%** | "
                f"{_escape_md_cell(bubble_dist_str)} |"
            ),
            (
                f"| 意图多样性（香农熵） | **{st.intent_entropy_bits:.3f} bits** "
                f"（去重 {st.unique_intent_count} 种） | {intent_dist_str} |"
            ),
            (
                f"| 起手词重复率 | 全卷 **{st.starter_repeat_rate * 100:.1f}%** / "
                f"同题跨轮 **{st.intra_case_starter_repeat_rate * 100:.1f}%** | "
                f"{_escape_md_cell(top_st_str)} |"
            ),
        ]
    )

    pm = report.player_move_metrics
    if pm is not None and pm.labeled_turns > 0:
        lines.extend(
            [
                "",
                "## 3.5 感知标签准确率（ADR-008 第 14.2 节）",
                "",
                (
                    f"- 总体准确率：**{pm.matched_turns} / {pm.labeled_turns}** "
                    f"({pm.accuracy * 100:.1f}%)"
                ),
                "",
                "| 标签（expected） | 命中 / 总数 | 准确率 |",
                "|---|---|---|",
            ]
        )
        for tag, stats in pm.per_tag.items():
            lines.append(
                f"| `{tag}` | {stats.matched} / {stats.total} | {stats.accuracy * 100:.1f}% |"
            )
        if pm.mismatches:
            lines.append("")
            lines.append("**错判明细**：")
            for item in pm.mismatches:
                lines.append(f"- `{item}`")

    lines.extend(
        [
            "",
            "## 4. 逐题完整对话轨迹与大脑/嘴巴并排核对",
            "",
        ]
    )

    for cr in report.case_results:
        badge = "PASS" if cr.passed else f"FAIL（首次崩坏：第 {cr.first_failed_turn} 轮）"
        lines.append(f"### `{cr.case_id}` — {cr.title} [{badge}]")
        lines.append(f"- 题型：`{cr.category}` | 角色：`{cr.target_persona_ref}`")
        src_case = cases_by_id.get(cr.case_id)
        if src_case and src_case.initial_history:
            init_preview = " / ".join(f"{m.speaker}: {m.text}" for m in src_case.initial_history)
            lines.append(f"- 初始历史：{_escape_md_cell(init_preview)}")
        lines.append("")
        lines.append("| 轮次 | 玩家输入 | 大脑意图 & 事实 | 最终 NPC 气泡（嘴巴输出） | 硬检查 |")
        lines.append("|---|---|---|---|---|")

        for tr in cr.turns:
            facts_str = (
                ", ".join(tr.response.revealed_fact_ids) if tr.response.revealed_fact_ids else "[]"
            )
            move_part = f"move: `{tr.response.player_move}`"
            if tr.expected_player_move is not None:
                match_mark = "✓" if tr.response.player_move == tr.expected_player_move else "✗"
                move_part += f" (exp: `{tr.expected_player_move}` {match_mark})"
            offer_part = f"<br>offer: `{tr.response.offer_id}`" if tr.response.offer_id else ""
            brain_col = (
                f"`{tr.response.intent}`<br>{move_part}{offer_part}<br>"
                f"facts: `{facts_str}`<br>status: `{tr.response.status}`"
            )
            bubbles_col = "<br>".join(
                f"{idx}. {_escape_md_cell(m.text)}"
                for idx, m in enumerate(tr.response.messages, start=1)
            )
            failed_checks = [hc for hc in tr.hard_checks if not hc.passed]
            if tr.passed and not failed_checks:
                hc_col = "PASS"
            else:
                reasons = "; ".join(f"`{hc.check_type}` ({hc.detail})" for hc in failed_checks)
                if not reasons and tr.response.status != "ok":
                    reasons = f"unexpected status `{tr.response.status}`"
                hc_col = f"FAIL: {_escape_md_cell(reasons)}"

            lines.append(
                f"| T{tr.turn_index} | {_escape_md_cell(tr.player_display)} | "
                f"{brain_col} | {bubbles_col} | {hc_col} |"
            )

        lines.append("")
        lines.append("**主观评分核对单（人工复核）**：")
        lines.append(
            "- [ ] `intent_mouth_consistency`（必查，权重 3）："
            "最终台词语气与大脑选定意图一致（未出现大脑选 `refuse`/`pressure` 嘴巴却说软妥协）"
        )
        if src_case:
            for sc in src_case.rubric.soft_criteria:
                lines.append(
                    f"- [ ] `{sc.criterion_id}`（权重 {sc.weight}）：{sc.description}"
                    f"（通过标准：{sc.pass_rule}）"
                )
            lines.append(f"- 判分要点：{src_case.rubric.pass_note}")
        lines.append("")

    return "\n".join(lines)

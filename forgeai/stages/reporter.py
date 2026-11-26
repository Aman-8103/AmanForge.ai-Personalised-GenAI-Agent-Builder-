"""Stage 7: Honest Scorecard & Quality Report Generator."""

from __future__ import annotations

from forgeai.models import (
    AgentDefinition,
    IterationChangeLog,
    IterationScore,
    JudgeVerdict,
    RequirementsDoc,
    TournamentCandidateResult,
)


def render_scorecard_markdown(
    agent_def: AgentDefinition,
    scores: list[IterationScore],
    tournament: list[TournamentCandidateResult],
) -> str:
    lines = [
        f"# ForgeAI Scorecard — {agent_def.name}",
        "",
        f"- **Agent ID**: `{agent_def.agent_id}`",
        f"- **Winning Version**: `{agent_def.version}`",
        f"- **Attached Tools**: `{', '.join(agent_def.tools) if agent_def.tools else 'None'}`",
        f"- **Retrieval Config**: `mode={agent_def.retrieval_config.retrieval_mode}`, "
        f"`chunk_size={agent_def.retrieval_config.chunk_size}`, "
        f"`overlap={agent_def.retrieval_config.chunk_overlap}`, "
        f"`top_k={agent_def.retrieval_config.top_k}`, "
        f"`min_score={agent_def.retrieval_config.min_score_threshold}`",
        "",
    ]

    if tournament:
        lines += [
            "## Prompt Tournament Results",
            "",
            "| Candidate | Strategy | Pass Rate | Groundedness | Fact Acc | Refusal Acc | Avg Latency (ms) | Selected |",
            "|---|---|---:|---:|---:|---:|---:|:---:|",
        ]
        for t in tournament:
            mark = "YES" if t.selected else "no"
            lines.append(
                f"| `{t.candidate_id}` | `{t.strategy_name}` | {t.pass_rate:.1%} | {t.avg_groundedness:.2f} | "
                f"{t.avg_fact_accuracy:.2f} | {t.refusal_accuracy:.1%} | {t.avg_latency_ms:.0f} | **{mark}** |"
            )
        lines.append("")

    lines += [
        "## Per-Iteration Evaluation Scorecard",
        "",
        "| Iter | Label | Passed | Pass Rate | Groundedness | Fact Acc | Refusal Acc | Contract OK | Retrieval Miss | Prompt Defect | Hallucination | Wrong Refusal | Avg Latency |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in scores:
        fb = s.failure_breakdown
        lines.append(
            f"| {s.iteration} | `{s.label}` | {s.passed_cases}/{s.total_cases} | {s.pass_rate:.1%} | "
            f"{s.avg_groundedness:.2f} | {s.avg_fact_accuracy:.2f} | {s.refusal_accuracy:.1%} | "
            f"{s.contract_compliance_rate:.1%} | {fb.get('retrieval_miss', 0)} | "
            f"{fb.get('prompt_defect', 0)} | {fb.get('hallucination', 0)} | {fb.get('wrong_refusal', 0)} | "
            f"{s.avg_latency_ms:.0f} ms |"
        )
    lines.append("")
    return "\n".join(lines)


def render_honest_report_markdown(
    req: RequirementsDoc,
    agent_def: AgentDefinition,
    tournament: list[TournamentCandidateResult],
    scores: list[IterationScore],
    change_logs: list[IterationChangeLog],
    final_verdicts: list[JudgeVerdict],
    budget_note: str = "",
) -> str:
    best_score = max(scores, key=lambda s: (s.pass_rate, s.avg_groundedness, s.avg_fact_accuracy))
    failing = [v for v in final_verdicts if not v.passed]

    lines = [
        f"# ForgeAI Quality & Diagnostic Report — {agent_def.name}",
        "",
        "## 1. Executive Summary",
        f"- **Brief**: {req.brief}",
        f"- **Groundability Guard Status**: `{req.groundability.overall_status}`",
        f"- **Final Best Pass Rate**: **{best_score.passed_cases}/{best_score.total_cases} ({best_score.pass_rate:.1%})**",
        f"- **Avg Groundedness**: `{best_score.avg_groundedness:.2f}` | **Avg Fact Accuracy**: `{best_score.avg_fact_accuracy:.2f}` | **Refusal Accuracy**: `{best_score.refusal_accuracy:.1%}`",
        f"- **Attached Tools**: `{', '.join(agent_def.tools) if agent_def.tools else 'None'}` (Notes: {agent_def.notes})",
    ]
    if budget_note:
        lines.append(f"- **Budget / Stopping Note**: {budget_note}")
    lines.append("")

    if req.groundability.ungroundable_gaps:
        lines += [
            "## 2. Groundability Guard Findings",
            "The following gaps were detected at intake and explicitly routed into `must_refuse_topics` so the agent refuses rather than hallucinates:",
        ]
        for g in req.groundability.ungroundable_gaps:
            lines.append(f"- {g}")
        lines.append("")

    if tournament:
        lines += [
            "## 3. Prompt Tournament Comparison",
            "| Candidate | Strategy | Pass Rate | Groundedness | Fact Acc | Refusal Acc | Winner |",
            "|---|---|---:|---:|---:|---:|:---:|",
        ]
        for t in tournament:
            lines.append(
                f"| `{t.candidate_id}` | `{t.strategy_name}` | {t.pass_rate:.1%} | {t.avg_groundedness:.2f} | "
                f"{t.avg_fact_accuracy:.2f} | {t.refusal_accuracy:.1%} | {'WINNER' if t.selected else ''} |"
            )
        lines.append("")

    lines += ["## 4. Critic–Optimizer Iteration Log"]
    if not change_logs:
        lines.append("No critic-optimizer iterations were required or executed beyond baseline.")
    else:
        for log in change_logs:
            lines += [
                f"### Iteration {log.iteration}",
                f"- **Diagnosis (Why)**: {log.why}",
                f"- **Failures Addressed**: {', '.join(log.failures_addressed) if log.failures_addressed else 'N/A'}",
                f"- **What Changed**:",
            ]
            for ch in log.what_changed:
                lines.append(f"  - {ch}")
            lines.append(
                f"- **Score Before -> After**: `{log.score_before.pass_rate:.1%}` ({log.score_before.passed_cases}/{log.score_before.total_cases}) "
                f"-> `{log.score_after.pass_rate:.1%}` ({log.score_after.passed_cases}/{log.score_after.total_cases})"
            )
            lines.append("")

    lines += [
        "## 5. Honest Failure Analysis — What Still Fails and Why",
    ]
    if not failing:
        lines.append(
            "All evaluated cases in the final best checkpoint passed automated deterministic and atomic-judge checks. "
            "**Caveat**: automated eval sets generated from the source corpus may not exhaustively cover unseen user phrasing, "
            "and small open models remain sensitive to multi-hop numeric aggregation or heavily nested tables."
        )
    else:
        lines.append(
            f"**{len(failing)} of {len(final_verdicts)} cases still fail** in the final checkpoint. Root causes:"
        )
        lines.append("")
        for v in failing:
            lines += [
                f"### `{v.case_id}` (`{v.category}` -> `{v.failure_category}`)",
                f"- **Question**: {v.question}",
                f"- **Scores**: groundedness=`{v.groundedness_score:.2f}`, fact_acc=`{v.fact_accuracy_score:.2f}`, refusal_correct=`{v.refusal_correct}`",
                f"- **Retrieved Sources**: {', '.join(v.retrieved_sources) or 'none'} | **Tools Called**: {', '.join(v.tools_called) or 'none'}",
                f"- **Why it failed**: {v.rationale}",
                f"- **Agent Answer Excerpt**: {v.agent_answer[:280].replace(chr(10), ' ')}",
                "",
            ]

    return "\n".join(lines)

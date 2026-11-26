"""End-to-end ForgeAI pipeline orchestrator."""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from rich.console import Console

from forgeai.config import ForgeConfig
from forgeai.ingestion.loader import load_documents_from_dir
from forgeai.llm.client import BudgetExceededError, LLMClient
from forgeai.models import (
    AgentDefinition,
    EvalCase,
    IterationChangeLog,
    IterationScore,
    JudgeVerdict,
    RequirementsDoc,
    TournamentCandidateResult,
)
from forgeai.runner.agent_runner import AgentRunner
from forgeai.stages.critic import run_critic_optimizer_loop
from forgeai.stages.eval_gen import generate_eval_set
from forgeai.stages.generator import CandidatePrompt, generate_agent_candidates
from forgeai.stages.intake import run_intake_and_groundability
from forgeai.stages.judge import evaluate_agent
from forgeai.stages.reporter import render_honest_report_markdown, render_scorecard_markdown


@dataclass
class PipelineResult:
    blocked_by_groundability: bool
    output_dir: Path
    requirements: RequirementsDoc
    agent_def: AgentDefinition | None = None
    eval_cases: list[EvalCase] | None = None
    tournament_results: list[TournamentCandidateResult] | None = None
    scores: list[IterationScore] | None = None
    change_logs: list[IterationChangeLog] | None = None
    final_verdicts: list[JudgeVerdict] | None = None


def _select_stratified_subset(cases: list[EvalCase], max_size: int = 8) -> list[EvalCase]:
    """Pick a balanced stratified subset across categories for fast prompt tournament."""
    if len(cases) <= max_size:
        return cases
    by_cat: dict[str, list[EvalCase]] = {}
    for c in cases:
        by_cat.setdefault(c.category, []).append(c)

    picked: list[EvalCase] = []
    idx = 0
    cats = list(by_cat.keys())
    while len(picked) < max_size:
        added_any = False
        for cat in cats:
            bucket = by_cat[cat]
            if idx < len(bucket) and len(picked) < max_size:
                picked.append(bucket[idx])
                added_any = True
        if not added_any:
            break
        idx += 1
    return picked


def _render_requirements_md(req: RequirementsDoc) -> str:
    lines = [
        "# ForgeAI Requirements & Groundability Specification",
        "",
        f"- **Brief**: {req.brief}",
        f"- **Scope**: {req.scope}",
        f"- **Audience**: {req.audience}",
        f"- **Tone**: {req.tone}",
        f"- **Groundability Status**: `{req.groundability.overall_status}`",
        f"- **Recommended Tools**: `{', '.join(req.recommended_tools) if req.recommended_tools else 'None'}`",
        "",
        "## Clarifying Interview Q&A",
    ]
    if req.clarifying_qa:
        for i, qa in enumerate(req.clarifying_qa, 1):
            lines.append(f"{i}. **Q**: {qa.question}\n   **A**: {qa.answer}")
    else:
        lines.append("No clarifying questions needed.")

    lines += ["", "## Must-Answer Topics"]
    for t in req.must_answer_topics:
        lines.append(f"- {t}")

    lines += ["", "## Must-Refuse Topics"]
    for t in req.must_refuse_topics:
        lines.append(f"- {t}")

    lines += ["", "## Groundability Breakdown"]
    for item in req.groundability.items:
        lines.append(f"- **[{item.status}]** {item.topic} — *Evidence*: `{item.evidence}` ({item.reason})")
    if req.groundability.blocking_reason:
        lines += ["", f"> **BLOCKING REASON**: {req.groundability.blocking_reason}"]

    return "\n".join(lines)


def run_forge_pipeline(
    brief: str,
    docs_dir: str | Path,
    output_dir: str | Path,
    config: ForgeConfig | None = None,
    unattended: bool = False,
    preset_answers: list[str] | None = None,
    run_tournament: bool = True,
    tournament_subset_size: int = 5,
    eval_target_count: int = 20,
    input_fn: Callable[[str], str] = input,
) -> PipelineResult:
    """Execute the full ForgeAI factory pipeline and persist all artifacts."""
    console = Console()
    cfg = config or ForgeConfig()
    llm = LLMClient(cfg)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    docs_path_str = str(Path(docs_dir).resolve())

    console.print("[bold cyan][1/6] Loading documents...[/bold cyan]")
    docs = load_documents_from_dir(docs_path_str)
    console.print(f"Loaded {len(docs)} documents from {docs_path_str}")

    console.print("[bold cyan][2/6] Running Intake Interviewer & Groundability Guard...[/bold cyan]")
    req = run_intake_and_groundability(
        brief=brief,
        docs=docs,
        docs_dir=docs_path_str,
        llm=llm,
        unattended=unattended,
        preset_answers=preset_answers,
        input_fn=input_fn,
    )
    (out_path / "requirements.json").write_text(req.model_dump_json(indent=2), encoding="utf-8")
    (out_path / "requirements.md").write_text(_render_requirements_md(req), encoding="utf-8")

    if req.groundability.overall_status == "UNGROUNDABLE":
        block_msg = (
            f"# ForgeAI Groundability Guard: BLOCKED\n\n"
            f"**Reason**: {req.groundability.blocking_reason}\n\n"
            f"## Ungroundable Gaps\n"
            + "\n".join(f"- {g}" for g in req.groundability.ungroundable_gaps)
        )
        (out_path / "report.md").write_text(block_msg, encoding="utf-8")
        console.print(f"[bold red]Groundability Guard BLOCKED generation:[/bold red] {req.groundability.blocking_reason}")
        return PipelineResult(blocked_by_groundability=True, output_dir=out_path, requirements=req)

    console.print(
        f"Groundability: [green]{req.groundability.overall_status}[/green] | "
        f"Recommended tools: {req.recommended_tools or 'None'}"
    )

    console.print("[bold cyan][3/6] Generating declarative agent & candidate prompts...[/bold cyan]")
    base_agent, candidates = generate_agent_candidates(req, docs, docs_path_str, llm)
    console.print(f"Generated {len(candidates)} candidate prompts | Tools attached: {base_agent.tools or 'None'}")

    console.print("[bold cyan][4/6] Auto-generating grounded evaluation set (>=20 cases)...[/bold cyan]")
    eval_cases = generate_eval_set(req, base_agent, docs, llm, target_count=eval_target_count)
    (out_path / "eval_set.json").write_text(
        json.dumps([c.model_dump() for c in eval_cases], indent=2),
        encoding="utf-8",
    )
    console.print(f"Generated and verified {len(eval_cases)} eval cases.")

    runner = AgentRunner(agent_def=copy.deepcopy(base_agent), llm=llm, docs=docs)

    # Optional Prompt Tournament stretch goal
    tournament_results: list[TournamentCandidateResult] = []
    budget_note = ""

    if run_tournament and len(candidates) > 1:
        console.print("[bold cyan][4b/6] Running Prompt Tournament across candidates...[/bold cyan]")
        subset = _select_stratified_subset(eval_cases, max_size=tournament_subset_size)
        best_cand: CandidatePrompt | None = None
        best_key = (-1.0, -1.0, -1.0)

        for cand in candidates:
            try:
                cand_def = copy.deepcopy(base_agent)
                cand_def.system_prompt = cand.system_prompt
                runner.agent_def = cand_def
                t_score, _ = evaluate_agent(
                    runner=runner,
                    eval_cases=subset,
                    llm=llm,
                    iteration=0,
                    label=f"tournament_{cand.candidate_id}",
                )
                t_res = TournamentCandidateResult(
                    candidate_id=cand.candidate_id,
                    strategy_name=cand.strategy_name,
                    system_prompt=cand.system_prompt,
                    pass_rate=t_score.pass_rate,
                    avg_groundedness=t_score.avg_groundedness,
                    avg_fact_accuracy=t_score.avg_fact_accuracy,
                    refusal_accuracy=t_score.refusal_accuracy,
                    avg_latency_ms=t_score.avg_latency_ms,
                    total_tokens=t_score.total_tokens,
                    eval_subset_size=len(subset),
                )
                tournament_results.append(t_res)
                rank_key = (t_score.pass_rate, t_score.avg_groundedness, t_score.avg_fact_accuracy)
                if rank_key > best_key:
                    best_key = rank_key
                    best_cand = cand
                console.print(
                    f"  Candidate {cand.candidate_id} ({cand.strategy_name}): "
                    f"pass={t_score.pass_rate:.1%}, grounded={t_score.avg_groundedness:.2f}"
                )
            except BudgetExceededError as exc:
                budget_note = f"Tournament stopped early due to budget: {exc}"
                break

        if best_cand is not None:
            base_agent.system_prompt = best_cand.system_prompt
            for tr in tournament_results:
                if tr.candidate_id == best_cand.candidate_id:
                    tr.selected = True

        (out_path / "tournament_results.json").write_text(
            json.dumps([t.model_dump() for t in tournament_results], indent=2),
            encoding="utf-8",
        )

    console.print("[bold cyan][5/6] Evaluating baseline & running Critic-Optimizer loop...[/bold cyan]")
    runner.agent_def = copy.deepcopy(base_agent)
    runner.rebuild_retriever()

    baseline_score, baseline_verdicts = evaluate_agent(
        runner=runner,
        eval_cases=eval_cases,
        llm=llm,
        iteration=0,
        label="baseline",
    )
    console.print(
        f"  Iter 0 (baseline): {baseline_score.passed_cases}/{baseline_score.total_cases} "
        f"({baseline_score.pass_rate:.1%}) | failures={baseline_score.failure_breakdown}"
    )

    try:
        best_agent, scores_history, change_logs, final_verdicts = run_critic_optimizer_loop(
            initial_agent=base_agent,
            initial_score=baseline_score,
            initial_verdicts=baseline_verdicts,
            eval_cases=eval_cases,
            runner=runner,
            llm=llm,
            max_iterations=cfg.max_iterations,
        )
    except BudgetExceededError as exc:
        budget_note = f"Optimization stopped early due to budget: {exc}"
        best_agent = base_agent
        scores_history = [baseline_score]
        change_logs = []
        final_verdicts = baseline_verdicts

    for s in scores_history[1:]:
        console.print(
            f"  Iter {s.iteration}: {s.passed_cases}/{s.total_cases} ({s.pass_rate:.1%}) | failures={s.failure_breakdown}"
        )

    if not budget_note:
        budget_note = (
            f"Completed within budget: {llm.usage.total_tokens} tokens used across "
            f"{llm.usage.calls} LLM calls in {llm.elapsed_seconds():.1f}s."
        )

    console.print("[bold cyan][6/6] Writing final artifacts & honest report...[/bold cyan]")
    (out_path / "agent_definition.json").write_text(best_agent.model_dump_json(indent=2), encoding="utf-8")
    (out_path / "scorecard.json").write_text(
        json.dumps([s.model_dump() for s in scores_history], indent=2),
        encoding="utf-8",
    )
    (out_path / "iteration_logs.json").write_text(
        json.dumps([c.model_dump() for c in change_logs], indent=2),
        encoding="utf-8",
    )
    (out_path / "eval_verdicts_final.json").write_text(
        json.dumps([v.model_dump() for v in final_verdicts], indent=2),
        encoding="utf-8",
    )
    scorecard_md = render_scorecard_markdown(best_agent, scores_history, tournament_results)
    (out_path / "scorecard.md").write_text(scorecard_md, encoding="utf-8")

    report_md = render_honest_report_markdown(
        req=req,
        agent_def=best_agent,
        tournament=tournament_results,
        scores=scores_history,
        change_logs=change_logs,
        final_verdicts=final_verdicts,
        budget_note=budget_note,
    )
    (out_path / "report.md").write_text(report_md, encoding="utf-8")

    console.print(f"[bold green]ForgeAI completed![/bold green] Artifacts written to: {out_path}")
    return PipelineResult(
        blocked_by_groundability=False,
        output_dir=out_path,
        requirements=req,
        agent_def=best_agent,
        eval_cases=eval_cases,
        tournament_results=tournament_results,
        scores=scores_history,
        change_logs=change_logs,
        final_verdicts=final_verdicts,
    )

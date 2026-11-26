"""Command-line interface for ForgeAI."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rich.console import Console
from rich.markdown import Markdown

from forgeai.config import ForgeConfig
from forgeai.ingestion.loader import load_documents_from_dir
from forgeai.llm.client import LLMClient
from forgeai.models import EvalCase
from forgeai.pipeline import run_forge_pipeline
from forgeai.runner.agent_runner import AgentRunner, run_interactive_chat
from forgeai.stages.intake import run_intake_and_groundability
from forgeai.stages.judge import evaluate_agent


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="forgeai", description="ForgeAI: Autonomous Agent Factory")
    sub = parser.add_subparsers(dest="command", required=True)

    # build
    p_build = sub.add_parser("build", help="Run the full ForgeAI pipeline from brief + docs folder.")
    p_build.add_argument("--brief", help="One-paragraph brief text.")
    p_build.add_argument("--brief-file", help="Path to a text file containing the brief.")
    p_build.add_argument("--docs", required=True, help="Path to the folder of documents.")
    p_build.add_argument("--out", required=True, help="Output directory for artifacts.")
    p_build.add_argument("--unattended", action="store_true", help="Run non-interactively without stdin prompts.")
    p_build.add_argument("--no-tournament", action="store_true", help="Skip the multi-candidate prompt tournament.")
    p_build.add_argument("--max-iterations", type=int, default=None, help="Max critic-optimizer iterations (default 3).")
    p_build.add_argument("--token-budget", type=int, default=None, help="Token budget per run.")
    p_build.add_argument("--eval-count", type=int, default=20, help="Target eval cases (>=20).")

    # chat
    p_chat = sub.add_parser("chat", help="Run an interactive or single-shot chat with a produced agent.")
    p_chat.add_argument("--agent", required=True, help="Path to agent_definition.json.")
    p_chat.add_argument("--docs", default=None, help="Optional override path to documents directory.")
    p_chat.add_argument("--once", default=None, help="Run a single question non-interactively and exit.")

    # eval
    p_eval = sub.add_parser("eval", help="Evaluate an agent_definition.json against an eval_set.json.")
    p_eval.add_argument("--agent", required=True, help="Path to agent_definition.json.")
    p_eval.add_argument("--evals", required=True, help="Path to eval_set.json.")
    p_eval.add_argument("--docs", default=None, help="Optional override path to documents directory.")
    p_eval.add_argument("--out", default=None, help="Optional output JSON path for verdicts.")

    # check-groundability
    p_guard = sub.add_parser("check-groundability", help="Run only Stage 1 & 2 intake + groundability guard.")
    p_guard.add_argument("--brief", required=True, help="Brief text.")
    p_guard.add_argument("--docs", required=True, help="Documents folder.")
    p_guard.add_argument("--unattended", action="store_true", help="Non-interactive mode.")

    args = parser.parse_args(argv)
    console = Console()

    if args.command == "build":
        brief = args.brief or ""
        if args.brief_file:
            brief = Path(args.brief_file).read_text(encoding="utf-8").strip()
        if not brief.strip():
            parser.error("Provide --brief or --brief-file.")

        cfg = ForgeConfig()
        if args.max_iterations is not None:
            cfg.max_iterations = max(0, min(args.max_iterations, 3))
        if args.token_budget is not None:
            cfg.token_budget = args.token_budget

        res = run_forge_pipeline(
            brief=brief,
            docs_dir=args.docs,
            output_dir=args.out,
            config=cfg,
            unattended=args.unattended,
            run_tournament=not args.no_tournament,
            eval_target_count=max(20, args.eval_count),
        )
        return 2 if res.blocked_by_groundability else 0

    if args.command == "chat":
        if args.once:
            runner = AgentRunner.from_file(args.agent, docs_dir_override=args.docs)
            turn = runner.ask(args.once)
            console.print(Markdown(turn.answer))
            console.print(
                f"[dim]Sources: {', '.join(turn.retrieved_sources) or 'none'} | "
                f"Tools: {', '.join(turn.tools_called) or 'none'} | {turn.latency_ms:.0f} ms[/dim]"
            )
        else:
            run_interactive_chat(args.agent, docs_dir_override=args.docs)
        return 0

    if args.command == "eval":
        cfg = ForgeConfig()
        llm = LLMClient(cfg)
        runner = AgentRunner.from_file(args.agent, llm=llm, docs_dir_override=args.docs)
        raw_cases = json.loads(Path(args.evals).read_text(encoding="utf-8"))
        cases = [EvalCase.model_validate(c) for c in raw_cases]
        score, verdicts = evaluate_agent(runner, cases, llm, iteration=0, label="manual_eval")
        console.print(
            f"Pass rate: {score.passed_cases}/{score.total_cases} ({score.pass_rate:.1%}) | "
            f"Groundedness: {score.avg_groundedness:.2f} | Fact Acc: {score.avg_fact_accuracy:.2f} | "
            f"Failures: {score.failure_breakdown}"
        )
        if args.out:
            Path(args.out).write_text(
                json.dumps([v.model_dump() for v in verdicts], indent=2),
                encoding="utf-8",
            )
        return 0

    if args.command == "check-groundability":
        cfg = ForgeConfig()
        llm = LLMClient(cfg)
        docs = load_documents_from_dir(args.docs)
        req = run_intake_and_groundability(
            brief=args.brief,
            docs=docs,
            docs_dir=str(Path(args.docs).resolve()),
            llm=llm,
            unattended=args.unattended,
        )
        console.print_json(req.groundability.model_dump_json(indent=2))
        return 2 if req.groundability.overall_status == "UNGROUNDABLE" else 0

    return 1

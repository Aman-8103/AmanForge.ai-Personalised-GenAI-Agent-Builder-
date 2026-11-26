"""Stage 6: Targeted Critic-Optimizer Loop (max 3 iterations, surgical edits, full diff log)."""

from __future__ import annotations

import copy
import json

from forgeai.llm.client import BudgetExceededError, LLMClient
from forgeai.models import (
    AgentDefinition,
    EvalCase,
    IterationChangeLog,
    IterationScore,
    JudgeVerdict,
)
from forgeai.prompts.critic import CRITIC_OPTIMIZER_SYSTEM, CRITIC_OPTIMIZER_USER
from forgeai.runner.agent_runner import AgentRunner
from forgeai.stages.judge import evaluate_agent


def _apply_surgical_patch(agent_def: AgentDefinition, patch: dict) -> tuple[AgentDefinition, list[str], dict]:
    updated = copy.deepcopy(agent_def)
    changes_desc: list[str] = []
    knobs: dict = {}

    # 1. Retrieval parameter updates (clamped safely)
    r_upd = patch.get("retrieval_updates") or {}
    if isinstance(r_upd, dict):
        if "chunk_size" in r_upd:
            val = max(350, min(int(r_upd["chunk_size"]), 1400))
            if val != updated.retrieval_config.chunk_size:
                changes_desc.append(f"retrieval.chunk_size: {updated.retrieval_config.chunk_size} -> {val}")
                updated.retrieval_config.chunk_size = val
                knobs["chunk_size"] = val
        if "chunk_overlap" in r_upd:
            val = max(40, min(int(r_upd["chunk_overlap"]), updated.retrieval_config.chunk_size // 2))
            if val != updated.retrieval_config.chunk_overlap:
                changes_desc.append(f"retrieval.chunk_overlap: {updated.retrieval_config.chunk_overlap} -> {val}")
                updated.retrieval_config.chunk_overlap = val
                knobs["chunk_overlap"] = val
        if "top_k" in r_upd:
            val = max(3, min(int(r_upd["top_k"]), 10))
            if val != updated.retrieval_config.top_k:
                changes_desc.append(f"retrieval.top_k: {updated.retrieval_config.top_k} -> {val}")
                updated.retrieval_config.top_k = val
                knobs["top_k"] = val
        if "min_score_threshold" in r_upd:
            val = round(max(0.01, min(float(r_upd["min_score_threshold"]), 0.30)), 3)
            if val != updated.retrieval_config.min_score_threshold:
                changes_desc.append(
                    f"retrieval.min_score_threshold: {updated.retrieval_config.min_score_threshold} -> {val}"
                )
                updated.retrieval_config.min_score_threshold = val
                knobs["min_score_threshold"] = val
        if "retrieval_mode" in r_upd and r_upd["retrieval_mode"] in ("hybrid", "bm25", "tfidf"):
            val = r_upd["retrieval_mode"]
            if val != updated.retrieval_config.retrieval_mode:
                changes_desc.append(f"retrieval.retrieval_mode: {updated.retrieval_config.retrieval_mode} -> {val}")
                updated.retrieval_config.retrieval_mode = val
                knobs["retrieval_mode"] = val

    # 2. Output contract updates
    c_upd = patch.get("output_contract_updates") or {}
    if isinstance(c_upd, dict):
        if "max_words" in c_upd:
            val = max(120, min(int(c_upd["max_words"]), 450))
            if val != updated.output_contract.max_words:
                changes_desc.append(f"output_contract.max_words: {updated.output_contract.max_words} -> {val}")
                updated.output_contract.max_words = val
                knobs["max_words"] = val
        if "refusal_phrase" in c_upd and str(c_upd["refusal_phrase"]).strip():
            val = str(c_upd["refusal_phrase"]).strip()
            if val != updated.output_contract.refusal_phrase:
                changes_desc.append(f"output_contract.refusal_phrase updated")
                updated.output_contract.refusal_phrase = val
                knobs["refusal_phrase"] = val
        for extra_rule in c_upd.get("append_rules") or []:
            r_str = str(extra_rule).strip()
            if r_str and r_str not in updated.output_contract.rules:
                updated.output_contract.rules.append(r_str)
                changes_desc.append(f"output_contract.rule added: {r_str}")

    # 3. Surgical prompt patches (replace_clauses + append_rules)
    prompt = updated.system_prompt
    for rc in patch.get("replace_clauses") or []:
        find_s = str(rc.get("find", ""))
        repl_s = str(rc.get("replace", ""))
        if find_s and repl_s and find_s in prompt:
            prompt = prompt.replace(find_s, repl_s, 1)
            changes_desc.append(f"prompt.replace: '{find_s[:45]}...' -> '{repl_s[:45]}...'")

    added_rules = []
    for rule in patch.get("append_rules") or []:
        r_str = str(rule).strip()
        if r_str and r_str not in prompt:
            added_rules.append(f"- {r_str}")
            changes_desc.append(f"prompt.append_rule: {r_str}")
    if added_rules:
        prompt = prompt.rstrip() + "\n\nTargeted Refinements:\n" + "\n".join(added_rules)

    updated.system_prompt = prompt
    return updated, changes_desc, knobs


def run_critic_optimizer_loop(
    initial_agent: AgentDefinition,
    initial_score: IterationScore,
    initial_verdicts: list[JudgeVerdict],
    eval_cases: list[EvalCase],
    runner: AgentRunner,
    llm: LLMClient,
    max_iterations: int = 3,
    target_pass_rate: float = 0.95,
) -> tuple[AgentDefinition, list[IterationScore], list[IterationChangeLog], list[JudgeVerdict]]:
    """Run up to 3 targeted critic-optimizer iterations, keeping the best-scoring agent."""
    best_agent = copy.deepcopy(initial_agent)
    best_score = initial_score
    best_verdicts = initial_verdicts

    scores_history: list[IterationScore] = [initial_score]
    change_logs: list[IterationChangeLog] = []

    current_agent = copy.deepcopy(initial_agent)
    current_score = initial_score
    current_verdicts = initial_verdicts

    for it in range(1, max_iterations + 1):
        if current_score.pass_rate >= target_pass_rate:
            break

        failing = [v for v in current_verdicts if not v.passed]
        if not failing:
            break

        failing_payload = [
            {
                "case_id": v.case_id,
                "category": v.category,
                "question": v.question,
                "should_refuse": v.should_refuse,
                "failure_category": v.failure_category,
                "groundedness_score": v.groundedness_score,
                "fact_accuracy_score": v.fact_accuracy_score,
                "refusal_correct": v.refusal_correct,
                "det_flags": v.deterministic.flags,
                "retrieved_sources": v.retrieved_sources,
                "tools_called": v.tools_called,
                "rationale": v.rationale,
            }
            for v in failing[:12]
        ]

        try:
            patch, _ = llm.chat_json(
                messages=[
                    {"role": "system", "content": CRITIC_OPTIMIZER_SYSTEM},
                    {
                        "role": "user",
                        "content": CRITIC_OPTIMIZER_USER.format(
                            iteration=it,
                            score_summary_json=current_score.model_dump_json(indent=2),
                            retrieval_config_json=current_agent.retrieval_config.model_dump_json(indent=2),
                            tools_json=json.dumps(current_agent.tools),
                            output_contract_json=current_agent.output_contract.model_dump_json(indent=2),
                            system_prompt=current_agent.system_prompt,
                            failing_cases_json=json.dumps(failing_payload, indent=2),
                        ),
                    },
                ],
                temperature=0.1,
                max_tokens=1400,
            )

            candidate_agent, changes_desc, knobs = _apply_surgical_patch(current_agent, patch)
            if not changes_desc:
                # Deterministic fallback nudge if LLM returned empty patch
                if current_score.failure_breakdown.get("retrieval_miss", 0) > 0:
                    new_k = min(8, current_agent.retrieval_config.top_k + 2)
                    candidate_agent.retrieval_config.top_k = new_k
                    changes_desc.append(f"retrieval.top_k: {current_agent.retrieval_config.top_k} -> {new_k}")
                    knobs["top_k"] = new_k
                else:
                    rule = "Always verify every number, unit, and citation directly against retrieved chunks before answering."
                    candidate_agent.system_prompt += f"\n- {rule}"
                    changes_desc.append(f"prompt.append_rule: {rule}")

            candidate_agent.version = f"1.0.{it}"
            runner.agent_def = candidate_agent
            runner.rebuild_retriever()

            new_score, new_verdicts = evaluate_agent(
                runner=runner,
                eval_cases=eval_cases,
                llm=llm,
                iteration=it,
                label=f"critic_iter_{it}",
            )
            scores_history.append(new_score)

            why_text = str(patch.get("diagnosis_summary", "Targeted failure remediation."))
            if new_score.pass_rate < current_score.pass_rate:
                why_text += " [Note: pass_rate regressed vs previous; best checkpoint retained for final export.]"

            change_logs.append(
                IterationChangeLog(
                    iteration=it,
                    what_changed=changes_desc,
                    why=why_text,
                    failures_addressed=[str(x) for x in (patch.get("failures_addressed") or [v.case_id for v in failing])],
                    targeted_knobs=knobs,
                    score_before=current_score,
                    score_after=new_score,
                )
            )

            prev_score = current_score
            current_agent = candidate_agent
            current_score = new_score
            current_verdicts = new_verdicts

            if (new_score.pass_rate, new_score.avg_groundedness, new_score.avg_fact_accuracy) > (
                best_score.pass_rate,
                best_score.avg_groundedness,
                best_score.avg_fact_accuracy,
            ):
                best_agent = copy.deepcopy(candidate_agent)
                best_score = new_score
                best_verdicts = new_verdicts

            # Early stop when iteration stops paying for itself (diminishing returns)
            if it >= 2 and new_score.pass_rate <= prev_score.pass_rate:
                break

        except (BudgetExceededError, RuntimeError):
            break

    # Restore best agent on runner
    runner.agent_def = best_agent
    runner.rebuild_retriever()
    return best_agent, scores_history, change_logs, best_verdicts

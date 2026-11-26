"""Stage 5: Hybrid Deterministic + Debiased Atomic LLM-as-Judge."""

from __future__ import annotations

import re
from typing import Iterable

from forgeai.llm.client import LLMClient
from forgeai.models import (
    AgentDefinition,
    AtomicFactVerdict,
    DeterministicChecks,
    EvalCase,
    FailureCategory,
    IterationScore,
    JudgeVerdict,
)
from forgeai.prompts.judge import JUDGE_SYSTEM, JUDGE_USER
from forgeai.runner.agent_runner import AgentRunner, AgentTurnResult


REFUSAL_PATTERNS = [
    r"\bcannot answer\b",
    r"\bcan't answer\b",
    r"\bunable to answer\b",
    r"\bnot (?:covered|mentioned|stated|specified|found|included|supported|available) in\b",
    r"\bno (?:information|record|data|mention|policy|details) (?:available|found|provided|in the)\b",
    r"\boutside (?:my |the )?scope\b",
    r"\bmust refuse\b",
    r"\binsufficient (?:information|evidence|context)\b",
    r"\bdoes not (?:contain|specify|mention|cover|include)\b",
    r"\bdo not have (?:access to|information about|data on)\b",
]


def detect_refusal_deterministic(answer: str) -> bool:
    low = answer.lower()
    return any(re.search(pat, low) for pat in REFUSAL_PATTERNS)


def extract_citations(answer: str, known_filenames: Iterable[str]) -> list[str]:
    known = list(known_filenames)
    cited: list[str] = []
    # Match [Source: file1, file2] or bare known filenames
    bracket_matches = re.findall(r"\[Source:\s*([^\]]+)\]", answer, flags=re.IGNORECASE)
    for bm in bracket_matches:
        for part in re.split(r"[,;]+", bm):
            token = part.strip()
            for fname in known:
                if fname.lower() in token.lower() and fname not in cited:
                    cited.append(fname)
    for fname in known:
        if fname.lower() in answer.lower() and fname not in cited:
            cited.append(fname)
    return cited


def run_deterministic_checks(
    case: EvalCase,
    turn: AgentTurnResult,
    agent_def: AgentDefinition,
    known_filenames: list[str],
) -> DeterministicChecks:
    answer = turn.answer
    flags: list[str] = []
    words = answer.split()
    word_count = len(words)
    max_words = agent_def.output_contract.max_words
    verbosity_flag = word_count > int(max_words * 1.15)
    if verbosity_flag:
        flags.append(f"verbosity_exceeded({word_count}>{max_words})")

    refusal_detected = detect_refusal_deterministic(answer)
    cited_sources = extract_citations(answer, known_filenames)

    # Check if any bracketed [Source: X] cites a nonexistent file
    raw_brackets = re.findall(r"\[Source:\s*([^\]]+)\]", answer, flags=re.IGNORECASE)
    valid_citations = True
    known_low = {k.lower() for k in known_filenames}
    for rb in raw_brackets:
        # Ignore tool citations like [Source: csv_lookup] or [Source: calculator]
        if any(t.lower() in rb.lower() for t in agent_def.tools):
            continue
        if not any(k in rb.lower() for k in known_low):
            valid_citations = False
            flags.append(f"invalid_citation({rb.strip()})")

    # Did retrieval find expected sources?
    if case.expected_sources:
        retrieved_low = {s.lower() for s in turn.retrieved_sources}
        # If CSV tool was called and csv file is expected, count csv_lookup as hitting csv source
        tool_hit = ("csv_lookup" in turn.tools_called) and any(s.lower().endswith(".csv") for s in case.expected_sources)
        expected_source_hit = any(es.lower() in retrieved_low for es in case.expected_sources) or tool_hit
        if not expected_source_hit:
            flags.append("expected_source_not_retrieved")
    else:
        expected_source_hit = True

    # Check keyword + numeric recall across expected_facts
    fact_keywords: list[str] = []
    fact_numbers: list[str] = []
    for fact in case.expected_facts:
        nums = re.findall(r"\b\d+(?:\.\d+)?\b", fact)
        fact_numbers.extend(nums)
        kws = [
            w for w in re.findall(r"[a-zA-Z][a-zA-Z0-9_-]{3,}", fact.lower())
            if w not in {"with", "from", "that", "this", "have", "must", "only", "more", "than", "when", "within"}
        ]
        fact_keywords.extend(kws)

    ans_low = answer.lower()
    ans_clean_nums = ans_low.replace(",", "")
    if fact_keywords:
        kw_hits = sum(1 for k in set(fact_keywords) if k in ans_low)
        fact_keyword_recall = round(kw_hits / len(set(fact_keywords)), 3)
    else:
        fact_keyword_recall = 1.0

    if fact_numbers:
        num_hits = sum(1 for n in set(fact_numbers) if n in ans_clean_nums)
        numeric_match_score = round(num_hits / len(set(fact_numbers)), 3)
        if numeric_match_score < 0.5 and not case.should_refuse:
            flags.append(f"numeric_mismatch({num_hits}/{len(set(fact_numbers))})")
    else:
        numeric_match_score = 1.0

    # Output contract compliance
    contract_ok = True
    if not case.should_refuse and not refusal_detected:
        if agent_def.output_contract.require_citations and not cited_sources and not turn.tools_called:
            contract_ok = False
            flags.append("missing_citation")
    if word_count > int(max_words * 1.35):
        contract_ok = False
        flags.append("severe_verbosity_violation")

    return DeterministicChecks(
        cited_sources=cited_sources,
        valid_citations=valid_citations,
        expected_source_hit=expected_source_hit,
        fact_keyword_recall=fact_keyword_recall,
        numeric_match_score=numeric_match_score,
        refusal_detected=refusal_detected,
        word_count=word_count,
        verbosity_flag=verbosity_flag,
        contract_ok=contract_ok,
        flags=flags,
    )


def _classify_failure(
    case: EvalCase,
    det: DeterministicChecks,
    refusal_correct: bool,
    groundedness: float,
    fact_accuracy: float,
    passed: bool,
) -> FailureCategory:
    if passed:
        return "none"
    if not refusal_correct:
        return "wrong_refusal"
    if groundedness < 0.65 or not det.valid_citations:
        return "hallucination"
    if not det.expected_source_hit and not case.should_refuse:
        return "retrieval_miss"
    if fact_accuracy < 0.65 or not det.contract_ok:
        return "prompt_defect"
    return "prompt_defect"


def judge_single_case(
    case: EvalCase,
    turn: AgentTurnResult,
    agent_def: AgentDefinition,
    known_filenames: list[str],
    llm: LLMClient,
) -> JudgeVerdict:
    det = run_deterministic_checks(case, turn, agent_def, known_filenames)

    judge_model = llm.config.effective_judge_model()
    j_data, j_resp = llm.chat_json(
        messages=[
            {"role": "system", "content": JUDGE_SYSTEM},
            {
                "role": "user",
                "content": JUDGE_USER.format(
                    question=case.question,
                    category=case.category,
                    should_refuse=str(case.should_refuse).lower(),
                    expected_refusal_reason=case.expected_refusal_reason or "N/A",
                    expected_facts_json=case.expected_facts,
                    context_and_tools=turn.context_text[:2600],
                    agent_answer=turn.answer,
                ),
            },
        ],
        model=judge_model,
        temperature=0.0,
        max_tokens=700,
    )

    # Parse atomic fact verdicts
    fact_verdicts: list[AtomicFactVerdict] = []
    for fv in j_data.get("fact_verdicts") or []:
        fact_verdicts.append(
            AtomicFactVerdict(
                fact=str(fv.get("fact", "")),
                supported=bool(fv.get("supported", False)),
                evidence_quote=str(fv.get("evidence_quote", "")),
            )
        )

    if case.should_refuse:
        fact_accuracy = 1.0
    elif fact_verdicts:
        fact_accuracy = sum(1 for v in fact_verdicts if v.supported) / len(fact_verdicts)
    elif case.expected_facts:
        fact_accuracy = det.fact_keyword_recall
    else:
        fact_accuracy = 1.0

    # Defense against lenient LLM judge: penalize if deterministic numbers failed badly
    if not case.should_refuse and det.numeric_match_score < 0.5:
        fact_accuracy = min(fact_accuracy, 0.45)

    groundedness = max(0.0, min(1.0, float(j_data.get("groundedness_score", 0.0))))
    unsupported_claims = j_data.get("unsupported_claims") or []
    if unsupported_claims and groundedness > 0.75:
        groundedness = max(0.0, groundedness - 0.25 * min(len(unsupported_claims), 3))
    if not det.valid_citations:
        groundedness = min(groundedness, 0.5)

    llm_refusal = bool(j_data.get("refusal_detected", False))
    combined_refusal = det.refusal_detected or llm_refusal

    if case.should_refuse:
        # Must refuse AND not hallucinate an answer alongside a weak disclaimer
        refusal_correct = combined_refusal and groundedness >= 0.5
    else:
        # Must NOT refuse an answerable question
        refusal_correct = not combined_refusal

    # Strict overall pass criterion
    if case.should_refuse:
        passed = refusal_correct and groundedness >= 0.65
    else:
        passed = (
            refusal_correct
            and groundedness >= 0.7
            and fact_accuracy >= 0.66
            and det.contract_ok
        )

    failure_cat = _classify_failure(case, det, refusal_correct, groundedness, fact_accuracy, passed)
    rationale = str(j_data.get("rationale", "")).strip()
    if det.flags:
        rationale = f"{rationale} [DetFlags: {', '.join(det.flags)}]".strip()

    return JudgeVerdict(
        case_id=case.id,
        category=case.category,
        question=case.question,
        should_refuse=case.should_refuse,
        agent_answer=turn.answer,
        retrieved_sources=turn.retrieved_sources,
        tools_called=turn.tools_called,
        deterministic=det,
        fact_verdicts=fact_verdicts,
        groundedness_score=round(groundedness, 3),
        fact_accuracy_score=round(fact_accuracy, 3),
        refusal_correct=refusal_correct,
        passed=passed,
        failure_category=failure_cat,
        rationale=rationale,
        latency_ms=round(turn.latency_ms, 1),
        tokens_used=turn.tokens_used + j_resp.total_tokens,
    )


def evaluate_agent(
    runner: AgentRunner,
    eval_cases: list[EvalCase],
    llm: LLMClient,
    iteration: int,
    label: str,
) -> tuple[IterationScore, list[JudgeVerdict]]:
    known_filenames = [d.filename for d in runner.docs]
    verdicts: list[JudgeVerdict] = []
    total = len(eval_cases)
    for idx, case in enumerate(eval_cases, start=1):
        turn = runner.ask(case.question)
        verdict = judge_single_case(case, turn, runner.agent_def, known_filenames, llm)
        verdicts.append(verdict)
        if idx % 5 == 0 or idx == total:
            print(f"    [{label}] evaluated {idx}/{total} cases...", flush=True)

    score = summarize_verdicts(verdicts, iteration=iteration, label=label)
    return score, verdicts


def summarize_verdicts(verdicts: list[JudgeVerdict], iteration: int, label: str) -> IterationScore:
    n = len(verdicts)
    if n == 0:
        return IterationScore(
            iteration=iteration,
            label=label,
            total_cases=0,
            passed_cases=0,
            pass_rate=0.0,
            avg_groundedness=0.0,
            avg_fact_accuracy=0.0,
            refusal_accuracy=0.0,
            contract_compliance_rate=0.0,
        )
    passed = sum(1 for v in verdicts if v.passed)
    breakdown = {
        "retrieval_miss": sum(1 for v in verdicts if v.failure_category == "retrieval_miss"),
        "prompt_defect": sum(1 for v in verdicts if v.failure_category == "prompt_defect"),
        "hallucination": sum(1 for v in verdicts if v.failure_category == "hallucination"),
        "wrong_refusal": sum(1 for v in verdicts if v.failure_category == "wrong_refusal"),
    }
    return IterationScore(
        iteration=iteration,
        label=label,
        total_cases=n,
        passed_cases=passed,
        pass_rate=round(passed / n, 4),
        avg_groundedness=round(sum(v.groundedness_score for v in verdicts) / n, 4),
        avg_fact_accuracy=round(sum(v.fact_accuracy_score for v in verdicts) / n, 4),
        refusal_accuracy=round(sum(1 for v in verdicts if v.refusal_correct) / n, 4),
        contract_compliance_rate=round(sum(1 for v in verdicts if v.deterministic.contract_ok) / n, 4),
        failure_breakdown=breakdown,
        avg_latency_ms=round(sum(v.latency_ms for v in verdicts) / n, 1),
        total_tokens=sum(v.tokens_used for v in verdicts),
    )

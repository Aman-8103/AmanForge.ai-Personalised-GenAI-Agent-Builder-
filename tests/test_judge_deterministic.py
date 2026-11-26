"""Tests for Judge deterministic defenses and failure categorization."""

from forgeai.models import AgentDefinition, EvalCase, OutputContract
from forgeai.runner.agent_runner import AgentTurnResult
from forgeai.stages.judge import (
    _classify_failure,
    detect_refusal_deterministic,
    extract_citations,
    run_deterministic_checks,
)


def test_refusal_and_citation_detection() -> None:
    assert detect_refusal_deterministic("I cannot answer this based on the provided documents.")
    assert not detect_refusal_deterministic("Annual leave is 18 days [Source: leave_policy.pdf].")
    cites = extract_citations("According to [Source: leave_policy.pdf], you get 18 days.", ["leave_policy.pdf", "travel.pdf"])
    assert cites == ["leave_policy.pdf"]


def test_deterministic_checks_catch_numeric_mismatch_and_fake_citation() -> None:
    agent = AgentDefinition(
        agent_id="hr",
        name="HR",
        brief="HR",
        docs_dir=".",
        system_prompt="Be grounded",
        output_contract=OutputContract(max_words=120),
    )
    case = EvalCase(
        id="E01",
        category="answerable",
        question="How many days of annual leave for 0-3 years?",
        expected_sources=["leave_policy.pdf"],
        expected_facts=["18 working days of paid annual leave for 0 to 3 years"],
    )
    turn = AgentTurnResult(
        question=case.question,
        answer="You get 25 days of annual leave [Source: nonexistent_file.pdf].",
        retrieved_sources=["leave_policy.pdf"],
    )
    det = run_deterministic_checks(case, turn, agent, ["leave_policy.pdf"])
    assert det.valid_citations is False
    assert det.numeric_match_score < 0.5
    assert _classify_failure(case, det, refusal_correct=True, groundedness=0.8, fact_accuracy=0.4, passed=False) == "hallucination"


def test_failure_classifier_distinguishes_retrieval_miss_vs_prompt_defect() -> None:
    agent = AgentDefinition(agent_id="hr", name="HR", brief="HR", docs_dir=".", system_prompt="x")
    case = EvalCase(
        id="E02",
        category="answerable",
        question="What is the hotel cap?",
        expected_sources=["travel.pdf"],
        expected_facts=["USD 180/night regional"],
    )
    turn_miss = AgentTurnResult(question=case.question, answer="Not sure.", retrieved_sources=["leave.pdf"])
    det_miss = run_deterministic_checks(case, turn_miss, agent, ["leave.pdf", "travel.pdf"])
    assert _classify_failure(case, det_miss, True, 0.9, 0.0, False) == "retrieval_miss"

    turn_hit = AgentTurnResult(question=case.question, answer="Hotel cap applies [Source: travel.pdf].", retrieved_sources=["travel.pdf"])
    det_hit = run_deterministic_checks(case, turn_hit, agent, ["leave.pdf", "travel.pdf"])
    assert _classify_failure(case, det_hit, True, 0.9, 0.2, False) == "prompt_defect"

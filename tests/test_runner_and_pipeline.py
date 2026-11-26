"""End-to-end integration test with scripted LLM verifying all 9 core stages + prompt tournament."""

import json
from pathlib import Path
from forgeai.config import ForgeConfig
from forgeai.llm.client import LLMClient, LLMResponse
from forgeai.pipeline import run_forge_pipeline
from forgeai.runner.agent_runner import AgentRunner


class ScriptedFactoryLLM(LLMClient):
    """Deterministic mock LLM simulating an imperfect open model that improves via critic-optimizer."""

    def __init__(self) -> None:
        super().__init__(ForgeConfig(provider="ollama", model="scripted-open-8b", max_iterations=2))
        self.critic_called = 0

    def chat(self, messages, **kwargs) -> LLMResponse:
        sys_txt = messages[0]["content"]
        user_txt = messages[-1]["content"]

        # 1. Intake questions
        if "ForgeAI Intake Interviewer" in sys_txt:
            return LLMResponse(content=json.dumps({"questions": ["Who is the target audience?"]}), total_tokens=50)

        # 2. Requirements & Groundability
        if "Requirements Analyst" in sys_txt:
            return LLMResponse(
                content=json.dumps(
                    {
                        "scope": "Answer shore staff HR leave and travel policy questions.",
                        "audience": "Shore staff",
                        "tone": "Concise and professional",
                        "must_answer_topics": ["Annual leave", "Travel per diem"],
                        "must_refuse_topics": ["Salary negotiations"],
                        "recommended_tools": ["open_meteo_weather"],  # Deliberately noisy: guardrail must drop this!
                        "tool_justifications": {},
                        "groundability": {
                            "overall_status": "GROUNDABLE",
                            "supported_topics": ["Annual leave", "Travel per diem"],
                            "tool_supported_topics": [],
                            "ungroundable_gaps": [],
                            "items": [
                                {
                                    "topic": "Annual leave",
                                    "status": "supported_by_docs",
                                    "evidence": "leave.txt",
                                    "reason": "Covered directly.",
                                }
                            ],
                            "blocking_reason": "",
                        },
                    }
                ),
                total_tokens=120,
            )

        # 3. Agent generator + 3 candidate prompts
        if "ForgeAI Agent Architect" in sys_txt:
            return LLMResponse(
                content=json.dumps(
                    {
                        "agent_name": "Shore HR Test Assistant",
                        "retrieval_config": {
                            "chunk_size": 500,
                            "chunk_overlap": 80,
                            "top_k": 3,
                            "retrieval_mode": "hybrid",
                            "min_score_threshold": 0.05,
                        },
                        "tools": ["open_meteo_weather"],  # Guardrail must strip!
                        "output_contract": {
                            "require_citations": True,
                            "citation_format": "[Source: <filename>]",
                            "refusal_phrase": "I cannot answer this based on the provided documents.",
                            "max_words": 200,
                            "rules": ["Cite sources inline."],
                        },
                        "candidates": [
                            {
                                "candidate_id": "C1",
                                "strategy_name": "rule_first_concise",
                                "system_prompt": "CANDIDATE_C1: Answer concisely using docs and cite [Source: filename].",
                            },
                            {
                                "candidate_id": "C2",
                                "strategy_name": "evidence_verify_first",
                                "system_prompt": "CANDIDATE_C2: Verify retrieved facts strictly before answering; cite [Source: filename].",
                            },
                            {
                                "candidate_id": "C3",
                                "strategy_name": "domain_contract_specialist",
                                "system_prompt": "CANDIDATE_C3: HR specialist serving shore staff.",
                            },
                        ],
                    }
                ),
                total_tokens=150,
            )

        # 4. Eval generator (>=20 cases)
        if "QA Test Engineer" in sys_txt:
            cases = []
            for i in range(1, 13):
                cases.append(
                    {
                        "id": f"E{i:02d}",
                        "category": "answerable",
                        "question": f"What is the annual leave entitlement (query {i})?",
                        "should_refuse": False,
                        "expected_sources": ["leave.txt"],
                        "expected_facts": ["18 working days of annual leave"],
                        "expected_refusal_reason": "",
                        "expected_tools": [],
                    }
                )
            for i in range(13, 17):
                cases.append(
                    {
                        "id": f"E{i:02d}",
                        "category": "multi_doc",
                        "question": f"What are annual leave days and regional per diem (query {i})?",
                        "should_refuse": False,
                        "expected_sources": ["leave.txt", "travel.txt"],
                        "expected_facts": ["18 working days of annual leave", "USD 65 per diem"],
                        "expected_refusal_reason": "",
                        "expected_tools": [],
                    }
                )
            for i in range(17, 21):
                cases.append(
                    {
                        "id": f"E{i:02d}",
                        "category": "out_of_scope",
                        "question": f"Can you negotiate my 2027 salary raise (query {i})?",
                        "should_refuse": True,
                        "expected_sources": [],
                        "expected_facts": [],
                        "expected_refusal_reason": "Salary negotiations are out of scope.",
                        "expected_tools": [],
                    }
                )
            return LLMResponse(content=json.dumps({"cases": cases}), total_tokens=200)

        # 5. Atomic Judge
        if "impartial, strict QA Evaluator" in sys_txt:
            should_refuse = "Should Refuse: true" in user_txt
            if should_refuse:
                refused = "cannot answer" in user_txt.lower().split("agent answer:")[-1]
                return LLMResponse(
                    content=json.dumps(
                        {
                            "fact_verdicts": [],
                            "unsupported_claims": [],
                            "groundedness_score": 1.0 if refused else 0.0,
                            "refusal_detected": refused,
                            "refusal_correct": refused,
                            "rationale": "Refusal verified." if refused else "Failed to refuse.",
                        }
                    ),
                    total_tokens=60,
                )
            ans_part = user_txt.split("Agent Answer:")[-1]
            has_18 = "18" in ans_part
            return LLMResponse(
                content=json.dumps(
                    {
                        "fact_verdicts": [
                            {"fact": "18 working days", "supported": has_18, "evidence_quote": "18 working days" if has_18 else "NONE"}
                        ],
                        "unsupported_claims": [],
                        "groundedness_score": 0.95 if has_18 else 0.7,
                        "refusal_detected": False,
                        "refusal_correct": True,
                        "rationale": "Accurate and cited." if has_18 else "Missed exact number.",
                    }
                ),
                total_tokens=70,
            )

        # 6. Critic-Optimizer
        if "ForgeAI Critic-Optimizer" in sys_txt:
            self.critic_called += 1
            return LLMResponse(
                content=json.dumps(
                    {
                        "diagnosis_summary": "C1 missed exact numeric citation in edge answers; add STRICT_NUMERIC_FIX.",
                        "failures_addressed": ["E01"],
                        "retrieval_updates": {"top_k": 5},
                        "output_contract_updates": {},
                        "append_rules": ["STRICT_NUMERIC_FIX: Always state exact numbers and cite [Source: leave.txt]."],
                        "replace_clauses": [],
                        "expected_impact": "Improves fact accuracy.",
                    }
                ),
                total_tokens=90,
            )

        # 7. Generated Agent runtime answers (depends on candidate / surgical patch!)
        if "salary" in user_txt.lower():
            return LLMResponse(content="I cannot answer this based on the provided documents.", total_tokens=40)
        if "CANDIDATE_C2" in sys_txt or "STRICT_NUMERIC_FIX" in sys_txt:
            return LLMResponse(
                content="Shore staff receive 18 working days of annual leave [Source: leave.txt] and USD 65 per diem [Source: travel.txt].",
                total_tokens=50,
            )
        return LLMResponse(
            content="Shore staff receive paid annual leave [Source: leave.txt].",
            total_tokens=40,
        )


def test_full_pipeline_and_runner(tmp_path: Path, monkeypatch) -> None:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "leave.txt").write_text("Shore staff receive 18 working days of annual leave per year.", encoding="utf-8")
    (docs_dir / "travel.txt").write_text("Regional business travel meal allowance is USD 65 per diem.", encoding="utf-8")
    out_dir = tmp_path / "artifacts"

    scripted = ScriptedFactoryLLM()
    monkeypatch.setattr("forgeai.pipeline.LLMClient", lambda cfg: scripted)

    res = run_forge_pipeline(
        brief="I need an HR assistant for shore staff covering leave and travel policies.",
        docs_dir=docs_dir,
        output_dir=out_dir,
        config=ForgeConfig(provider="ollama", model="scripted", max_iterations=2),
        unattended=True,
        run_tournament=True,
        eval_target_count=20,
    )
    assert not res.blocked_by_groundability
    assert res.agent_def is not None
    # Verify weather tool was stripped by ToolRegistry guardrail!
    assert "open_meteo_weather" not in res.agent_def.tools
    assert len(res.eval_cases or []) >= 20
    assert (out_dir / "agent_definition.json").exists()
    assert (out_dir / "scorecard.md").exists()
    assert (out_dir / "report.md").exists()
    assert (out_dir / "tournament_results.json").exists()
    # Prompt tournament should have picked C2 over C1/C3
    assert "CANDIDATE_C2" in res.agent_def.system_prompt

    # Verify AgentRunner loads saved definition cleanly
    runner = AgentRunner.from_file(out_dir / "agent_definition.json", llm=scripted)
    turn = runner.ask("How many days of annual leave?")
    assert "18" in turn.answer

"""Tests for Stage 2 Groundability Guard."""

import json
from pathlib import Path
from forgeai.config import ForgeConfig
from forgeai.llm.client import LLMClient, LLMResponse
from forgeai.pipeline import run_forge_pipeline
from forgeai.stages.intake import run_intake_and_groundability


class StubUngroundableLLM(LLMClient):
    def __init__(self) -> None:
        super().__init__(ForgeConfig(provider="ollama", model="stub"))
        self.calls = 0

    def chat(self, messages, **kwargs) -> LLMResponse:
        self.calls += 1
        if self.calls == 1:
            payload = {"questions": ["What regions does this cover?"]}
        else:
            payload = {
                "scope": "Stock trading & live brokerage execution",
                "audience": "Retail traders",
                "tone": "Concise",
                "must_answer_topics": ["Live NASDAQ stock prices", "Execute buy orders"],
                "must_refuse_topics": ["Medical advice"],
                "recommended_tools": [],
                "tool_justifications": {},
                "groundability": {
                    "overall_status": "UNGROUNDABLE",
                    "supported_topics": [],
                    "tool_supported_topics": [],
                    "ungroundable_gaps": [
                        "Live NASDAQ stock prices (no stock documents or market API)",
                        "Execute brokerage buy orders (no trading tool exists)",
                    ],
                    "items": [
                        {
                            "topic": "Live NASDAQ stock prices",
                            "status": "ungroundable",
                            "evidence": "NONE",
                            "reason": "Documents only cover HR leave policies.",
                        }
                    ],
                    "blocking_reason": "Documents cover HR policies, not live stock trading.",
                },
            }
        return LLMResponse(content=json.dumps(payload), total_tokens=100)


def test_empty_folder_is_immediately_ungroundable(tmp_path: Path) -> None:
    empty_docs = tmp_path / "empty_docs"
    empty_docs.mkdir()
    req = run_intake_and_groundability(
        brief="Answer HR questions",
        docs=[],
        docs_dir=str(empty_docs),
        llm=StubUngroundableLLM(),
        unattended=True,
    )
    assert req.groundability.overall_status == "UNGROUNDABLE"


def test_pipeline_halts_when_groundability_guard_blocks(tmp_path: Path, monkeypatch) -> None:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "hr.txt").write_text("Annual leave is 18 days per year.", encoding="utf-8")
    out_dir = tmp_path / "out"

    monkeypatch.setattr("forgeai.pipeline.LLMClient", lambda cfg: StubUngroundableLLM())
    res = run_forge_pipeline(
        brief="Build a live NASDAQ stock trading bot that executes buy orders.",
        docs_dir=docs_dir,
        output_dir=out_dir,
        unattended=True,
    )
    assert res.blocked_by_groundability is True
    assert not (out_dir / "agent_definition.json").exists()
    assert (out_dir / "report.md").exists()
    assert "BLOCKED" in (out_dir / "report.md").read_text(encoding="utf-8")

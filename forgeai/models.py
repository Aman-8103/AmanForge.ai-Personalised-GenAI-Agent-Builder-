"""Pydantic data models for all ForgeAI artifacts and pipeline stages."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal
from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class DocumentSummary(BaseModel):
    filename: str
    file_type: str
    size_bytes: int
    num_units: int = Field(description="Number of pages (PDF), rows (CSV), or lines (TXT/MD)")
    headers: list[str] = Field(default_factory=list)
    preview: str
    key_topics: list[str] = Field(default_factory=list)


class ClarifyingQA(BaseModel):
    question: str
    answer: str


class GroundabilityItem(BaseModel):
    topic: str
    status: Literal["supported_by_docs", "supported_by_tool", "ungroundable"]
    evidence: str = ""
    reason: str = ""


class GroundabilityReport(BaseModel):
    overall_status: Literal["GROUNDABLE", "PARTIALLY_GROUNDABLE", "UNGROUNDABLE"]
    supported_topics: list[str] = Field(default_factory=list)
    tool_supported_topics: list[str] = Field(default_factory=list)
    ungroundable_gaps: list[str] = Field(default_factory=list)
    items: list[GroundabilityItem] = Field(default_factory=list)
    blocking_reason: str = ""


class RequirementsDoc(BaseModel):
    brief: str
    created_at: str = Field(default_factory=utc_now_iso)
    clarifying_qa: list[ClarifyingQA] = Field(default_factory=list)
    scope: str
    audience: str
    tone: str
    must_answer_topics: list[str] = Field(default_factory=list)
    must_refuse_topics: list[str] = Field(default_factory=list)
    recommended_tools: list[str] = Field(default_factory=list)
    tool_justifications: dict[str, str] = Field(default_factory=dict)
    groundability: GroundabilityReport
    document_inventory: list[DocumentSummary] = Field(default_factory=list)


class RetrievalConfig(BaseModel):
    chunk_size: int = 700
    chunk_overlap: int = 120
    top_k: int = 5
    retrieval_mode: Literal["hybrid", "bm25", "tfidf"] = "hybrid"
    min_score_threshold: float = 0.08
    bm25_weight: float = 0.55
    tfidf_weight: float = 0.45


class OutputContract(BaseModel):
    format: Literal["grounded_markdown"] = "grounded_markdown"
    require_citations: bool = True
    citation_format: str = "[Source: <filename>]"
    refusal_phrase: str = "I cannot answer this based on the provided documents and tools."
    max_words: int = 250
    allow_speculation: bool = False
    rules: list[str] = Field(default_factory=list)


class AgentDefinition(BaseModel):
    agent_id: str
    name: str
    version: str = "1.0.0"
    created_at: str = Field(default_factory=utc_now_iso)
    brief: str
    docs_dir: str
    system_prompt: str
    retrieval_config: RetrievalConfig = Field(default_factory=RetrievalConfig)
    tools: list[str] = Field(default_factory=list)
    output_contract: OutputContract = Field(default_factory=OutputContract)
    must_refuse_topics: list[str] = Field(default_factory=list)
    ungroundable_gaps_flagged: list[str] = Field(default_factory=list)
    notes: str = ""


EvalCategory = Literal["answerable", "multi_doc", "out_of_scope", "edge_case", "tool_use"]
FailureCategory = Literal["none", "retrieval_miss", "prompt_defect", "hallucination", "wrong_refusal"]


class EvalCase(BaseModel):
    id: str
    category: EvalCategory
    question: str
    should_refuse: bool = False
    expected_sources: list[str] = Field(default_factory=list)
    expected_facts: list[str] = Field(default_factory=list)
    expected_refusal_reason: str = ""
    expected_tools: list[str] = Field(default_factory=list)
    grounding_verified: bool = True
    verification_note: str = ""


class DeterministicChecks(BaseModel):
    cited_sources: list[str] = Field(default_factory=list)
    valid_citations: bool = True
    expected_source_hit: bool = True
    fact_keyword_recall: float = 1.0
    numeric_match_score: float = 1.0
    refusal_detected: bool = False
    word_count: int = 0
    verbosity_flag: bool = False
    contract_ok: bool = True
    flags: list[str] = Field(default_factory=list)


class AtomicFactVerdict(BaseModel):
    fact: str
    supported: bool
    evidence_quote: str = ""


class JudgeVerdict(BaseModel):
    case_id: str
    category: EvalCategory
    question: str
    should_refuse: bool
    agent_answer: str
    retrieved_sources: list[str] = Field(default_factory=list)
    tools_called: list[str] = Field(default_factory=list)
    deterministic: DeterministicChecks
    fact_verdicts: list[AtomicFactVerdict] = Field(default_factory=list)
    groundedness_score: float = 0.0
    fact_accuracy_score: float = 0.0
    refusal_correct: bool = False
    passed: bool = False
    failure_category: FailureCategory = "none"
    rationale: str = ""
    latency_ms: float = 0.0
    tokens_used: int = 0


class IterationScore(BaseModel):
    iteration: int
    label: str
    total_cases: int
    passed_cases: int
    pass_rate: float
    avg_groundedness: float
    avg_fact_accuracy: float
    refusal_accuracy: float
    contract_compliance_rate: float
    failure_breakdown: dict[str, int] = Field(default_factory=dict)
    avg_latency_ms: float = 0.0
    total_tokens: int = 0


class IterationChangeLog(BaseModel):
    iteration: int
    what_changed: list[str] = Field(default_factory=list)
    why: str
    failures_addressed: list[str] = Field(default_factory=list)
    targeted_knobs: dict[str, Any] = Field(default_factory=dict)
    score_before: IterationScore
    score_after: IterationScore


class TournamentCandidateResult(BaseModel):
    candidate_id: str
    strategy_name: str
    system_prompt: str
    pass_rate: float
    avg_groundedness: float
    avg_fact_accuracy: float
    refusal_accuracy: float
    avg_latency_ms: float
    total_tokens: int
    eval_subset_size: int
    selected: bool = False

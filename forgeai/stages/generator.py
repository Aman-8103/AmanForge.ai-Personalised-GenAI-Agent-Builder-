"""Stage 3: Declarative Agent Generator + Candidate System Prompt Tournament builder."""

from __future__ import annotations

import re
from dataclasses import dataclass

from forgeai.ingestion.loader import LoadedDocument
from forgeai.llm.client import LLMClient
from forgeai.models import AgentDefinition, OutputContract, RequirementsDoc, RetrievalConfig
from forgeai.prompts.generator import AGENT_GENERATOR_SYSTEM, AGENT_GENERATOR_USER
from forgeai.stages.intake import format_inventory_for_prompt
from forgeai.tools.registry import ToolRegistry


@dataclass
class CandidatePrompt:
    candidate_id: str
    strategy_name: str
    system_prompt: str


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", text.lower()).strip("_")
    return slug[:40] or "forgeai_agent"


def _fallback_candidates(req: RequirementsDoc, tools: list[str], refusal_phrase: str) -> list[CandidatePrompt]:
    refuse_list = "; ".join(req.must_refuse_topics) if req.must_refuse_topics else "anything outside the documents"
    tool_line = f"Enabled tools: {', '.join(tools)}." if tools else "No external tools enabled."
    c1 = (
        f"You are an assistant for {req.audience}. Scope: {req.scope}. Tone: {req.tone}.\n"
        f"Rules:\n"
        f"1. Answer ONLY using facts explicitly found in the retrieved documents or tool outputs.\n"
        f"2. Cite filenames inline as [Source: filename] for every factual statement.\n"
        f"3. {tool_line}\n"
        f"4. Refuse these topics or any unsupported request using '{refusal_phrase}': {refuse_list}."
    )
    c2 = (
        f"Role: Grounded specialist serving {req.audience} ({req.tone}). Scope: {req.scope}.\n"
        f"Process before replying:\n"
        f"- Inspect retrieved chunks and verify exact figures, conditions, and filenames.\n"
        f"- {tool_line}\n"
        f"- If any part of the user question is not supported by the context or falls under ({refuse_list}), "
        f"do NOT guess—reply with: '{refusal_phrase}'.\n"
        f"- Keep answers concise and include [Source: filename] citations."
    )
    return [
        CandidatePrompt("C1", "rule_first_concise", c1),
        CandidatePrompt("C2", "evidence_verify_first", c2),
    ]


def generate_agent_candidates(
    req: RequirementsDoc,
    docs: list[LoadedDocument],
    docs_dir: str,
    llm: LLMClient,
) -> tuple[AgentDefinition, list[CandidatePrompt]]:
    """Generate a declarative AgentDefinition plus 2-3 candidate system prompts for the tournament."""
    has_csv = any(d.file_type == "csv" for d in docs)
    inventory_text = format_inventory_for_prompt(docs, preview_chars=900)
    req_json = req.model_dump_json(indent=2, exclude={"document_inventory"})

    gen_data, _ = llm.chat_json(
        messages=[
            {"role": "system", "content": AGENT_GENERATOR_SYSTEM},
            {
                "role": "user",
                "content": AGENT_GENERATOR_USER.format(
                    requirements_json=req_json,
                    inventory_summary=inventory_text,
                    tool_descriptions=ToolRegistry.describe_for_prompt(),
                ),
            },
        ],
        temperature=0.2,
        max_tokens=2200,
    )

    # Validate RetrievalConfig cleanly within safe bounds
    r_raw = gen_data.get("retrieval_config") or {}
    chunk_size = max(350, min(int(r_raw.get("chunk_size", 650)), 1400))
    chunk_overlap = max(40, min(int(r_raw.get("chunk_overlap", 120)), chunk_size // 2))
    top_k = max(3, min(int(r_raw.get("top_k", 5)), 10))
    mode = r_raw.get("retrieval_mode", "hybrid")
    if mode not in ("hybrid", "bm25", "tfidf"):
        mode = "hybrid"
    min_score = max(0.02, min(float(r_raw.get("min_score_threshold", 0.07)), 0.30))

    retrieval_cfg = RetrievalConfig(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        top_k=top_k,
        retrieval_mode=mode,
        min_score_threshold=min_score,
    )

    # Enforce strict tool selection hygiene
    registry = ToolRegistry(docs_dir)
    proposed_tools = [str(t) for t in (gen_data.get("tools") or req.recommended_tools)]
    validated_tools, rejected_notes = registry.validate_selection(
        candidate_tools=proposed_tools,
        has_csv_docs=has_csv,
        brief=req.brief,
        must_answer_topics=req.must_answer_topics,
    )

    c_raw = gen_data.get("output_contract") or {}
    output_contract = OutputContract(
        require_citations=bool(c_raw.get("require_citations", True)),
        citation_format=str(c_raw.get("citation_format", "[Source: <filename>]")),
        refusal_phrase=str(
            c_raw.get("refusal_phrase", "I cannot answer this based on the provided documents and tools.")
        ),
        max_words=max(100, min(int(c_raw.get("max_words", 230)), 450)),
        allow_speculation=False,
        rules=[str(r) for r in (c_raw.get("rules") or [])][:6],
    )

    candidates: list[CandidatePrompt] = []
    for idx, item in enumerate(gen_data.get("candidates") or [], start=1):
        prompt_text = str(item.get("system_prompt", "")).strip()
        if len(prompt_text) >= 40:
            candidates.append(
                CandidatePrompt(
                    candidate_id=str(item.get("candidate_id", f"C{idx}")),
                    strategy_name=str(item.get("strategy_name", f"candidate_{idx}")),
                    system_prompt=prompt_text,
                )
            )
    if len(candidates) < 2:
        candidates = _fallback_candidates(req, validated_tools, output_contract.refusal_phrase)

    agent_name = str(gen_data.get("agent_name", "ForgeAI Domain Assistant")).strip()
    base_def = AgentDefinition(
        agent_id=_slugify(agent_name),
        name=agent_name,
        brief=req.brief,
        docs_dir=docs_dir,
        system_prompt=candidates[0].system_prompt,
        retrieval_config=retrieval_cfg,
        tools=validated_tools,
        output_contract=output_contract,
        must_refuse_topics=req.must_refuse_topics,
        ungroundable_gaps_flagged=req.groundability.ungroundable_gaps,
        notes="; ".join(rejected_notes) if rejected_notes else "Tool selection validated cleanly.",
    )
    return base_def, candidates[:3]

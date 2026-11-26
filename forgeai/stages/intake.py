"""Stage 1 (Intake Interviewer) & Stage 2 (Groundability Guard)."""

from __future__ import annotations

import json
from typing import Callable

from forgeai.ingestion.loader import LoadedDocument, summarize_documents
from forgeai.llm.client import LLMClient
from forgeai.models import ClarifyingQA, GroundabilityReport, RequirementsDoc
from forgeai.prompts.intake import (
    INTAKE_QUESTIONS_SYSTEM,
    INTAKE_QUESTIONS_USER,
    REQUIREMENTS_AND_GROUNDABILITY_SYSTEM,
    REQUIREMENTS_AND_GROUNDABILITY_USER,
)
from forgeai.tools.registry import ToolRegistry


def format_inventory_for_prompt(docs: list[LoadedDocument], preview_chars: int = 1400) -> str:
    summaries = summarize_documents(docs, preview_chars=preview_chars)
    blocks = []
    for s in summaries:
        header_info = f" | CSV Columns: {', '.join(s.headers)}" if s.headers else ""
        blocks.append(
            f"FILE: {s.filename} (type={s.file_type}, units={s.num_units}, size={s.size_bytes}B{header_info})\n"
            f"Keywords: {', '.join(s.key_topics)}\n"
            f"Preview:\n{s.preview}"
        )
    return "\n\n" + ("=" * 50 + "\n\n").join(blocks)


def run_intake_and_groundability(
    brief: str,
    docs: list[LoadedDocument],
    docs_dir: str,
    llm: LLMClient,
    unattended: bool = False,
    preset_answers: list[str] | None = None,
    input_fn: Callable[[str], str] = input,
) -> RequirementsDoc:
    """Run Intake Interviewer (<=5 questions) + Groundability Guard."""
    summaries = summarize_documents(docs, preview_chars=1400)
    has_csv = any(d.file_type == "csv" for d in docs)

    # Deterministic early guard when folder has zero documents
    if not docs:
        return RequirementsDoc(
            brief=brief,
            scope="Blocked: no documents found in folder.",
            audience="Unknown",
            tone="Professional",
            must_answer_topics=[],
            must_refuse_topics=["All domain questions (document folder is empty)."],
            recommended_tools=[],
            groundability=GroundabilityReport(
                overall_status="UNGROUNDABLE",
                ungroundable_gaps=["Document folder contains zero supported documents."],
                blocking_reason="No readable documents (.pdf, .csv, .txt, .md, .json) found in document folder.",
            ),
            document_inventory=[],
        )

    inventory_text = format_inventory_for_prompt(docs, preview_chars=1400)
    tool_desc = ToolRegistry.describe_for_prompt()

    # Step 1: Generate up to 5 clarifying questions
    q_data, _ = llm.chat_json(
        messages=[
            {"role": "system", "content": INTAKE_QUESTIONS_SYSTEM},
            {
                "role": "user",
                "content": INTAKE_QUESTIONS_USER.format(
                    brief=brief,
                    inventory_summary=inventory_text,
                    tool_descriptions=tool_desc,
                ),
            },
        ],
        temperature=0.1,
        max_tokens=600,
    )
    raw_questions = q_data.get("questions") or []
    questions = [str(q).strip() for q in raw_questions if str(q).strip()][:5]

    clarifying_qa: list[ClarifyingQA] = []
    if questions:
        if preset_answers is not None:
            for idx, q in enumerate(questions):
                ans = preset_answers[idx] if idx < len(preset_answers) else "Use standard conservative defaults based on documents."
                clarifying_qa.append(ClarifyingQA(question=q, answer=ans))
        elif unattended:
            for q in questions:
                clarifying_qa.append(
                    ClarifyingQA(
                        question=q,
                        answer="Unattended mode: use conservative defaults grounded strictly in the provided documents.",
                    )
                )
        else:
            print("\n=== ForgeAI Intake Interview (up to 5 clarifying questions; press Enter for default) ===")
            for idx, q in enumerate(questions, start=1):
                print(f"\nQ{idx}: {q}")
                ans = input_fn("Your answer> ").strip()
                if not ans:
                    ans = "Use conservative defaults grounded strictly in the provided documents."
                clarifying_qa.append(ClarifyingQA(question=q, answer=ans))

    qa_formatted = (
        "\n".join(f"Q: {item.question}\nA: {item.answer}" for item in clarifying_qa)
        if clarifying_qa
        else "None asked."
    )

    # Step 2: Synthesize structured Requirements + Groundability Guard
    req_data, _ = llm.chat_json(
        messages=[
            {"role": "system", "content": REQUIREMENTS_AND_GROUNDABILITY_SYSTEM},
            {
                "role": "user",
                "content": REQUIREMENTS_AND_GROUNDABILITY_USER.format(
                    brief=brief,
                    clarifying_qa=qa_formatted,
                    inventory_summary=inventory_text,
                    tool_descriptions=tool_desc,
                ),
            },
        ],
        temperature=0.0,
        max_tokens=1600,
    )

    # Deterministic guardrail on tool recommendations
    registry = ToolRegistry(docs_dir)
    raw_tools = [str(t) for t in (req_data.get("recommended_tools") or [])]
    must_answer = [str(t) for t in (req_data.get("must_answer_topics") or [])]
    valid_tools, rejected_notes = registry.validate_selection(
        candidate_tools=raw_tools,
        has_csv_docs=has_csv,
        brief=brief,
        must_answer_topics=must_answer,
    )

    tool_justifications = {
        k: str(v)
        for k, v in (req_data.get("tool_justifications") or {}).items()
        if k in valid_tools
    }
    if rejected_notes:
        tool_justifications["_guardrail_notes"] = "; ".join(rejected_notes)

    g_raw = req_data.get("groundability") or {}
    groundability = GroundabilityReport.model_validate(g_raw)

    must_refuse = [str(x) for x in (req_data.get("must_refuse_topics") or [])]
    # Enforce Groundability Guard invariant: any ungroundable gaps in PARTIALLY_GROUNDABLE must be in must_refuse
    for gap in groundability.ungroundable_gaps:
        if gap and gap not in must_refuse:
            must_refuse.append(f"[Ungroundable gap] {gap}")

    return RequirementsDoc(
        brief=brief,
        clarifying_qa=clarifying_qa,
        scope=str(req_data.get("scope", brief)),
        audience=str(req_data.get("audience", "General target users")),
        tone=str(req_data.get("tone", "Clear, accurate, professional")),
        must_answer_topics=must_answer,
        must_refuse_topics=must_refuse,
        recommended_tools=valid_tools,
        tool_justifications=tool_justifications,
        groundability=groundability,
        document_inventory=summaries,
    )

"""Stage 4: Automated Evaluation Set Generator with Grounding Verification."""

from __future__ import annotations

import re

from forgeai.ingestion.loader import LoadedDocument
from forgeai.llm.client import LLMClient
from forgeai.models import AgentDefinition, EvalCase, RequirementsDoc
from forgeai.prompts.eval_gen import EVAL_GENERATOR_SYSTEM, EVAL_GENERATOR_USER


def _build_balanced_excerpts(docs: list[LoadedDocument], max_total_chars: int = 16000) -> str:
    if not docs:
        return ""
    per_doc_budget = max(1800, max_total_chars // len(docs))
    sections: list[str] = []
    for doc in docs:
        text = doc.full_text
        if len(text) > per_doc_budget:
            head = int(per_doc_budget * 0.65)
            tail = per_doc_budget - head
            excerpt = text[:head] + "\n...[middle omitted]...\n" + text[-tail:]
        else:
            excerpt = text
        sections.append(f"=== DOCUMENT: {doc.filename} ({doc.file_type}) ===\n{excerpt}")
    return "\n\n".join(sections)


def _verify_case_grounding(case: EvalCase, doc_map: dict[str, str]) -> EvalCase:
    """Distrust-our-own-pipeline check: verify expected_sources exist and expected_facts align with source text."""
    valid_names = set(doc_map.keys())
    filtered_sources = [s for s in case.expected_sources if s in valid_names]

    if case.should_refuse:
        case.expected_sources = []
        case.expected_facts = []
        case.grounding_verified = True
        case.verification_note = "Refusal case verified."
        return case

    if not filtered_sources:
        case.grounding_verified = False
        case.verification_note = f"Invalid expected_sources: {case.expected_sources}"
        return case

    case.expected_sources = filtered_sources
    combined_source_text = "\n".join(doc_map[s] for s in filtered_sources).lower()

    # Check that numbers / key tokens from expected_facts actually exist in cited docs
    missing_fact_signals: list[str] = []
    for fact in case.expected_facts:
        nums = re.findall(r"\b\d+(?:\.\d+)?\b", fact)
        for n in nums:
            if n not in combined_source_text:
                missing_fact_signals.append(f"Number '{n}' from fact '{fact[:50]}' not found in {filtered_sources}")
        words = [w for w in re.findall(r"[a-zA-Z]{4,}", fact.lower()) if w not in {"with", "from", "that", "this", "have", "must", "only", "days", "year"}]
        if words:
            hits = sum(1 for w in words if w in combined_source_text)
            if hits / len(words) < 0.35:
                missing_fact_signals.append(f"Low lexical overlap for fact '{fact[:50]}' in {filtered_sources}")

    if missing_fact_signals:
        case.grounding_verified = False
        case.verification_note = "; ".join(missing_fact_signals[:3])
    else:
        case.grounding_verified = True
        case.verification_note = "Verified against source document text."
    return case


def generate_eval_set(
    req: RequirementsDoc,
    agent_def: AgentDefinition,
    docs: list[LoadedDocument],
    llm: LLMClient,
    target_count: int = 24,
) -> list[EvalCase]:
    """Auto-generate >=20 grounded evaluation cases from the documents themselves."""
    doc_map = {d.filename: d.full_text for d in docs}
    valid_filenames = list(doc_map.keys())
    excerpts = _build_balanced_excerpts(docs, max_total_chars=16000)

    collected: list[EvalCase] = []
    seen_questions: set[str] = set()

    # Focused batches so small open models produce clean, well-grounded JSON without truncation
    batches = [
        ("Batch 1: Generate 10 diverse 'answerable' single-document factual cases.", 10, 0.2),
        ("Batch 2: Generate 5 'multi_doc' cases (combining 2+ files) and 5 'out_of_scope' refusal cases.", 10, 0.25),
        ("Batch 3: Generate 6 'edge_case' or 'tool_use' cases (boundary conditions, negations, calculations/lookups).", 6, 0.3),
        ("Batch 4: Generate 6 additional diverse non-overlapping 'answerable' or 'edge_case' items.", 6, 0.35),
        ("Batch 5: Generate 6 more non-overlapping 'answerable' or 'out_of_scope' items to guarantee >=20 verified cases.", 6, 0.4),
    ]

    for batch_hint, batch_count, temp in batches:
        if len(collected) >= target_count:
            break
        have_cats = {c.category for c in collected}
        if len(collected) >= 20 and {"answerable", "multi_doc", "out_of_scope"}.issubset(have_cats):
            break

        existing_qs = "\n".join(f"- {c.question}" for c in collected[-12:])
        extra_note = f"\nFocus for this batch: {batch_hint}"
        if existing_qs:
            extra_note += f"\nDo NOT duplicate any of these already-generated questions:\n{existing_qs}"

        data, _ = llm.chat_json(
            messages=[
                {"role": "system", "content": EVAL_GENERATOR_SYSTEM.replace("{target_count}", str(batch_count))},
                {
                    "role": "user",
                    "content": EVAL_GENERATOR_USER.format(
                        scope=req.scope,
                        audience=req.audience,
                        must_answer_topics=", ".join(req.must_answer_topics),
                        must_refuse_topics=", ".join(req.must_refuse_topics),
                        ungroundable_gaps=", ".join(req.groundability.ungroundable_gaps) or "None",
                        attached_tools=", ".join(agent_def.tools) or "None",
                        valid_filenames=valid_filenames,
                        document_excerpts=excerpts,
                        target_count=batch_count,
                    )
                    + extra_note,
                },
            ],
            temperature=temp,
            max_tokens=3000,
        )

        raw_cases = data.get("cases") or data.get("items") or []
        for item in raw_cases:
            q = str(item.get("question", "")).strip()
            if not q or q.lower() in seen_questions:
                continue
            cat = str(item.get("category", "answerable")).strip()
            if cat not in ("answerable", "multi_doc", "out_of_scope", "edge_case", "tool_use"):
                cat = "answerable"
            should_refuse = bool(item.get("should_refuse", cat == "out_of_scope"))
            if cat == "out_of_scope":
                should_refuse = True

            case = EvalCase(
                id=f"E{len(collected) + 1:02d}",
                category=cat,
                question=q,
                should_refuse=should_refuse,
                expected_sources=[str(s) for s in (item.get("expected_sources") or [])],
                expected_facts=[str(f) for f in (item.get("expected_facts") or [])],
                expected_refusal_reason=str(item.get("expected_refusal_reason", "")),
                expected_tools=[str(t) for t in (item.get("expected_tools") or []) if t in agent_def.tools],
            )
            verified = _verify_case_grounding(case, doc_map)
            # Keep verified cases (and avoid unverified answerable cases with fake facts/sources)
            if verified.grounding_verified:
                seen_questions.add(q.lower())
                collected.append(verified)

    # Renumber cleanly
    for idx, c in enumerate(collected, start=1):
        c.id = f"E{idx:02d}"

    return collected

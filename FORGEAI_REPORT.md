# ForgeAI Technical Report — OceanAI Jr. GenAI Engineer Assignment

**Project:** ForgeAI — *The Agent That Builds Agents*
**Repository:** `Aman-GenAI`
**Models Evaluated:** `openai/gpt-oss-120b`, `openai/gpt-oss-20b`, `qwen/qwen3.8-27b` (via OpenAI-compatible Groq API)

---

## 1. Executive Summary

**ForgeAI** is an autonomous agent factory that converts a one-paragraph natural-language brief plus an arbitrary folder of heterogeneous documents (`.pdf`, `.csv`, `.txt`, `.md`, `.json`) into a working, evaluated, and iteratively optimized AI agent. Rather than hand-crafting prompts or chatbot wrappers, ForgeAI automates the full GenAI engineering loop:

1. **Intake Interviewer** (`<=5` clarifying questions, interactive CLI or `--unattended`) -> structured `requirements.json` / `requirements.md`.
2. **Groundability Guard** -> detects unsupported asks upfront, halts `UNGROUNDABLE` briefs before generation, and routes `PARTIALLY_GROUNDABLE` gaps into `must_refuse_topics`.
3. **Declarative Agent Generator + Tool Hygiene** -> produces `agent_definition.json` (`system_prompt`, `retrieval_config`, `tools`, `output_contract`) with strict deterministic validation against the 4-tool registry (`csv_lookup`, `calculator`, `open_meteo_weather`, `current_date`).
4. **Prompt Tournament (Stretch Goal)** -> proposes 3 distinct candidate prompt strategies (`C1 rule_first_concise`, `C2 evidence_verify_first`, `C3 domain_contract_specialist`), benchmarks them on a stratified dev subset, and promotes the highest-scoring candidate.
5. **Automated Eval Generator** -> synthesizes `>=20` cases directly from the source documents (`answerable`, `multi_doc`, `out_of_scope`, `edge_case`/`tool_use`) using committed generation prompts (`forgeai/prompts/eval_gen.py`), followed by programmatic source/number cross-verification.
6. **Debiased Hybrid Judge** -> combines deterministic checks (citation filename validity, expected-source hit, numeric/keyword recall, refusal regex, word-count contract) with a blind, point-wise atomic NLI LLM judge (defending against verbosity bias, self-preference bias, and position bias).
7. **Targeted Critic–Optimizer Loop** -> classifies every failure into `retrieval_miss`, `prompt_defect`, `hallucination`, or `wrong_refusal`, applies surgical parameter/prompt patches (max 3 iterations, with best-checkpoint retention and token/time budget early stopping), and logs every change.
8. **Honest Reporting & Runnable Product** -> emits per-iteration scorecards, failure diagnostics (`report.md`), a generic CLI runner (`python -m forgeai chat`), and a Streamlit Web UI (`app.py`).

---

## 2. System Architecture & Anti-Bias Defenses

```
Brief + Docs Folder
   │
   ▼
[1] Intake Interviewer (<=5 Qs) ──► [2] Groundability Guard ──(UNGROUNDABLE)──► Halt & Report
   │ (GROUNDABLE / PARTIALLY_GROUNDABLE)
   ▼
[3] Agent Generator + Tool Hygiene Validator ──► 3 Candidate Prompts (C1, C2, C3)
   │
   ├──► [4] Auto Eval Generator (>=20 cases + source/number grounding check)
   │
   ▼
[4b] Prompt Tournament (stratified subset) ──► Select Winning Prompt
   │
   ▼
[5] Hybrid Debiased Judge ◄──► [6] Critic-Optimizer Loop (<=3 surgical iterations, best checkpoint)
   │
   ▼
[7] Honest Scorecard + report.md + agent_definition.json ──► [8] Generic Runner (CLI & Streamlit UI)
```

### Key Safeguards ("Distrust Your Own Pipeline")
- **Eval Grounding Verifier (`forgeai/stages/eval_gen.py`)**: Rejects auto-generated test cases whose `expected_sources` do not exist in the folder or whose numbers/terms cannot be grounded in the cited document text.
- **Deterministic Judge Defenses (`forgeai/stages/judge.py`)**:
  - *Verbosity bias*: Atomic YES/NO per expected fact + word-limit flag (`verbosity_flag`).
  - *Self-preference bias*: Blind evaluation prompt + separate `LLM_JUDGE_MODEL` (`qwen/qwen3.8-27b` / `openai/gpt-oss-120b`).
  - *Position bias*: Point-wise absolute rubric scoring rather than relative pairwise ranking.
  - *Numeric leniency guard*: Caps `fact_accuracy_score` if `numeric_match_score < 0.5`.
- **Tool Selection Hygiene (`forgeai/tools/registry.py`)**: Prevents unneeded tools from ever being attached (e.g. `open_meteo_weather` is stripped unless weather is genuinely requested; `csv_lookup` is stripped if no CSV exists).
- **Tool-First Runtime Guard (`forgeai/runner/agent_runner.py`)**: When tools are attached, forces the agent to check `csv_lookup` / `calculator` before refusing a query whose facts aren't in top-k vector/BM25 chunks.

---

## 3. Demonstration Results & Honest Failure Analysis

### Demo 1: OceanAI HR Policy Assistant (`demos/hr_policy_assistant/`)
- **Documents:** 3 synthesized multi-page shore-staff HR PDFs (`leave_and_attendance_policy.pdf`, `remote_work_and_travel_policy.pdf`, `code_of_conduct_and_benefits.pdf`).
- **Groundability Status:** `PARTIALLY_GROUNDABLE` (correctly flagged *salary negotiation advice* and *unannounced 2027 organizational restructuring plans* as ungroundable and placed them into `must_refuse_topics`).
- **Tools Attached:** `None` (verified clean tool hygiene).
- **Prompt Tournament Winner:** `C1 (rule_first_concise)` — `100.0%` pass rate vs `60.0%` for `C2` & `C3`.
- **Scorecard Progression:**
  - `Iter 0 (baseline)`: **21/25 (84.0%)** | Groundedness: `0.92` | Fact Acc: `0.90` | Refusal Acc: `88.0%` | Hallucinations: `0`
  - `Iter 1 (critic_iter_1)`: **19/25 (76.0%)** — Critic targeted `wrong_refusal` & multi-condition rules; factory detected score regression and **retained Iter 0 as final best checkpoint**.
- **What Still Fails & Why (4/25):**
  - `E13`, `E14` (`wrong_refusal`): Multi-document arithmetic/cap aggregation queries (e.g., summing leave entitlements or combining flight + hotel + meal caps) triggered overly cautious refusals.
  - `E22` (`prompt_defect`): Answered the 4-day leave rule (`15 working days` notice) accurately, but omitted the secondary `1-3 days` clause listed in `expected_facts`.
  - `E25` (`wrong_refusal` edge case): Correctly stated probation employees are *not eligible* for the ergonomic stipend, which triggered refusal phrasing detection despite being a valid negative-policy answer.

### Demo 2: Ship-Spares Procurement Assistant (`demos/ship_spares_procurement/`)
- **Documents:** `spares_catalogue.csv` (16 marine spare parts) + 2 supplier SLA PDFs (`supplier_terms_nordic_marine.pdf`, `supplier_sla_pacific_spares.pdf`).
- **Groundability Status:** `GROUNDABLE`.
- **Tools Attached:** `csv_lookup`, `calculator` (strictly excluded `open_meteo_weather`).
- **Prompt Tournament Winner:** `C2 (evidence_verify_first)` — `80.0%` pass, `0.90` groundedness, `0.93` fact accuracy (beating `C1` at `0.87` fact acc and `C3` at `60.0%`).
- **Scorecard Progression:**
  - `Iter 0 (baseline)`: **14/20 (70.0%)** | Groundedness: `0.92` | Fact Acc: `0.78` | Refusal Acc: `95.0%` | Contract Compliance: `100.0%`
  - `Iter 1` stopped cleanly under time/token budget and retained `Iter 0`.
- **What Still Fails & Why (6/20):**
  - `E04`, `E08`, `E10` (`prompt_defect`): Partial fact omission on secondary conditions (e.g., omitting `"no minimum order value"`, `"stock_qty > 0"`, or `"per line item on a single PO"`).
  - `E06`, `E12` (`hallucination`): Cross-supplier attribution mix-ups between Nordic Marine's general 18-month OEM warranty vs Pacific Marine's 12-month/6-month part-specific warranty.
  - `E20` (`wrong_refusal`): Complex multi-part order calculation combining 2 parts across 2 suppliers + discounts + freight + emergency fees overwhelmed the single-turn tool loop.
- **Live Chat Verification (`agent_runner.py` after Tool-First fix):** On `"What is the total cost of 5 units of SP-101 including Nordic Marine bulk discount and standard freight?"`, the agent invoked `csv_lookup` and computed **`USD 7,037.50`** (`5 × $1,450 = $7,250` − `5% = $6,887.50` + `$150` freight) with exact file citations in `3.75s`.

---

## 4. Verification Summary

- **Automated Unit & Integration Tests (`python -m pytest -v`)**: **12/12 passed** (`test_ingestion_retrieval.py`, `test_tools.py`, `test_groundability_guard.py`, `test_judge_deterministic.py`, `test_runner_and_pipeline.py`).
- **CLI Commands:** `forgeai build`, `forgeai chat`, `forgeai eval`, `forgeai check-groundability`.
- **Web UI:** `streamlit run app.py` provides visual dashboards for both demos, live agent chat, and interactive factory execution.

# ForgeAI — The Agent That Builds Agents

**ForgeAI** is an autonomous agent factory built for the OceanAI Jr. GenAI Engineer assignment. Given a one-paragraph brief and a folder of heterogeneous documents (PDF, CSV, TXT, MD, JSON), ForgeAI interviews the requester, verifies groundability, generates a declarative agent definition, runs a multi-candidate prompt tournament, auto-generates a grounded evaluation set (>=20 cases), scores outputs with a hybrid deterministic + debiased atomic judge, runs a targeted critic–optimizer loop (max 3 iterations), and emits an honest diagnostic report plus a runnable chat agent.

## Architecture

1. **Intake Interviewer** (`forgeai/stages/intake.py`): Inspects the brief and document folder, asks up to 5 clarifying questions (or resolves conservatively in `--unattended` mode), and outputs `requirements.json` / `requirements.md` (`scope`, `audience`, `tone`, `must_answer_topics`, `must_refuse_topics`).
2. **Groundability Guard** (`forgeai/stages/intake.py`): Checks each requested capability against actual document contents and the tool registry (`GROUNDABLE`, `PARTIALLY_GROUNDABLE`, `UNGROUNDABLE`). Halts generation when `UNGROUNDABLE`, and forces `ungroundable_gaps` into `must_refuse_topics` when `PARTIALLY_GROUNDABLE`.
3. **Agent Generator + Prompt Tournament** (`forgeai/stages/generator.py`, `forgeai/pipeline.py`): Produces a declarative `agent_definition.json` (`system_prompt`, `retrieval_config`, `tools`, `output_contract`) plus 3 distinct candidate system prompts (`rule_first_concise`, `evidence_verify_first`, `domain_contract_specialist`), compares them on a stratified eval subset, and selects the winner.
4. **Tool Registry & Hygiene** (`forgeai/tools/registry.py`): Provides `csv_lookup`, safe AST `calculator`, `open_meteo_weather` (keyless Open-Meteo HTTP API), and `current_date`. Enforces strict attachment validation so unneeded tools (e.g., weather on an HR or spares agent) are never attached.
5. **Automated Eval Generator** (`forgeai/stages/eval_gen.py`): Synthesizes >=20 cases (`answerable`, `multi_doc`, `out_of_scope`, `edge_case` / `tool_use`) directly from the documents using committed prompts (`forgeai/prompts/eval_gen.py`) and cross-verifies `expected_sources` and numeric/token grounding against source text.
6. **Debiased Hybrid Judge** (`forgeai/stages/judge.py`): Combines deterministic checks (citation validity, expected source hit, numeric/keyword recall, refusal detection, word-count contract) with a blind, point-wise atomic NLI LLM judge to defeat position bias, self-preference, and verbosity bias. Classifies every failure into `retrieval_miss`, `prompt_defect`, `hallucination`, or `wrong_refusal`.
7. **Targeted Critic–Optimizer Loop** (`forgeai/stages/critic.py`): Applies surgical patches (`retrieval_config` knobs, `replace_clauses`, `append_rules`, `output_contract` edits) up to 3 iterations with budget enforcement and best-checkpoint retention. Every change is logged in `iteration_logs.json`.
8. **Honest Reporting** (`forgeai/stages/reporter.py`): Generates `scorecard.md`, `scorecard.json`, and `report.md` detailing tournament results, iteration deltas, and what still fails and why.
9. **Generic Chat Runner** (`forgeai/runner/agent_runner.py`): Loads any produced `agent_definition.json` and runs interactive or single-shot grounded Q&A with its exact retrieval config, tools, and output contract.

## Quickstart

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure an LLM Backend
Copy `.env.example` to `.env` and configure any supported backend:
- **Groq / OpenAI-compatible** (recommended for fast open models like `llama-3.1-8b-instant` or `qwen/qwen3-32b`)
- **Local Ollama** (`LLM_PROVIDER=ollama`, `LLM_BASE_URL=http://localhost:11434`, `LLM_MODEL=qwen2.5:3b`)
- **Google Gemini API** (`LLM_PROVIDER=gemini`, `LLM_MODEL=gemini-2.0-flash`)

### 3. Build an Agent (Interactive or Unattended)
```bash
python -m forgeai build \
  --brief-file demos/hr_policy_assistant/brief.txt \
  --docs demos/hr_policy_assistant/docs \
  --out demos/hr_policy_assistant/artifacts \
  --unattended
```

### 4. Run Any Produced Agent
```bash
# Interactive chat
python -m forgeai chat --agent demos/hr_policy_assistant/artifacts/agent_definition.json

# Single question
python -m forgeai chat --agent demos/hr_policy_assistant/artifacts/agent_definition.json --once "How many annual leave days do shore staff with 5 years of service get?"
```

### 5. Run Tests
```bash
pytest -v
```

## Committed Demonstrations
- `demos/hr_policy_assistant/` — Shore-staff HR policy assistant over 3 synthesized HR PDFs.
- `demos/ship_spares_procurement/` — Fleet ship-spares procurement assistant over `spares_catalogue.csv` + 2 supplier SLA PDFs.
- Synthesis specs and briefs are committed in `scripts/generate_demo_docs.py`, and all pipeline prompts are committed in `forgeai/prompts/`.

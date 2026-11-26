# ForgeAI Scorecard — ShipSpare Procurement Assistant

- **Agent ID**: `shipspare_procurement_assistant`
- **Winning Version**: `1.0.0`
- **Attached Tools**: `csv_lookup, calculator`
- **Retrieval Config**: `mode=hybrid`, `chunk_size=650`, `overlap=120`, `top_k=5`, `min_score=0.07`

## Prompt Tournament Results

| Candidate | Strategy | Pass Rate | Groundedness | Fact Acc | Refusal Acc | Avg Latency (ms) | Selected |
|---|---|---:|---:|---:|---:|---:|:---:|
| `C1` | `rule_first_concise` | 80.0% | 0.90 | 0.87 | 100.0% | 20392 | **no** |
| `C2` | `evidence_verify_first` | 80.0% | 0.90 | 0.93 | 100.0% | 22074 | **YES** |
| `C3` | `domain_contract_specialist` | 60.0% | 0.80 | 0.80 | 100.0% | 22057 | **no** |

## Per-Iteration Evaluation Scorecard

| Iter | Label | Passed | Pass Rate | Groundedness | Fact Acc | Refusal Acc | Contract OK | Retrieval Miss | Prompt Defect | Hallucination | Wrong Refusal | Avg Latency |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | `baseline` | 14/20 | 70.0% | 0.92 | 0.78 | 95.0% | 100.0% | 0 | 3 | 2 | 1 | 11810 ms |

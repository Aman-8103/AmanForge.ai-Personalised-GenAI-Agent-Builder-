# ForgeAI Scorecard — OceanAI HR Policy Assistant

- **Agent ID**: `oceanai_hr_policy_assistant`
- **Winning Version**: `1.0.0`
- **Attached Tools**: `None`
- **Retrieval Config**: `mode=hybrid`, `chunk_size=650`, `overlap=120`, `top_k=5`, `min_score=0.07`

## Prompt Tournament Results

| Candidate | Strategy | Pass Rate | Groundedness | Fact Acc | Refusal Acc | Avg Latency (ms) | Selected |
|---|---|---:|---:|---:|---:|---:|:---:|
| `C1` | `rule_first_concise` | 100.0% | 1.00 | 1.00 | 100.0% | 7956 | **YES** |
| `C2` | `evidence_verify_first` | 60.0% | 1.00 | 0.78 | 100.0% | 8433 | **no** |
| `C3` | `domain_contract_specialist` | 60.0% | 1.00 | 0.78 | 100.0% | 1760 | **no** |

## Per-Iteration Evaluation Scorecard

| Iter | Label | Passed | Pass Rate | Groundedness | Fact Acc | Refusal Acc | Contract OK | Retrieval Miss | Prompt Defect | Hallucination | Wrong Refusal | Avg Latency |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | `baseline` | 21/25 | 84.0% | 0.92 | 0.90 | 88.0% | 100.0% | 0 | 1 | 0 | 3 | 4818 ms |
| 1 | `critic_iter_1` | 19/25 | 76.0% | 0.90 | 0.84 | 92.0% | 100.0% | 0 | 3 | 1 | 2 | 5485 ms |

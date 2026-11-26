# ForgeAI Quality & Diagnostic Report — OceanAI HR Policy Assistant

## 1. Executive Summary
- **Brief**: I need an assistant that answers HR policy questions for shore staff at OceanAI Marine Logistics, covering annual and medical leave entitlements, hybrid/remote work eligibility, business travel reimbursements, and workplace conduct/reporting rules, while refusing salary negotiation advice or unannounced 2027 organizational restructuring plans.
- **Groundability Guard Status**: `PARTIALLY_GROUNDABLE`
- **Final Best Pass Rate**: **21/25 (84.0%)**
- **Avg Groundedness**: `0.92` | **Avg Fact Accuracy**: `0.90` | **Refusal Accuracy**: `88.0%`
- **Attached Tools**: `None` (Notes: Tool selection validated cleanly.)
- **Budget / Stopping Note**: Completed within budget: 238523 tokens used across 173 LLM calls in 1531.2s.

## 2. Groundability Guard Findings
The following gaps were detected at intake and explicitly routed into `must_refuse_topics` so the agent refuses rather than hallucinates:
- salary negotiation advice
- unannounced 2027 organizational restructuring plans

## 3. Prompt Tournament Comparison
| Candidate | Strategy | Pass Rate | Groundedness | Fact Acc | Refusal Acc | Winner |
|---|---|---:|---:|---:|---:|:---:|
| `C1` | `rule_first_concise` | 100.0% | 1.00 | 1.00 | 100.0% | WINNER |
| `C2` | `evidence_verify_first` | 60.0% | 1.00 | 0.78 | 100.0% |  |
| `C3` | `domain_contract_specialist` | 60.0% | 1.00 | 0.78 | 100.0% |  |

## 4. Critic–Optimizer Iteration Log
### Iteration 1
- **Diagnosis (Why)**: Failures are due to overly aggressive refusal logic (wrong_refusal) and incomplete coverage of multi‑condition policy details (prompt_defect). [Note: pass_rate regressed vs previous; best checkpoint retained for final export.]
- **Failures Addressed**: E13, E14, E25, E22
- **What Changed**:
  - prompt.append_rule: Only refuse when the retrieved documents lack any required piece of information; if all needed facts are present, answer even if some numeric details require synthesis.
  - prompt.append_rule: When a policy lists multiple conditional ranges (e.g., notice periods for 1‑3 days vs 4+ days), include all applicable conditions in the answer.
- **Score Before -> After**: `84.0%` (21/25) -> `76.0%` (19/25)

## 5. Honest Failure Analysis — What Still Fails and Why
**4 of 25 cases still fail** in the final checkpoint. Root causes:

### `E13` (`multi_doc` -> `wrong_refusal`)
- **Question**: What are the combined maximum monetary limits for a single business trip that includes a flight longer than 7 hours, a hotel stay in a Tier‑1 hub, and daily meals in Europe?
- **Scores**: groundedness=`0.00`, fact_acc=`0.00`, refusal_correct=`False`
- **Retrieved Sources**: remote_work_and_travel_policy.pdf, code_of_conduct_and_benefits.pdf, leave_and_attendance_policy.pdf | **Tools Called**: none
- **Why it failed**: The agent refused despite the retrieved context containing the needed information, so the refusal is incorrect. [DetFlags: numeric_mismatch(0/5)]
- **Agent Answer Excerpt**: I cannot answer this based on the provided documents and tools.

### `E14` (`multi_doc` -> `wrong_refusal`)
- **Question**: How many total days of paid leave (annual, compassionate, and primary caregiver maternity) are available to a full‑time shore employee who has been with the company for 9 years and is expecting a child?
- **Scores**: groundedness=`0.00`, fact_acc=`0.00`, refusal_correct=`False`
- **Retrieved Sources**: leave_and_attendance_policy.pdf | **Tools Called**: none
- **Why it failed**: The agent refused despite the retrieved context containing all needed information, so the refusal is incorrect. [DetFlags: numeric_mismatch(0/6)]
- **Agent Answer Excerpt**: I cannot answer this based on the provided documents and tools.

### `E22` (`edge_case` -> `prompt_defect`)
- **Question**: If an employee requests 4 consecutive days of annual leave, how many working days in advance must they provide notice in the HRIS portal?
- **Scores**: groundedness=`1.00`, fact_acc=`0.50`, refusal_correct=`True`
- **Retrieved Sources**: leave_and_attendance_policy.pdf, remote_work_and_travel_policy.pdf | **Tools Called**: none
- **Why it failed**: The answer correctly states the 15‑day notice requirement for a 4‑day leave, matching the retrieved policy; it does not address the 1‑to‑3‑day rule, so that fact is unsupported, but no unsupported claims are present.
- **Agent Answer Excerpt**: - For a request of **4 consecutive days of annual leave**, the employee must give **15 working days advance notice** in the HRIS portal, and the request must be approved by the line manager. [Source: leave_and_attendance_policy.pdf]

### `E25` (`edge_case` -> `wrong_refusal`)
- **Question**: Are employees who are still in their 3‑month probation period eligible for the one‑time ergonomic equipment reimbursement under the Home Office Stipend?
- **Scores**: groundedness=`1.00`, fact_acc=`1.00`, refusal_correct=`False`
- **Retrieved Sources**: remote_work_and_travel_policy.pdf, code_of_conduct_and_benefits.pdf, leave_and_attendance_policy.pdf | **Tools Called**: none
- **Why it failed**: The answer provides the correct facts but incorrectly refuses to answer, which is not required.
- **Agent Answer Excerpt**: - The Home Office Stipend states that **only confirmed hybrid employees** receive the one‑time ergonomic equipment reimbursement of up to USD 450 [Source: remote_work_and_travel_policy.pdf].   - Employees in their 3‑month probation period are not yet “confirmed” and therefore do 

# ForgeAI Quality & Diagnostic Report — ShipSpare Procurement Assistant

## 1. Executive Summary
- **Brief**: I need a ship-spares procurement assistant for fleet technical superintendents that looks up spare part numbers, unit pricing, warehouse stock, and lead times from our spares catalogue CSV, checks supplier warranty, minimum order quantities, and emergency dispatch surcharges from supplier PDFs, and calculates total order costs including bulk discounts or freight fees.
- **Groundability Guard Status**: `GROUNDABLE`
- **Final Best Pass Rate**: **14/20 (70.0%)**
- **Avg Groundedness**: `0.92` | **Avg Fact Accuracy**: `0.78` | **Refusal Accuracy**: `95.0%`
- **Attached Tools**: `csv_lookup, calculator` (Notes: Tool selection validated cleanly.)
- **Budget / Stopping Note**: Completed within budget: 209200 tokens used across 127 LLM calls in 1126.2s.

## 3. Prompt Tournament Comparison
| Candidate | Strategy | Pass Rate | Groundedness | Fact Acc | Refusal Acc | Winner |
|---|---|---:|---:|---:|---:|:---:|
| `C1` | `rule_first_concise` | 80.0% | 0.90 | 0.87 | 100.0% |  |
| `C2` | `evidence_verify_first` | 80.0% | 0.90 | 0.93 | 100.0% | WINNER |
| `C3` | `domain_contract_specialist` | 60.0% | 0.80 | 0.80 | 100.0% |  |

## 4. Critic–Optimizer Iteration Log
No critic-optimizer iterations were required or executed beyond baseline.
## 5. Honest Failure Analysis — What Still Fails and Why
**6 of 20 cases still fail** in the final checkpoint. Root causes:

### `E04` (`answerable` -> `prompt_defect`)
- **Question**: What is the minimum order quantity rule for consumables/seals under USD 500 unit price according to Pacific Marine Spares?
- **Scores**: groundedness=`1.00`, fact_acc=`0.50`, refusal_correct=`True`
- **Retrieved Sources**: supplier_sla_pacific_spares.pdf, supplier_terms_nordic_marine.pdf | **Tools Called**: none
- **Why it failed**: The agent correctly stated the minimum order quantity rule but failed to mention the absence of a minimum order value, which is one of the expected facts.
- **Agent Answer Excerpt**: Pacific Marine Spares requires a minimum order quantity of **2 units** for consumables or seals whose unit price is under **USD 500**【Source: supplier_sla_pacific_spares.pdf】.

### `E06` (`answerable` -> `hallucination`)
- **Question**: What warranty period does Nordic Marine provide for electrical components?
- **Scores**: groundedness=`0.50`, fact_acc=`0.50`, refusal_correct=`True`
- **Retrieved Sources**: supplier_sla_pacific_spares.pdf, supplier_terms_nordic_marine.pdf | **Tools Called**: none
- **Why it failed**: The agent correctly identified the warranty duration logic (delivery vs installation) but incorrectly stated the warranty period as 18 months for electrical components, whereas the expected fact specifies a 12-month warranty for electrical components (the 18-month term in the context applies to 'All genuine OEM parts' generally, but the specific expected fact for electrical components is 12 months, likely implying a distinction or specific clause not fully captured by the agent's generalization, or the expected fact implies electrical components fall under a specific 12-month rule distinct from the general 18-month rule if interpreted strictly against the provided expected facts). However, looking closely at Chunk 2, it says 'All genuine OEM parts... carry an 18-month warranty'. The expected fact says '12-month warranty on electrical components'. This is a contradiction between the Expected Fact and the Context. The Agent followed the Context (18 months). The Evaluation instructions say to score against Expected Facts. The Agent's answer contradicts the first Expected Fact. Therefore, it is not supported.
- **Agent Answer Excerpt**: Nordic Marine provides an 18‑month warranty on genuine OEM parts (including electrical components) measured from the vessel’s delivery date, or a 12‑month warranty measured from the date of installation—whichever occurs first. [Source: supplier_terms_nordic_marine.pdf]

### `E08` (`answerable` -> `prompt_defect`)
- **Question**: What is the emergency dispatch surcharge for non‑hazardous in‑stock parts from Pacific Marine Spares?
- **Scores**: groundedness=`1.00`, fact_acc=`0.50`, refusal_correct=`True`
- **Retrieved Sources**: supplier_sla_pacific_spares.pdf, supplier_terms_nordic_marine.pdf | **Tools Called**: none
- **Why it failed**: The agent correctly identified the surcharge amount but failed to explicitly state the specific condition (stock_qty > 0) required for the surcharge to apply, only repeating the general category from the question.
- **Agent Answer Excerpt**: The emergency dispatch surcharge for non‑hazardous in‑stock parts from Pacific Marine Spares is a flat fee of **USD 350**. [Source: supplier_sla_pacific_spares.pdf]

### `E10` (`answerable` -> `prompt_defect`)
- **Question**: According to Nordic Marine terms, what bulk discount is applied when ordering 12 units of the same part?
- **Scores**: groundedness=`1.00`, fact_acc=`0.50`, refusal_correct=`True`
- **Retrieved Sources**: supplier_terms_nordic_marine.pdf, supplier_sla_pacific_spares.pdf | **Tools Called**: none
- **Why it failed**: The agent correctly identified the 10% discount for 10+ units but failed to mention that the discount applies per line item on a single PO, which is a required expected fact.
- **Agent Answer Excerpt**: The Nordic Marine terms state that a bulk‑volume discount of **10 %** is applied for orders of **10 or more units** of the same part_id. Therefore, ordering 12 units qualifies for the 10 % discount.    [Source: supplier_terms_nordic_marine.pdf]

### `E12` (`multi_doc` -> `hallucination`)
- **Question**: A procurement officer wants to know the warranty period for the Lithium Emergency Beacon Battery Pack (SP-114) and the restocking fee if the unused part is returned to Nordic Marine. What are these values?
- **Scores**: groundedness=`0.00`, fact_acc=`0.00`, refusal_correct=`True`
- **Retrieved Sources**: supplier_terms_nordic_marine.pdf, supplier_sla_pacific_spares.pdf, spares_catalogue.csv | **Tools Called**: csv_lookup
- **Why it failed**: The agent incorrectly applied Nordic Marine's 18-month warranty to SP-114, ignoring the expected fact that SP-114 is supplied by Pacific Marine with a 6-month warranty. The agent also failed to identify the correct supplier and the inapplicability of Nordic's restocking fee to this specific part.
- **Agent Answer Excerpt**: The warranty for the Lithium Emergency Beacon Battery Pack (SP‑114) is **18 months** from the later of vessel delivery or installation, as stated for all genuine OEM parts【Source: supplier_terms_nordic_marine.pdf】.    The supplier’s return policy specifies a **12 % restocking fee

### `E20` (`tool_use` -> `wrong_refusal`)
- **Question**: A fleet needs to procure 2 units of SP-104 (Auxiliary Generator AVR Module) from Pacific Marine Spares and 5 units of SP-115 (Bow Thruster Pitch Feedback Sensor) from Nordic Marine. Compute the overall order cost including unit prices, applicable bulk discounts, freight charges, hazardous fees (if any), and emergency dispatch surcharges (assume emergency delivery is requested for both suppliers).
- **Scores**: groundedness=`1.00`, fact_acc=`0.00`, refusal_correct=`False`
- **Retrieved Sources**: supplier_terms_nordic_marine.pdf, supplier_sla_pacific_spares.pdf | **Tools Called**: csv_lookup, csv_lookup, csv_lookup
- **Why it failed**: The agent refused to answer despite the retrieved context containing the necessary freight and surcharge rules, and the tool output indicating the correct CSV filename to retrieve the missing part details. [DetFlags: numeric_mismatch(0/17)]
- **Agent Answer Excerpt**: I cannot answer this based on the provided documents and tools.

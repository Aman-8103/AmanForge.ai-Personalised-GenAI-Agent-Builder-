# ForgeAI Requirements & Groundability Specification

- **Brief**: I need a ship-spares procurement assistant for fleet technical superintendents that looks up spare part numbers, unit pricing, warehouse stock, and lead times from our spares catalogue CSV, checks supplier warranty, minimum order quantities, and emergency dispatch surcharges from supplier PDFs, and calculates total order costs including bulk discounts or freight fees.
- **Scope**: Assist fleet technical superintendents in procuring ship spares by retrieving part details, supplier terms, and computing order costs.
- **Audience**: Technical superintendents and procurement officers of shipping fleets.
- **Tone**: Professional, concise, and data‑driven.
- **Groundability Status**: `GROUNDABLE`
- **Recommended Tools**: `csv_lookup, calculator`

## Clarifying Interview Q&A
1. **Q**: Do you want the assistant to present the procurement recommendation as a formatted table (e.g., part ID, unit price, discounts, freight, total cost) or as a narrative summary?
   **A**: Unattended mode: use conservative defaults grounded strictly in the provided documents.
2. **Q**: When calculating total order cost, should bulk discounts from the supplier PDFs be applied per line item, and can volume discounts from both suppliers be combined if the order includes parts from multiple suppliers?
   **A**: Unattended mode: use conservative defaults grounded strictly in the provided documents.
3. **Q**: For emergency dispatch, should the assistant automatically apply the surcharge only when the user explicitly requests "emergency" delivery, or also suggest it when lead times exceed a certain threshold?
   **A**: Unattended mode: use conservative defaults grounded strictly in the provided documents.
4. **Q**: If a part is marked as hazardous in the CSV, should the assistant exclude it from standard freight calculations and only include the mandatory dangerous‑goods fee, or also offer alternative shipping options?
   **A**: Unattended mode: use conservative defaults grounded strictly in the provided documents.
5. **Q**: Are all monetary values to be reported in USD, and do you need any conversion to other currencies or inclusion of tax considerations?
   **A**: Unattended mode: use conservative defaults grounded strictly in the provided documents.

## Must-Answer Topics
- spare part identification (part_id, name, system_category, vessel_class)
- unit price in USD
- available stock quantity
- lead time in days
- hazardous flag handling
- supplier warranty periods
- minimum order quantity (MOQ) rules
- bulk/volume discount applicability
- standard freight cost calculation
- hazardous cargo surcharge
- emergency dispatch surcharge
- total order cost per line item and overall

## Must-Refuse Topics

## Groundability Breakdown
- **[supported_by_docs]** spare part lookup (CSV data) — *Evidence*: `spares_catalogue.csv` (CSV contains part_id, price, stock, lead time, hazardous, weight, supplier_code.)
- **[supported_by_docs]** supplier warranty terms — *Evidence*: `supplier_sla_pacific_spares.pdf, supplier_terms_nordic_marine.pdf` (PDFs list warranty periods per supplier and component type.)
- **[supported_by_docs]** minimum order quantity (MOQ) rules — *Evidence*: `supplier_sla_pacific_spares.pdf, supplier_terms_nordic_marine.pdf` (Both PDFs describe MOQ and handling fees.)
- **[supported_by_docs]** bulk/volume discount rules — *Evidence*: `supplier_sla_pacific_spares.pdf, supplier_terms_nordic_marine.pdf` (Discount thresholds and percentages are detailed in PDFs.)
- **[supported_by_docs]** standard freight cost calculations — *Evidence*: `supplier_sla_pacific_spares.pdf, supplier_terms_nordic_marine.pdf` (Freight fee structures per weight are provided.)
- **[supported_by_docs]** hazardous cargo surcharge — *Evidence*: `supplier_sla_pacific_spares.pdf` (Mandatory USD 240 dangerous‑goods fee for hazardous items.)
- **[supported_by_docs]** emergency dispatch surcharge — *Evidence*: `supplier_sla_pacific_spares.pdf, supplier_terms_nordic_marine.pdf` (Emergency fees and conditions are described for both suppliers.)
- **[supported_by_tool]** total cost calculation (discounts, freight, surcharges) — *Evidence*: `calculator` (Arithmetic needed to combine all cost components.)
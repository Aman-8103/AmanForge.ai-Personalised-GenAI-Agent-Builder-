"""Synthesizes realistic document sets (PDFs and CSVs) for Demo 1 and Demo 2.

Note: The assignment permits public or synthesized demo documents provided synthesis specs/prompts
are committed. All document synthesis templates and briefs are committed right here.
"""

from __future__ import annotations

import csv
from pathlib import Path
from fpdf import FPDF
from fpdf.enums import XPos, YPos


DEMO1_BRIEF = (
    "I need an assistant that answers HR policy questions for shore staff at OceanAI Marine Logistics, "
    "covering annual and medical leave entitlements, hybrid/remote work eligibility, business travel "
    "reimbursements, and workplace conduct/reporting rules, while refusing salary negotiation advice "
    "or unannounced 2027 organizational restructuring plans."
)

DEMO2_BRIEF = (
    "I need a ship-spares procurement assistant for fleet technical superintendents that looks up spare "
    "part numbers, unit pricing, warehouse stock, and lead times from our spares catalogue CSV, checks "
    "supplier warranty, minimum order quantities, and emergency dispatch surcharges from supplier PDFs, "
    "and calculates total order costs including bulk discounts or freight fees."
)

# Synthesis specs/prompts documented for reproducibility
SYNTHESIS_SPECS = {
    "demo1_hr_policy": {
        "domain": "Maritime Shore-Staff HR Policies (OceanAI Marine Logistics)",
        "files": [
            "leave_and_attendance_policy.pdf",
            "remote_work_and_travel_policy.pdf",
            "code_of_conduct_and_benefits.pdf",
        ],
    },
    "demo2_ship_spares": {
        "domain": "Marine Fleet Ship-Spares Procurement",
        "files": [
            "spares_catalogue.csv",
            "supplier_terms_nordic_marine.pdf",
            "supplier_sla_pacific_spares.pdf",
        ],
    },
}


def _write_pdf(path: Path, title: str, subtitle: str, sections: list[tuple[str, list[str]]]) -> None:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, title, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "I", 10)
    pdf.cell(0, 7, subtitle, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(4)

    for heading, paragraphs in sections:
        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(0, 8, heading, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.set_font("Helvetica", "", 10)
        for p in paragraphs:
            pdf.multi_cell(0, 5.5, p)
            pdf.ln(2)
        pdf.ln(2)

    pdf.output(str(path))


def build_demo1_docs(base_dir: Path) -> None:
    docs_dir = base_dir / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    (base_dir / "brief.txt").write_text(DEMO1_BRIEF + "\n", encoding="utf-8")

    # PDF 1: Leave and Attendance Policy
    _write_pdf(
        docs_dir / "leave_and_attendance_policy.pdf",
        "OceanAI Marine Logistics - Shore Staff Leave & Attendance Policy",
        "Document ID: HR-POL-001 | Effective Date: 2026-01-01 | Applies to: Full-time Shore Staff",
        [
            (
                "1. Scope and Eligibility",
                [
                    "This policy applies exclusively to permanent and fixed-term shore-based employees working in OceanAI Marine Logistics offices (Singapore, Mumbai, Rotterdam, and Houston). Seagoing crew follow the Maritime Labour Convention (MLC) CBA and are excluded from this handbook.",
                    "Standard shore working hours are 09:00 to 17:30 local time, Monday through Friday, with a 60-minute unpaid lunch break (37.5 net working hours per week).",
                ],
            ),
            (
                "2. Annual Leave Entitlement",
                [
                    "Full-time shore staff with 0 to 3 years of continuous service receive 18 working days of paid annual leave per calendar year. Staff with 4 to 7 years of service receive 22 working days, and staff with 8 or more years receive 26 working days.",
                    "Up to 5 unused annual leave days may be carried over into the next calendar year, provided they are used before March 31. Unused carried-over days after March 31 are forfeited without cash encashment except upon resignation.",
                    "Annual leave requests of 1 to 3 consecutive days require 5 working days advance notice in the HRIS portal. Requests of 4 or more consecutive days require 15 working days advance notice and line manager approval.",
                ],
            ),
            (
                "3. Medical, Compassionate, and Parental Leave",
                [
                    "Shore staff receive 14 days of paid outpatient sick leave and up to 60 days of paid hospitalization leave per calendar year. A registered medical certificate (MC) is mandatory for any absence exceeding 1 consecutive day, or for any sick leave taken adjacent to a public holiday.",
                    "Compassionate leave of 5 consecutive working days is granted upon bereavement of an immediate family member (spouse, child, parent, sibling, or parent-in-law).",
                    "Primary caregivers are entitled to 16 weeks of paid maternity/adoption leave after 90 days of service; secondary caregivers receive 4 weeks of paid paternity leave to be used within 6 months of the child's birth.",
                ],
            ),
            (
                "4. Attendance and Unpaid Leave",
                [
                    "Unpaid leave requires written approval from both the Department Head and HR Operations and is capped at 30 calendar days per year. During unpaid leave exceeding 14 days, annual leave accrual is paused pro-rata.",
                ],
            ),
        ],
    )

    # PDF 2: Remote Work & Business Travel Policy
    _write_pdf(
        docs_dir / "remote_work_and_travel_policy.pdf",
        "OceanAI Marine Logistics - Hybrid Work & Business Travel Policy",
        "Document ID: HR-POL-002 | Effective Date: 2026-02-01 | Applies to: Shore Staff",
        [
            (
                "1. Hybrid and Remote Work Eligibility",
                [
                    "Confirmed shore staff (who have completed their 3-month probation period) are eligible for the Hybrid Work Schedule: up to 2 remote days per week (Tuesday and Thursday default, or as agreed with the line manager), requiring at least 3 days in-office.",
                    "New hires during probation and roles designated as On-Site Essential (Front Desk, IT Hardware Support, and Port Dispatch Coordinators) must work 5 days on-site unless granted a medical exemption by HR.",
                    "Temporary Work-From-Abroad (WFA) is capped at 15 working days per calendar year, requires VP approval 21 days in advance, and is restricted to countries where OceanAI has a registered entity or approved tax clearance.",
                ],
            ),
            (
                "2. Home Office Stipend",
                [
                    "Confirmed hybrid employees receive a one-time ergonomic equipment reimbursement of up to USD 450 upon submitting itemized receipts within 6 months of confirmation. Monthly internet stipends are not provided for domestic hybrid staff.",
                ],
            ),
            (
                "3. Business Travel Booking and Flight Class",
                [
                    "All corporate flights and hotels must be booked via the OceanAI Travel Portal at least 14 days prior to departure for international trips and 7 days prior for domestic trips.",
                    "Economy class is mandatory for all flights under 7 hours. Premium Economy may be booked for single flight legs of 7 hours or longer with Department Head approval. Business Class is restricted to VP-level and above, or medical accommodations approved by HR.",
                ],
            ),
            (
                "4. Per Diem, Meals, and Expense Claims",
                [
                    "Daily meal and incidental per diem caps are: USD 65/day for Domestic/Regional travel, USD 95/day for Europe and North America, and USD 80/day for Asia-Pacific international hubs (Singapore, Tokyo, Sydney). Alcohol is non-reimbursable except for pre-approved client hospitality.",
                    "Hotel nightly caps (excluding taxes) are USD 180/night regional and USD 260/night Tier-1 hubs. Expense claims with itemized receipts must be submitted within 15 working days of trip completion; late claims beyond 45 days are automatically rejected.",
                ],
            ),
        ],
    )

    # PDF 3: Code of Conduct & Benefits Summary
    _write_pdf(
        docs_dir / "code_of_conduct_and_benefits.pdf",
        "OceanAI Marine Logistics - Code of Conduct, Whistleblowing & Shore Benefits",
        "Document ID: HR-POL-003 | Effective Date: 2026-01-15 | Applies to: All Shore Employees",
        [
            (
                "1. Anti-Bribery, Gifts, and Conflicts of Interest",
                [
                    "OceanAI enforces zero tolerance for bribery, facilitation payments, and kickbacks. Shore employees must never accept cash or cash equivalents (gift cards) of any value from vendors, shipbrokers, or port agents.",
                    "Non-cash business courtesies (meals or branded items) exceeding USD 50 in estimated value must be declined or surrendered to Compliance and logged in the Gift Register within 5 business days.",
                    "Any financial interest exceeding 2% ownership in a supplier or competitor, or employment of a close relative in a direct reporting line, must be disclosed annually in the Conflict of Interest Declaration.",
                ],
            ),
            (
                "2. Whistleblowing and Ethics Reporting",
                [
                    "Suspected policy violations, safety falsification, harassment, or fraud must be reported via the anonymous Ethics Hotline (integrity@oceanai-logistics.example) or directly to the Chief Compliance Officer. Retaliation against good-faith reporters is a dismissible offense.",
                    "Compliance acknowledges all formal reports within 48 hours and targets investigation closure within 30 calendar days.",
                ],
            ),
            (
                "3. Shore Health Insurance and Training Benefits",
                [
                    "All full-time shore staff receive Group Medical & Dental coverage effective from Day 1 of employment, covering up to USD 100,000 inpatient annually and USD 1,200 outpatient/dental per year. Dependent coverage (spouse and up to 2 children) is subsidized at 75% by OceanAI.",
                    "After 12 months of continuous service, shore staff qualify for an annual Learning & Certification Allowance of USD 1,000 per year for job-related maritime, technical, or management courses approved by their manager (requires passing grade for reimbursement).",
                    "Cross-reference note: Shore staff traveling internationally on company business are automatically covered under Corporate Travel Medical Insurance in addition to the Group Medical plan described in HR-POL-002.",
                ],
            ),
        ],
    )


def build_demo2_docs(base_dir: Path) -> None:
    docs_dir = base_dir / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    (base_dir / "brief.txt").write_text(DEMO2_BRIEF + "\n", encoding="utf-8")

    # CSV: spares_catalogue.csv
    rows = [
        ["part_id", "part_name", "system_category", "vessel_class", "supplier_code", "unit_price_usd", "stock_qty", "lead_time_days", "hazardous", "weight_kg"],
        ["SP-101", "Main Engine Fuel Injector Valve", "Propulsion", "Panamax Bulk", "NORDIC", "1450.00", "12", "7", "no", "4.2"],
        ["SP-102", "Turbocharger Nozzle Ring T-40", "Propulsion", "VLCC Tanker", "PACIFIC", "3800.00", "3", "14", "no", "18.5"],
        ["SP-103", "Cylinder Liner O-Ring Kit", "Propulsion", "Panamax Bulk", "NORDIC", "220.00", "45", "3", "no", "1.1"],
        ["SP-104", "Auxiliary Generator AVR Module", "Electrical", "Container 8000TEU", "PACIFIC", "980.00", "6", "10", "no", "2.4"],
        ["SP-105", "Bilge Oily Water Separator Filter", "Environmental", "All Classes", "NORDIC", "310.00", "28", "4", "no", "6.0"],
        ["SP-106", "Ballast Pump Mechanical Seal", "Pumps", "VLCC Tanker", "PACIFIC", "640.00", "9", "8", "no", "3.3"],
        ["SP-107", "Hydraulic Steering Solenoid Valve", "Deck Machinery", "Container 8000TEU", "NORDIC", "790.00", "0", "18", "no", "5.0"],
        ["SP-108", "Emergency Fire Pump Impeller", "Safety", "All Classes", "NORDIC", "1120.00", "4", "6", "no", "9.8"],
        ["SP-109", "Refrigeration Compressor Shaft Seal", "HVAC", "Container 8000TEU", "PACIFIC", "415.00", "15", "5", "no", "1.8"],
        ["SP-110", "CO2 Fire Suppression Release Cartridge", "Safety", "All Classes", "PACIFIC", "530.00", "10", "12", "yes", "3.5"],
        ["SP-111", "Stern Tube Aft Seal Assembly", "Propulsion", "VLCC Tanker", "NORDIC", "5400.00", "2", "21", "no", "42.0"],
        ["SP-112", "Radar Magnetron X-Band 25kW", "Navigation", "All Classes", "PACIFIC", "2150.00", "5", "9", "no", "4.7"],
        ["SP-113", "Freshwater Generator Plate Pack (10pc)", "Auxiliary", "Panamax Bulk", "NORDIC", "1680.00", "7", "11", "no", "24.0"],
        ["SP-114", "Lithium Emergency Beacon Battery Pack", "Safety", "All Classes", "PACIFIC", "295.00", "20", "7", "yes", "1.5"],
        ["SP-115", "Bow Thruster Pitch Feedback Sensor", "Navigation", "Container 8000TEU", "NORDIC", "860.00", "3", "15", "no", "2.1"],
        ["SP-116", "Lube Oil Purifier Bowl Disc Set", "Propulsion", "Panamax Bulk", "PACIFIC", "1290.00", "8", "10", "no", "14.2"],
    ]
    with open(docs_dir / "spares_catalogue.csv", "w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows(rows)

    # PDF 1: Nordic Marine Supply Terms
    _write_pdf(
        docs_dir / "supplier_terms_nordic_marine.pdf",
        "Nordic Marine Spares AS (Supplier Code: NORDIC) - Commercial Terms & SLA",
        "Contract Ref: NMS-2026-FLEET | Hub: Rotterdam, Netherlands",
        [
            (
                "1. Minimum Order Quantity (MOQ) and Bulk Discounts",
                [
                    "Nordic Marine enforces a minimum order value of USD 500 per purchase order (PO). Orders below USD 500 incur a flat USD 75 small-order handling fee unless combined with another PO.",
                    "Bulk volume discounts apply per line item on a single PO: 5% discount for 5 to 9 units, and 10% discount for 10 or more units of the same part_id.",
                ],
            ),
            (
                "2. Freight, Packaging, and Emergency AOG/Vessel-Delay Dispatch",
                [
                    "Standard consolidated air/sea freight from Rotterdam is USD 150 flat fee for orders under 25 kg total weight, or USD 6.50 per kg for orders of 25 kg and above. Orders above USD 8,000 qualify for free standard freight (excluding hazardous cargo).",
                    "Emergency same-day port dispatch (for vessels facing off-hire or port detention) reduces lead time by 50% (minimum 2 days) and adds an emergency expedite surcharge of 15% of the pre-discount line-item subtotal (capped at USD 1,200).",
                ],
            ),
            (
                "3. Warranty and Returns",
                [
                    "All genuine OEM parts supplied by Nordic Marine carry an 18-month warranty from date of vessel delivery OR 12 months from installation, whichever occurs first. Wear items (O-rings, gaskets, seals) carry a 6-month shelf-life defect warranty only.",
                    "Unused non-electrical parts in unopened OEM packaging may be returned within 30 days subject to a 12% restocking fee.",
                ],
            ),
        ],
    )

    # PDF 2: Pacific Spares SLA
    _write_pdf(
        docs_dir / "supplier_sla_pacific_spares.pdf",
        "Pacific Marine Spares Pte Ltd (Supplier Code: PACIFIC) - SLA & Dangerous Goods Terms",
        "Contract Ref: PMS-2026-APAC | Hub: Singapore",
        [
            (
                "1. Pricing, MOQ, and Volume Tier Discounts",
                [
                    "Pacific Marine Spares has NO minimum order value, but enforces a minimum order quantity of 2 units on consumables/seals under USD 500 unit price.",
                    "Order-level volume discount: orders with a pre-freight merchandise subtotal of USD 5,000 or more receive a flat 7% discount across all non-hazardous items.",
                ],
            ),
            (
                "2. Freight, Hazardous Cargo, and Emergency Dispatch",
                [
                    "Standard Singapore hub courier/freight is USD 120 for non-hazardous shipments up to 20 kg, plus USD 5.00 per additional kg above 20 kg.",
                    "Hazardous / Dangerous Goods (items marked hazardous=yes in spares_catalogue.csv, such as CO2 cartridges and lithium battery packs) CANNOT be shipped via standard air courier and incur a mandatory IMO Dangerous Goods (DG) documentation and packing fee of USD 240 per shipment, adding 3 extra transit days.",
                    "Emergency 24-hour Singapore anchorage launch delivery is available for non-hazardous in-stock parts (stock_qty > 0) for a flat surcharge of USD 350.",
                ],
            ),
            (
                "3. Warranty, Cancellation, and Payment Terms",
                [
                    "Pacific Marine Spares provides a 12-month warranty from shipment date on electrical and propulsion components, and a 6-month warranty on navigation magnetrons and battery packs.",
                    "Payment terms are Net 45 days from Bill of Lading / Airway Bill date. Order cancellations after dispatch incur a 20% return logistics fee; custom-ordered zero-stock items cannot be cancelled after 48 hours of PO confirmation.",
                ],
            ),
        ],
    )


def main() -> None:
    root = Path(__file__).resolve().parent.parent / "demos"
    build_demo1_docs(root / "hr_policy_assistant")
    build_demo2_docs(root / "ship_spares_procurement")
    print("Generated Demo 1 (hr_policy_assistant) and Demo 2 (ship_spares_procurement) documents.")


if __name__ == "__main__":
    main()

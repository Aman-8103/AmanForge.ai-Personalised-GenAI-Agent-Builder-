"""Tests for ToolRegistry tools and strict tool-selection hygiene."""

import json
from pathlib import Path
from scripts.generate_demo_docs import build_demo2_docs
from forgeai.tools.registry import ToolRegistry, run_calculator, run_csv_lookup, run_current_date


def test_calculator_safe_math_and_blocks_code_injection() -> None:
    ok = run_calculator("(1450 * 5) * 0.95 + 150")
    assert ok["result"] == 7037.5

    blocked = run_calculator("__import__('os').system('echo hacked')")
    assert "error" in blocked


def test_current_date_returns_iso_fields() -> None:
    res = run_current_date()
    assert len(res["utc_date"]) == 10
    assert "day_of_week" in res


def test_csv_lookup_filters_and_searches(tmp_path: Path) -> None:
    demo_dir = tmp_path / "spares"
    build_demo2_docs(demo_dir)
    res = run_csv_lookup(str(demo_dir / "docs"), query="SP-110 CO2", column_filters={"hazardous": "yes"})
    assert res["total_matches"] == 1
    assert res["returned_rows"][0]["part_id"] == "SP-110"


def test_tool_hygiene_strips_weather_from_hr_and_spares() -> None:
    reg = ToolRegistry(".")
    hr_tools, notes = reg.validate_selection(
        candidate_tools=["csv_lookup", "open_meteo_weather", "calculator"],
        has_csv_docs=False,
        brief="I need an assistant that answers HR policy questions for shore staff.",
    )
    assert "open_meteo_weather" not in hr_tools
    assert "csv_lookup" not in hr_tools
    assert len(notes) >= 2

    spares_tools, s_notes = reg.validate_selection(
        candidate_tools=["csv_lookup", "calculator", "open_meteo_weather"],
        has_csv_docs=True,
        brief="Ship spares procurement assistant looking up CSV prices and calculating order totals.",
    )
    assert spares_tools == ["csv_lookup", "calculator"]
    assert "open_meteo_weather" not in spares_tools
    assert any("open_meteo_weather" in n for n in s_notes)


def test_gemini_schema_sanitization_and_json_string_filters(tmp_path: Path) -> None:
    from forgeai.llm.client import LLMClient

    reg = ToolRegistry(".")
    schemas = reg.get_openai_schemas(["csv_lookup", "calculator"])
    for s in schemas:
        san = LLMClient._sanitize_gemini_schema(s["function"]["parameters"])
        dumped = json.dumps(san)
        assert "additionalProperties" not in dumped
        if "column_filters" in san.get("properties", {}):
            assert san["properties"]["column_filters"]["type"] == "string"

    demo_dir = tmp_path / "spares"
    build_demo2_docs(demo_dir)
    res = run_csv_lookup(str(demo_dir / "docs"), query="SP-110 CO2", column_filters='{"hazardous": "yes"}')
    assert res["total_matches"] == 1
    assert res["returned_rows"][0]["part_id"] == "SP-110"

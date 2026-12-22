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


def test_gemini_multiturn_function_response_uses_user_role_and_preserves_signature() -> None:
    from forgeai.config import ForgeConfig
    from forgeai.llm.client import LLMClient

    cfg = ForgeConfig(provider="gemini", api_key="test-key", model="gemini-3.5-flash-lite")
    client = LLMClient(cfg)
    captured_payloads: list[dict] = []

    class _FakeResp:
        def __init__(self, data: dict) -> None:
            self._data = data

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return self._data

    responses = iter(
        [
            {
                "candidates": [
                    {
                        "content": {
                            "role": "model",
                            "parts": [
                                {"text": "internal thought", "thought": True},
                                {
                                    "functionCall": {"name": "calculator", "args": {"expression": "2+2"}},
                                    "thoughtSignature": "sig-abc-123",
                                },
                            ],
                        }
                    }
                ],
                "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5, "totalTokenCount": 15},
            },
            {
                "candidates": [{"content": {"role": "model", "parts": [{"text": "The answer is 4."}]}}],
                "usageMetadata": {"promptTokenCount": 20, "candidatesTokenCount": 6, "totalTokenCount": 26},
            },
        ]
    )

    def _fake_post(url: str, json: dict, timeout: int) -> _FakeResp:
        captured_payloads.append(json)
        return _FakeResp(next(responses))

    client.session.post = _fake_post  # type: ignore[method-assign]
    reg = ToolRegistry(".")
    tools = reg.get_openai_schemas(["calculator"])

    msgs = [{"role": "user", "content": "What is 2+2?"}]
    r1 = client.chat(msgs, tools=tools)
    assert r1.content == ""
    assert len(r1.tool_calls) == 1

    msgs.append({"role": "assistant", "content": r1.content, "tool_calls": r1.tool_calls})
    msgs.append({"role": "tool", "name": "calculator", "content": '{"result": 4}'})
    r2 = client.chat(msgs, tools=tools)
    assert r2.content == "The answer is 4."

    second_contents = captured_payloads[1]["contents"]
    assert [c["role"] for c in second_contents] == ["user", "model", "user"]
    assert second_contents[1]["parts"][0]["thoughtSignature"] == "sig-abc-123"
    assert second_contents[2]["parts"][0]["functionResponse"]["name"] == "calculator"

    # When tools=None (synthesis fallback), historical tool calls must downgrade cleanly to text
    captured_payloads.clear()
    responses_no_tools = iter(
        [
            {"candidates": [{"finishReason": "MALFORMED_FUNCTION_CALL", "content": {}}]},
            {"candidates": [{"content": {"role": "model", "parts": [{"text": "Final synthesized answer."}]}}]},
        ]
    )

    def _fake_post_retry(url: str, json: dict, timeout: int) -> _FakeResp:
        captured_payloads.append(json)
        return _FakeResp(next(responses_no_tools))

    client.session.post = _fake_post_retry  # type: ignore[method-assign]
    r3 = client.chat(msgs, tools=None)
    assert r3.content == "Final synthesized answer."
    assert len(captured_payloads) == 2
    assert all("functionCall" not in p for turn in captured_payloads[0]["contents"] for p in turn["parts"])
    assert "[Calling tools:" not in json.dumps(captured_payloads[0]["contents"])


def test_gemini_429_parses_full_body_retry_delay_beyond_400_chars(monkeypatch) -> None:
    import requests
    from forgeai.config import ForgeConfig
    from forgeai.llm.client import LLMClient

    cfg = ForgeConfig(provider="gemini", api_key="test-key", model="gemini-3.5-flash-lite")
    client = LLMClient(cfg)
    slept: list[float] = []
    monkeypatch.setattr("forgeai.llm.client.time.sleep", lambda s: slept.append(s))

    long_prefix = "x" * 450
    err_body = f'{{"error":{{"code":429,"message":"{long_prefix} Please retry in 42.5s.","details":[{{"retryDelay":"42s"}}]}}'

    class _Resp429:
        status_code = 429
        text = err_body
        headers: dict = {}

        def raise_for_status(self) -> None:
            raise requests.HTTPError("429 Too Many Requests", response=self)

    class _RespOK:
        status_code = 200
        text = "{}"
        headers: dict = {}

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {
                "candidates": [{"content": {"role": "model", "parts": [{"text": "Recovered!"}]}}],
                "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 2, "totalTokenCount": 7},
            }

    calls = iter([_Resp429(), _RespOK()])
    client.session.post = lambda *a, **kw: next(calls)  # type: ignore[method-assign]
    out = client.chat([{"role": "user", "content": "hi"}])
    assert out.content == "Recovered!"
    assert slept and slept[0] >= 44.0
